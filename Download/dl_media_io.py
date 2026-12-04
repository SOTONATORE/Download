import os
import re
import threading
from urllib.parse import urlparse, unquote

try:
    from .dl_config import OUTPUT_DIR, FORMAT_REJECTS, _KNOWN_HINT_EXTS, fail
    from .dl_duration import verify_downloaded_video
except ImportError:
    from dl_config import OUTPUT_DIR, FORMAT_REJECTS, _KNOWN_HINT_EXTS, fail
    from dl_duration import verify_downloaded_video

def is_direct_media_url(url: str) -> bool:
    """True, если хост URL - один из DIRECT_MEDIA_DOMAINS."""
    try:
        host = (urlparse((url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    return host in DIRECT_MEDIA_DOMAINS


def classify_pexels_pixabay_source(url: str) -> str | None:
    """'direct' - прямая ссылка; 'api' - URL, который download_media_item отдаёт в
    download_pexels_*/download_pixabay_* (те же условия, что в диспетчере); иначе None."""
    if is_direct_media_url(url):
        return "direct"
    u = (url or "").strip().lower()
    if "pexels.com" in u and ("/video/" in u or "/photo/" in u):
        return "api"
    if "pixabay.com" in u:
        return "api"
    return None


class SourceStats:
    """Потокобезопасный счётчик УСПЕШНО скачанных (и прошедших проверку длительности)
    файлов Pexels/Pixabay: по прямой ссылке и через API. Backup-ссылки считаются так же."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.direct = 0
        self.api = 0

    def add(self, url: str) -> None:
        kind = classify_pexels_pixabay_source(url)
        with self._lock:
            if kind == "direct":
                self.direct += 1
            elif kind == "api":
                self.api += 1

    def summary_line(self) -> str:
        with self._lock:
            return f"Скачано по прямой ссылке: {self.direct}, через API: {self.api}"


SOURCE_STATS = SourceStats()

# Состояние LOC: лок гарантирует строгую последовательность (concurrency=1) даже
# если фоновые потоки ThreadPoolExecutor обращаются к backup на loc.gov.
_loc_lock = threading.Lock()
_loc_last_finish_ts = 0.0  # Раунд 10: интервал считаем строго от ЗАВЕРШЕНИЯ запроса
_loc_exhausted = False
# ПРИМЕЧАНИЕ: флаг "исчерпан" по-прежнему ОДИН на оба типа запроса, не разделяем -
# официальная документация явно подтверждает раздельные ЛИМИТЫ ЧАСТОТЫ (20/мин и
# 150/мин), но НЕ подтверждает раздельную длительность/область бана при 429 для
# каждого эндпоинта по отдельности. Раз это не подтверждённый факт, а предположение -
# перестраховываемся и при 429 на ЛЮБОМ из двух эндпоинтов считаем исчерпанным весь LOC
# целиком, как и раньше.



def extract_id(url: str) -> str:
    match = re.search(r"(\d+)/?$", url.strip().rstrip("/"))
    return match.group(1) if match else ""


def extract_og_media_url(html: str) -> str:
    """Достаём прямую ссылку на фото/видео из og:image или og:video meta-тегов страницы."""
    match = re.search(
        r'<meta[^>]+property=["\']og:(?:image|video)(?::secure_url)?["\'][^>]+content=["\']([^"\']+)["\']',
        html, re.IGNORECASE
    )
    if match:
        return match.group(1)
    match = re.search(
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:(?:image|video)(?::secure_url)?["\']',
        html, re.IGNORECASE
    )
    return match.group(1) if match else ""


def looks_like_html(content: bytes) -> bool:
    """Проверяем, не скачали ли мы случайно HTML-страницу вместо медиафайла."""
    snippet = content[:512].lstrip().lower()
    return snippet.startswith(b"<!doctype") or snippet.startswith(b"<html") or b"<head>" in snippet[:1024]


def save_media(number: int, content: bytes, hint_url: str = "", content_type: str = "",
               site: str = "") -> bool:
    """Единственная точка записи N.<ext>. Формат - ТОЛЬКО по содержимому (sniff_format).
    True - файл сохранён; False - отказ (fail() уже вызван, файл не записан)."""
    fmt = sniff_format(content)
    if fmt is None:
        desc = describe_rejected(content)
        fail(number, f"неподдерживаемый формат: {desc}")
        FORMAT_REJECTS.add(site, desc)
        return False

    hint = ext_from_name(hint_url)
    hint_norm = "jpg" if hint == "jpeg" else hint
    # mp4/mov/avi между собой совместимы (бренд ftyp ненадёжен): сохраняем по содержимому.
    both_video = kind_of_ext(hint_norm) == "video" and kind_of_ext(fmt) == "video"
    if hint in _KNOWN_HINT_EXTS and hint_norm != fmt and not both_video:
        fail(number, f"неподдерживаемый формат: расширение .{hint} не совпадает с содержимым ({fmt})")
        FORMAT_REJECTS.add(site, hint)
        return False

    filename = f"{number}.{fmt}"
    with open(os.path.join(OUTPUT_DIR, filename), "wb") as f:
        f.write(content)
    print(f"[OK] {(site or 'файл').upper()} {number} ({filename}) успешно скачано")
    return True


def download_media_item(number: int, url: str) -> None:
    url = url.strip()
    url_lower = url.lower()

    # 0. ПРЯМАЯ ССЫЛКА PEXELS/PIXABAY (CDN): без API и без ключа. Должна идти ПЕРВОЙ:
    # cdn.pixabay.com / videos.pexels.com иначе совпали бы с проверками ниже по подстроке.
    if is_direct_media_url(url):
        download_direct_media(number, url)
        return

    # 1. PEXELS ВИДЕО
    if "pexels.com" in url_lower and "/video/" in url_lower:
        video_id = extract_id(url)
        if video_id:
            download_pexels_video(number, video_id)
        else:
            fail(number, f"Pexels видео {number}: не удалось извлечь id из ссылки {url}")
        return

    # 2. PEXELS ФОТО
    if "pexels.com" in url_lower and "/photo/" in url_lower:
        photo_id = extract_id(url)
        if photo_id and PEXELS_API_KEY:
            download_pexels_photo(number, photo_id)
        else:
            fail(number, f"Pexels фото {number}: нет id ({photo_id!r}) или не задан PEXELS_API_KEY")
        return

    # 3. PIXABAY (ФОТО И ВИДЕО ЧЕРЕЗ ОФИЦИАЛЬНЫЙ API)
    if "pixabay.com" in url_lower:
        item_id = extract_id(url)
        if item_id and PIXABAY_API_KEY:
            if "/videos/" in url_lower:
                download_pixabay_video(number, item_id)
            else:
                download_pixabay_photo(number, item_id)
            return
        fail(number, f"Pixabay {number}: нет id ({item_id!r}) или не задан PIXABAY_API_KEY")
        return

    # 4. COVERR ВИДЕО
    if "coverr.co" in url_lower:
        download_coverr_video(number, url)
        return

    # 5. WIKIMEDIA COMMONS (wikimedia.org / wikipedia.org)
    if "wikimedia.org" in url_lower or "wikipedia.org" in url_lower:
        download_wikimedia_commons(number, url)
        return

    # 6. LIBRARY OF CONGRESS (loc.gov)
    if "loc.gov" in url_lower:
        download_loc_gov(number, url)
        return

    # 7. ПРЯМЫЕ ССЫЛКИ .mp4/.mov + СТРАНИЦЫ MIXKIT -> ЧЕРЕЗ yt-dlp
    if url_lower.endswith((".mp4", ".mov")) or "mixkit.co" in url_lower:
        download_via_ytdlp(number, url)
        return

    # 8. ВСЁ ОСТАЛЬНОЕ - СКАЧИВАНИЕ ЧЕРЕЗ curl_cffi С ИМИТАЦИЕЙ БРАУЗЕРА
    download_direct_via_cffi(number, url)


# ---------------------------------------------------------------------------
# Backup-ссылки: retry на транзиентный сетевой сбой + переход на backup URL.
#
# Ни одна из 8 site-функций выше НЕ изменена: они как раньше сами решают,
# получилось скачать или нет, и сами же зовут fail() при провале. Вместо того
# чтобы переписывать восемь разных except-блоков на "бросай исключение вместо
# fail()", успех/провал конкретного вызова определяется СНАРУЖИ - по тому,
# появилась ли в FAILED_ITEMS новая запись с префиксом "{number}: " за время
# вызова. Это безопасно при параллельных потоках (ThreadPoolExecutor): каждый
# номер сегмента обрабатывается ровно одним вызовом download_number_with_backup
# за весь прогон (parse_and_download_links вызывает его по одному разу на
# number), поэтому записи с ЧУЖИМ number, добавляемые в это же время другими
# потоками, никак не пересекаются с проверкой "по префиксу этого number" -
# сравнивать пришлось бы длину всего списка, но не подмножество с нашим
# префиксом.
#
# Классификация сбоя (для решения "делать быстрый повтор или сразу backup")
# идёт по тексту сообщения, которое сама site-функция и так уже формирует в
# fail(number, f"...: {e}") - т.е. по str() исходного исключения. Раз функции
# не трогаем, точный тип исключения curl_cffi наружу не долетает, но текст
# исключения (timeout/connection reset/HTTP-2 stream reset и т.п.) долетает
# всегда - этого достаточно для грубой, но практичной классификации.
# ---------------------------------------------------------------------------

def classify_failure_message(message: str) -> str:
    """"429" / "transient" / "other" по тексту сообщения об ошибке.

    "429" - рейт-лимит, немедленный повтор того же запроса бессмысленен (ответ
    будет тем же) - НЕ делаем внешний retry, сразу переходим к backup (если
    есть). Это НЕ отменяет и не дублирует уже существующую 429-логику
    LOC/Wikimedia - для их URL внешний retry в любом случае не применяется
    (см. _url_gets_external_retry), этот случай здесь только на случай 429 у
    pexels/pixabay/coverr/generic-cffi, где своей 429-логики нет вообще.

    "transient" - именно то, ради чего затевалась вся задача: сетевой/
    транспортный сбой (timeout, connection reset, HTTP/2 stream reset и
    т.п.), который с большой вероятностью не повторится при немедленном
    повторном запросе. Получает ровно 1 быстрый повтор той же ссылки.

    "other" - логическая ошибка (нет нужного поля в ответе API, не нашли
    ссылку на странице, пришла HTML-страница вместо файла и т.п.) - повторный
    запрос даст тот же результат, поэтому сразу backup без бессмысленного
    повтора."""
    text = message.lower()
    if "429" in text or "too many requests" in text:
        return "429"
    transient_markers = (
        "timeout", "timed out", "connection reset", "connection aborted",
        "connection refused", "stream reset", "rst_stream", "reset by peer",
        "broken pipe", "eof occurred", "ssl error", "name or service not known",
        "could not resolve host", "temporary failure in name resolution",
        "failed to establish a new connection", "curl: (",
        "connectionerror", "http/2 stream", "network is unreachable",
        "socket.timeout", "connection closed",
    )
    if any(marker in text for marker in transient_markers):
        return "transient"
    return "other"


def _url_gets_external_retry(url: str) -> bool:
    """LOC/Wikimedia/yt-dlp-маршрут (см. те же условия, что и в
    download_media_item выше) уже имеют СВОЮ, проверенную боем ретрай-логику
    (429-ретраи у LOC/Wikimedia, --retries у yt-dlp) - модуль их не трогает
    вообще, и добавлять поверх ещё один внешний retry было бы избыточно и
    только тратило бы время. Для этих маршрутов backup применяется СРАЗУ по
    итогу их (нетронутой) внутренней логики, без дополнительного повтора.
    Всем остальным маршрутам (pexels/pixabay/coverr/generic-cffi - у них
    сейчас 0 внутренних ретраев) - положен новый внешний "1 повтор на
    транзиентный сбой"."""
    if is_direct_media_url(url):
        # Свой цикл только на 429; транзиентные сбои (как у pexels/pixabay-страниц)
        # получают внешний повтор. Без этой строки прямой .mp4 попал бы в yt-dlp-ветку ниже.
        return True
    url_lower = url.lower()
    if "wikimedia.org" in url_lower or "wikipedia.org" in url_lower:
        return False
    if "loc.gov" in url_lower:
        return False
    if url_lower.endswith((".mp4", ".mov")) or "mixkit.co" in url_lower:
        return False
    return True


# ---------------------------------------------------------------------------
# Строгая проверка реальной длительности скачанных ВИДЕО (фото не трогаем).
# Видео короче нужного даёт чёрные кадры в автомонтаже. Нужная длина берётся из
# min_durations.json {"номер сегмента": секунды} (артефакт search-links). Проверка
# встроена в _attempt_download, поэтому backup-ссылка скачивается и проверяется
# ровно тем же правилом, а итоговая причина попадает в download_failed.txt.
# Сравнение СТРОГОЕ: длительность >= нужной, без допусков и округлений.
# ---------------------------------------------------------------------------

FFPROBE_TIMEOUT_SECONDS = 30
