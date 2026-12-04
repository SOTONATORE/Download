import os
import re
import time
import threading
import subprocess
from urllib.parse import urlparse
from curl_cffi import requests as cffi_requests

try:
    from .dl_config import (
        OUTPUT_DIR, PIXABAY_KEY, PEXELS_KEY, BROWSER_HEADERS, WIKIMEDIA_HEADERS,
        fail, log_429_details,
    )
    from .dl_ratelimit import (
        _extract_retry_after_seconds, _pexels_pixabay_throttled,
        pixabay_api_get, get_pixabay_limiter, DIRECT_DOWNLOAD_ATTEMPTS,
    )
    from .dl_media_io import (
        extract_id, extract_og_media_url, looks_like_html,
        download_media_item, is_direct_media_url,
    )
    from .dl_duration import prepare_duration_check, verify_downloaded_video
except ImportError:
    from dl_config import (
        OUTPUT_DIR, PIXABAY_KEY, PEXELS_KEY, BROWSER_HEADERS, WIKIMEDIA_HEADERS,
        fail, log_429_details,
    )
    from dl_ratelimit import (
        _extract_retry_after_seconds, _pexels_pixabay_throttled,
        pixabay_api_get, get_pixabay_limiter, DIRECT_DOWNLOAD_ATTEMPTS,
    )
    from dl_media_io import (
        extract_id, extract_og_media_url, looks_like_html,
        download_media_item, is_direct_media_url,
    )
    from dl_duration import prepare_duration_check, verify_downloaded_video

class LocExhaustedError(RuntimeError):
    """LOC уже забанил нас в этом запуске (был 429) - дальнейшие попытки в рамках
    текущего прогона гарантированно провалятся тем же способом, ретраить бессмысленно."""


def _loc_wait_turn(is_file_request: bool = False) -> None:
    """Раунд 10: единый интервал для ВСЕХ сетевых запросов к loc.gov (и метаданных,
    и файлов), отсчитываемый от момента ЗАВЕРШЕНИЯ прошлого запроса.
    Вызывается строго под _loc_lock."""
    global _loc_last_finish_ts
    now = time.monotonic()
    wait = LOC_MIN_INTERVAL_SECONDS - (now - _loc_last_finish_ts)
    if wait > 0:
        time.sleep(wait)


def _loc_raw_get(url: str, timeout: int = 30, **kwargs):
    """Выполняет один фактический HTTP-запрос к loc.gov строго под _loc_lock
    с соблюдением минимального интервала от момента ЗАВЕРШЕНИЯ прошлого сетевого
    запроса (finally: _loc_last_finish_ts = time.monotonic())."""
    global _loc_last_finish_ts, _loc_exhausted
    with _loc_lock:
        if _loc_exhausted:
            raise LocExhaustedError("LOC уже исчерпан в этом запуске (был 429 ранее)")
        _loc_wait_turn()
        try:
            return cffi_requests.get(url, impersonate="chrome", timeout=timeout, **kwargs)
        finally:
            _loc_last_finish_ts = time.monotonic()


def _loc_get(url: str, timeout: int = 30, is_file_request: bool = False, **kwargs):
    """Обёртка над cffi_requests.get специально для loc.gov: выполняет сетевые
    запросы строго последовательно через _loc_raw_get под _loc_lock с единым
    интервалом LOC_MIN_INTERVAL_SECONDS от момента ЗАВЕРШЕНИЯ прошлого запроса.
    Ретраит транзиентные сетевые ошибки/таймауты. При первом же HTTP 429 сразу
    помечает LOC исчерпанным до конца запуска (_loc_exhausted = True)."""
    global _loc_exhausted
    with _loc_lock:
        if _loc_exhausted:
            raise LocExhaustedError("LOC уже исчерпан в этом запуске (был 429 ранее)")

    last_exc: Exception | None = None
    for attempt in range(1, LOC_RETRIES + 1):
        has_next = attempt < LOC_RETRIES
        try:
            resp = _loc_raw_get(url, timeout=timeout, **kwargs)
        except LocExhaustedError:
            raise
        except Exception as e:
            last_exc = e
            print(
                f"[WARN] LOC: сбой запроса, попытка {attempt}/{LOC_RETRIES} "
                f"[{type(e).__name__}: {_loc_redact(str(e))[:200]}] {_loc_redact(url)}"
            )
            if has_next:
                time.sleep(2 * attempt)
            continue

        if resp.status_code == 429:
            log_429_details("LOC", url, resp)
            with _loc_lock:
                _loc_exhausted = True
            raise LocExhaustedError("HTTP 429 - LOC помечен исчерпанным до конца текущего запуска")

        resp.raise_for_status()
        return resp

    raise last_exc or RuntimeError("не удалось выполнить запрос к loc.gov")


def _loc_redact(text: str) -> str:
    """Вырезает значения key/api_key/token из текста перед выводом в лог."""
    return re.sub(r"(?i)\b(key|api_key|apikey|token|access_token)=[^&\s'\"]+", r"\1=***", text or "")


def _loc_get_json(url: str, **kwargs) -> dict:
    """Как _loc_get, но JSON парсится ВНУТРИ цикла ретраев (LOC_RETRIES).
    Все сетевые запросы выполняются строго последовательно через _loc_raw_get
    под _loc_lock с единым интервалом LOC_MIN_INTERVAL_SECONDS от ЗАВЕРШЕНИЯ прошлого.
    При получении страницы CAPTCHA/Cloudflare выставляет _loc_exhausted = True.
    При получении статического HTML (выставки, блоги, порталы вместо API) сразу
    выбрасывает исключение без бессмысленных ретраев, мгновенно переводя сегмент
    на backup без сжигания лимитов. 429 - LocExhaustedError."""
    global _loc_exhausted
    with _loc_lock:
        if _loc_exhausted:
            raise LocExhaustedError("LOC уже исчерпан в этом запуске (был 429 ранее)")

    timeout = kwargs.pop("timeout", 30)
    last_exc: Exception | None = None
    for attempt in range(1, LOC_RETRIES + 1):
        has_next = attempt < LOC_RETRIES
        try:
            resp = _loc_raw_get(url, timeout=timeout, **kwargs)
        except LocExhaustedError:
            raise
        except Exception as e:
            last_exc = e
            print(
                f"[WARN] LOC: сбой запроса, попытка {attempt}/{LOC_RETRIES} "
                f"[{type(e).__name__}: {_loc_redact(str(e))[:200]}] {_loc_redact(url)}"
            )
            if has_next:
                time.sleep(2 * attempt)
            continue

        if resp.status_code == 429:
            log_429_details("LOC", url, resp)
            with _loc_lock:
                _loc_exhausted = True
            raise LocExhaustedError("HTTP 429 - LOC помечен исчерпанным до конца текущего запуска")

        if resp.status_code in (500, 502, 503, 504):
            last_exc = RuntimeError(f"loc.gov: HTTP {resp.status_code}")
            print(f"[WARN] LOC: HTTP {resp.status_code}, попытка {attempt}/{LOC_RETRIES}")
            if has_next:
                time.sleep(2 * attempt + random.uniform(0, 1))
            continue

        resp.raise_for_status()

        # Проверка ответа: сначала ищем признаки капчи / Cloudflare challenge
        raw_text = resp.text or ""
        lower_text = raw_text.lower()
        if any(marker in lower_text for marker in (
            "just a moment...", "cf-chl", "cloudflare", "attention required", "captcha", "security check"
        )):
            log_429_details("LOC", f"CAPTCHA/Cloudflare ({url})", resp)
            with _loc_lock:
                _loc_exhausted = True
            raise LocExhaustedError(
                f"loc.gov вернул страницу проверки/CAPTCHA (Cloudflare) при статусе {resp.status_code} - "
                f"LOC помечен исчерпанным до конца текущего запуска"
            )

        # Проверяем, не является ли ответ статической HTML-страницей (выставки, блоги, порталы)
        ctype = resp.headers.get("Content-Type", "").lower()
        if ctype.startswith("text/html") or looks_like_html(resp.content):
            print(f"[WARN] LOC: страница отдаёт HTML вместо JSON (не API-эндпоинт): {_loc_redact(url)}")
            raise ValueError(f"loc.gov вернул HTML-страницу вместо JSON-метаданных (URL={_loc_redact(url)})")

        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError(f"JSON не объект, а {type(data).__name__}")
        except Exception as e:
            try:
                body = _loc_redact(raw_text[:200].replace("\n", " "))
            except Exception:
                body = "<не удалось прочитать тело>"
            last_exc = RuntimeError(
                f"loc.gov: не-JSON ответ (status={resp.status_code}, Content-Type={ctype!r}): {type(e).__name__}"
            )
            print(
                f"[WARN] LOC: не-JSON ответ, попытка {attempt}/{LOC_RETRIES}, "
                f"status={resp.status_code}, Content-Type={ctype!r}, "
                f"тело (первые 200 симв.): {body!r}"
            )
            if has_next:
                time.sleep(2 * attempt + random.uniform(0, 1))
            continue

        if attempt > 1:
            print(f"[INFO] LOC: успех с попытки {attempt}/{LOC_RETRIES} ({_loc_redact(url)})")
        return data

    raise last_exc or RuntimeError("не удалось получить JSON от loc.gov")



def download_wikimedia_commons(number: int, url: str) -> None:
    """Скачивание оригинального файла с Wikimedia Commons с паузами от лимита 429.

    Раунд 6 - разбор реального 429 на прогоне с ThreadPoolExecutor: раньше
    _wikimedia_rate_limiter.wait_turn() вызывался РОВНО ОДИН РАЗ, перед первой
    попыткой metadata-запроса - мимо него шли ретраи (свой time.sleep + новый
    запрос без wait_turn) и целиком второй запрос (сам файл, upload.wikimedia.org)
    вместе с его собственным retry-циклом. Т.е. лимитер видел лишь часть
    реального трафика. Плюс официальная robot policy Wikimedia
    (https://wikitech.wikimedia.org/wiki/Robot_policy) задаёт лимит для анонимов
    в первую очередь как КОНКУРЕНТНОСТЬ (не больше 2 одновременных скачиваний
    файла), а не только частоту стартов - для этого добавлен _wikimedia_semaphore,
    оборачивающий всю функцию целиком (оба запроса на один номер - одна "единица"
    конкурентности). Теперь: 1) семафор ограничивает, сколько номеров вообще
    одновременно работают с Wikimedia (2, без запаса - официальный потолок, а не
    оценка), 2) wait_turn() вызывается перед КАЖДЫМ фактическим HTTP-запросом
    (обе retry-петли и fallback-запрос страницы), а не только один раз в начале.

    Раунд 10 (Этап 2) — честный учет заголовка Retry-After: при получении 429 от
    Wikimedia время сна вычисляется через _extract_retry_after_seconds как
    max(Retry-After + 1.0, backoff), предотвращая преждевременное пробуждение
    потоков до истечения окна блокировки."""
    with _wikimedia_semaphore:
        try:
            path = urlparse(url).path
            file_part = path.split("/wiki/")[-1] if "/wiki/" in path else path.split("/")[-1]
            file_title = urllib.parse.unquote(file_part)

            if not file_title.lower().startswith(("file:", "файл:")):
                file_title = "File:" + file_title

            api_url = f"https://commons.wikimedia.org/w/api.php?action=query&titles={urllib.parse.quote(file_title)}&prop=imageinfo&iiprop=url&format=json"

            data = None
            for attempt in range(3):
                _wikimedia_rate_limiter.wait_turn()
                resp = cffi_requests.get(api_url, headers=WIKIMEDIA_HEADERS, impersonate="chrome", timeout=20)
                if resp.status_code == 429:
                    log_429_details("Wikimedia", f"metadata, номер {number}, попытка {attempt + 1}", resp)
                    sleep_sec = _extract_retry_after_seconds(resp, float(4 * (attempt + 1)))
                    print(f"[ИНФО] Wikimedia 429 limit, пауза {sleep_sec:.1f} сек для {number}...")
                    time.sleep(sleep_sec)
                    continue
                resp.raise_for_status()
                data = resp.json()
                break

            if not data:
                fail(number, f"Wikimedia {number}: лимит запросов 429 не сбросился")
                return

            pages = data.get("query", {}).get("pages", {})
            direct_url = None
            for _, page_data in pages.items():
                imageinfo = page_data.get("imageinfo", [])
                if imageinfo and "url" in imageinfo[0]:
                    direct_url = imageinfo[0]["url"]
                    break

            if not direct_url:
                _wikimedia_rate_limiter.wait_turn()
                page_resp = cffi_requests.get(url, headers=WIKIMEDIA_HEADERS, impersonate="chrome", timeout=30)
                if page_resp.status_code == 429:
                    log_429_details("Wikimedia", f"page_fallback, номер {number}", page_resp)
                    sleep_sec = _extract_retry_after_seconds(page_resp, 5.0)
                    print(f"[ИНФО] Wikimedia 429 limit (page), пауза {sleep_sec:.1f} сек для {number}...")
                    time.sleep(sleep_sec)
                    _wikimedia_rate_limiter.wait_turn()
                    page_resp = cffi_requests.get(url, headers=WIKIMEDIA_HEADERS, impersonate="chrome", timeout=30)
                page_resp.raise_for_status()
                direct_url = extract_og_media_url(page_resp.text)

            if not direct_url:
                fail(number, f"Wikimedia {number}: не удалось извлечь ссылку ({url})")
                return

            # Скачивание файла с повторами
            content = None
            img_resp = None
            for attempt in range(3):
                _wikimedia_rate_limiter.wait_turn()
                img_resp = cffi_requests.get(direct_url, headers=WIKIMEDIA_HEADERS, impersonate="chrome", timeout=60)
                if img_resp.status_code == 429:
                    log_429_details("Wikimedia", f"файл, номер {number}, попытка {attempt + 1}", img_resp)
                    sleep_sec = _extract_retry_after_seconds(img_resp, float(4 * (attempt + 1)))
                    print(f"[ИНФО] Wikimedia 429 limit (файл), пауза {sleep_sec:.1f} сек для {number}...")
                    time.sleep(sleep_sec)
                    continue
                img_resp.raise_for_status()
                content = img_resp.content
                break

            if not content or looks_like_html(content):
                fail(number, f"Wikimedia {number}: не удалось скачать файл изображения")
                return

            save_media(number, content, direct_url, img_resp.headers.get("Content-Type", ""), "wikimedia")
        except Exception as e:
            fail(number, f"Wikimedia ошибка {number}: {e}")


def download_direct_via_cffi(number: int, url: str) -> None:
    site = "nasa" if "nasa.gov" in url.lower() else "generic"
    try:
        resp = cffi_requests.get(url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=30)
        resp.raise_for_status()
        content = resp.content

        if looks_like_html(content):
            media_url = extract_og_media_url(resp.text)
            if media_url:
                media_resp = cffi_requests.get(media_url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=60)
                media_resp.raise_for_status()
                media_content = media_resp.content
                if not looks_like_html(media_content):
                    save_media(number, media_content, media_url,
                               media_resp.headers.get("Content-Type", ""), site)
                    return

            fail(number, f"{number}: страница не содержит медиафайла ({url})")
            return

        content_type = resp.headers.get("Content-Type", "")
        save_media(number, content, url, content_type, site)
    except Exception as e:
        fail(number, f"Не удалось скачать {number}: {e}")


def download_pixabay_photo(number: int, photo_id: str) -> None:
    # Без декоратора _pexels_pixabay_throttled: окно/пауза - вне семафора (см. pixabay_api_get)
    api_url = f"https://pixabay.com/api/?key={PIXABAY_API_KEY}&id={photo_id}"
    try:
        resp = pixabay_api_get(number, api_url, "фото")
        data = resp.json()
        hits = data.get("hits", [])
        if hits:
            direct_url = hits[0].get("largeImageURL") or hits[0].get("imageURL")
            if direct_url:
                with _pexels_pixabay_semaphore:
                    img_resp = cffi_requests.get(direct_url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=30)
                    img_resp.raise_for_status()
                    save_media(number, img_resp.content, direct_url,
                               img_resp.headers.get("Content-Type", ""), "pixabay")
                return
        fail(number, f"Не удалось получить фото Pixabay {number}")
    except Exception as e:
        fail(number, f"Pixabay API ошибка {number}: {e}")


def download_pixabay_video(number: int, video_id: str) -> None:
    # Без декоратора _pexels_pixabay_throttled: окно/пауза - вне семафора (см. pixabay_api_get)
    api_url = f"https://pixabay.com/api/videos/?key={PIXABAY_API_KEY}&id={video_id}"
    try:
        resp = pixabay_api_get(number, api_url, "видео")
        data = resp.json()
        hits = data.get("hits", [])
        if hits:
            videos = hits[0].get("videos", {})
            best_video = videos.get("large") or videos.get("medium") or videos.get("small")
            if best_video and "url" in best_video:
                direct_url = best_video["url"]
                with _pexels_pixabay_semaphore:
                    vid_resp = cffi_requests.get(direct_url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=60)
                    vid_resp.raise_for_status()
                    save_media(number, vid_resp.content, direct_url,
                               vid_resp.headers.get("Content-Type", ""), "pixabay")
                return
        fail(number, f"Не удалось получить видео Pixabay {number}")
    except Exception as e:
        fail(number, f"Pixabay API ошибка {number}: {e}")


@_pexels_pixabay_throttled
def download_pexels_photo(number: int, photo_id: str) -> None:
    api_url = f"https://api.pexels.com/v1/photos/{photo_id}"
    try:
        resp = cffi_requests.get(api_url, headers={**BROWSER_HEADERS, "Authorization": PEXELS_API_KEY},
                                  impersonate="chrome", timeout=20)
        resp.raise_for_status()
        data = resp.json()
        direct_url = data.get("src", {}).get("original") or data.get("src", {}).get("large")
        if direct_url:
            img_resp = cffi_requests.get(direct_url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=30)
            img_resp.raise_for_status()
            save_media(number, img_resp.content, direct_url,
                       img_resp.headers.get("Content-Type", ""), "pexels")
        else:
            # Раньше при пустом direct_url функция молча ничего не делала - провал
            # терялся без единого слова в логе. Теперь хотя бы попадает в отчёт.
            fail(number, f"Pexels фото {number} (id={photo_id}): в ответе API нет src.original/large")
    except Exception as e:
        fail(number, f"Ошибка скачивания фото Pexels {number}: {e}")


@_pexels_pixabay_throttled
def download_pexels_video(number: int, video_id: str) -> None:
    if not PEXELS_API_KEY:
        fail(number, f"Видео {number}: нет PEXELS_API_KEY.")
        return

    api_url = f"https://api.pexels.com/v1/videos/videos/{video_id}"
    try:
        resp = cffi_requests.get(api_url, headers={**BROWSER_HEADERS, "Authorization": PEXELS_API_KEY},
                                  impersonate="chrome", timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        fail(number, f"Pexels API ошибка {number}: {e}")
        return

    video_files = data.get("video_files", [])
    if not video_files:
        fail(number, f"Pexels {number}: нет video_files в ответе API")
        return

    mp4_files = [f for f in video_files if f.get("file_type") == "video/mp4" and f.get("link")]
    if not mp4_files:
        fail(number, f"Pexels {number}: в video_files нет video/mp4")
        return
    best = max(mp4_files, key=lambda f: f.get("width") or 0)
    direct_url = best["link"]

    try:
        resp = cffi_requests.get(direct_url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=60)
        resp.raise_for_status()
        save_media(number, resp.content, direct_url, resp.headers.get("Content-Type", ""), "pexels")
    except Exception as e:
        fail(number, f"Не удалось скачать файл видео {number}: {e}")


def download_direct_media(number: int, url: str) -> None:
    """Прямая ссылка на файл Pexels/Pixabay (см. DIRECT_MEDIA_DOMAINS): один GET по URL,
    без API и без ключа. 429 -> повтор с учётом Retry-After (до DIRECT_DOWNLOAD_ATTEMPTS
    попыток; Retry-After > DIRECT_MAX_RETRY_WAIT_SECONDS - не ждём). Формат - по
    содержимому, имя N.<ext> - через save_media. Семафор держится только на время
    самого запроса, но не на паузе - новых ожиданий под семафором нет. Откат на API
    не делается: провал = обычный провал primary (дальше backup в download_number_with_backup)."""
    host = (urlparse(url).hostname or "").lower()
    site = "pexels" if "pexels" in host else "pixabay"
    timeout = 60 if _url_looks_video(url) else 30
    try:
        resp = None
        for attempt in range(DIRECT_DOWNLOAD_ATTEMPTS):
            with _pexels_pixabay_semaphore:
                resp = cffi_requests.get(url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=timeout)
            if resp.status_code != 429:
                break
            log_429_details(site.capitalize(), f"прямая ссылка, номер {number}, попытка {attempt + 1}", resp)
            if attempt == DIRECT_DOWNLOAD_ATTEMPTS - 1:
                break  # последняя попытка: спать уже незачем
            sleep_sec = _extract_retry_after_seconds(resp, float(4 * (attempt + 1)))
            if sleep_sec > DIRECT_MAX_RETRY_WAIT_SECONDS:
                fail(number, f"Прямая ссылка {site} {number}: 429, Retry-After слишком большой "
                             f"({sleep_sec:.0f} с) ({url})")
                return
            print(f"[ИНФО] {site.capitalize()} 429 limit (прямая ссылка), пауза {sleep_sec:.1f} сек для {number}...")
            time.sleep(sleep_sec)
        if resp.status_code == 429:
            fail(number, f"Прямая ссылка {site} {number}: лимит запросов 429 не сбросился ({url})")
            return
        resp.raise_for_status()
        save_media(number, resp.content, url, resp.headers.get("Content-Type", ""), site)
    except Exception as e:
        fail(number, f"Не удалось скачать по прямой ссылке {site} {number}: {e}")


def download_coverr_video(number: int, url: str) -> None:
    try:
        page_resp = cffi_requests.get(url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=30)
        page_resp.raise_for_status()
        html = page_resp.text

        direct_url = extract_og_media_url(html)
        if not direct_url:
            fail(number, f"Coverr {number}: не нашли og:video на странице {url}")
            return

        vid_resp = cffi_requests.get(direct_url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=60)
        vid_resp.raise_for_status()
        content = vid_resp.content

        if looks_like_html(content):
            fail(number, f"Coverr {number}: по ссылке пришла HTML-страница, а не видео")
            return

        save_media(number, content, direct_url, vid_resp.headers.get("Content-Type", ""), "coverr")
    except Exception as e:
        fail(number, f"Coverr ошибка {number}: {e}")


def _loc_num(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _loc_is_photo(entry: dict) -> bool:
    """Файл LOC годен, если и расширение URL, и mimetype (когда они есть) - jpg/png."""
    ext = ext_from_name(entry.get("url") or "")
    mime = str(entry.get("mimetype") or "").lower().strip()
    if not ext and not mime:
        return False
    if ext and not is_allowed_ext(ext, "photo"):
        return False
    if mime and mime not in ("image/jpeg", "image/jpg", "image/png"):
        return False
    return True


def download_loc_gov(number: int, url: str) -> None:
    global _loc_exhausted
    parsed = urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    query["fo"] = ["json"]
    json_url = parsed._replace(query=urllib.parse.urlencode(query, doseq=True)).geturl()

    try:
        data = _loc_get_json(json_url, headers=BROWSER_HEADERS)

        direct_url = None
        resource = data.get("resource", {}) or {}
        candidates = []
        if isinstance(resource.get("files"), list):
            for file_group in resource["files"]:
                if isinstance(file_group, list):
                    candidates += [f for f in file_group if isinstance(f, dict) and _loc_is_photo(f)]
        if candidates:
            best = max(candidates, key=lambda f: (_loc_num(f.get("height")), _loc_num(f.get("width")),
                                                  _loc_num(f.get("size"))))
            direct_url = best["url"]
        else:
            item = data.get("item", {}) or {}
            image_url = item.get("image_url")
            urls = image_url if isinstance(image_url, list) else ([image_url] if isinstance(image_url, str) else [])
            urls = [u for u in urls if isinstance(u, str) and is_allowed_ext(ext_from_name(u), "photo")]
            if urls:
                direct_url = urls[-1]  # в image_url последний элемент - самый большой

        if not direct_url:
            fail(number, "loc.gov: нет jpg/png")
            return

        file_resp = _loc_get(direct_url, headers=BROWSER_HEADERS, timeout=60, is_file_request=True)
        content = file_resp.content

        if looks_like_html(content):
            # Проверяем, не скачалась ли капча Cloudflare вместо файла
            if any(m in content.lower() for m in (b"just a moment...", b"cf-chl", b"cloudflare", b"captcha")):
                log_429_details("LOC", f"file CAPTCHA ({direct_url})", file_resp)
                with _loc_lock:
                    _loc_exhausted = True
                raise LocExhaustedError("HTTP 429 / CAPTCHA при скачивании файла LOC - LOC помечен исчерпанным до конца запуска")
            fail(number, f"loc.gov {number}: похоже, скачалась HTML-страница")
            return

        save_media(number, content, direct_url, file_resp.headers.get("Content-Type", ""), "loc.gov")
    except LocExhaustedError as e:
        fail(number, f"loc.gov ошибка {number}: {e}")
    except Exception as e:
        fail(number, f"loc.gov ошибка {number}: {e}")


def download_via_ytdlp(number: int, url: str) -> None:
    try:
        cmd = [
            "yt-dlp",
            "--extractor-args", "generic:impersonate=chrome",
            "-o", f"{OUTPUT_DIR}/{number}.%(ext)s",
            "--format", "b[ext=mp4]/mp4",
            "--no-check-certificate",
            "--retries", "3",
            url
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            fail(number, f"Ошибка yt-dlp {number}: {result.stderr}")
            return
        produced = [p for p in glob.glob(os.path.join(OUTPUT_DIR, f"{number}.*"))
                    if not p.endswith((".part", ".ytdl", ".temp"))]
        if not produced:
            fail(number, f"yt-dlp {number}: файл не появился")
            return
        path = produced[0]
        with open(path, "rb") as f:
            head = f.read(16)
        fmt = sniff_format(head)
        if fmt is None:
            desc = describe_rejected(head)
            for p in glob.glob(os.path.join(OUTPUT_DIR, f"{number}.*")):
                os.remove(p)
            fail(number, f"неподдерживаемый формат: {desc}")
            FORMAT_REJECTS.add("yt-dlp", desc)
            return
        final = os.path.join(OUTPUT_DIR, f"{number}.{fmt}")
        if path != final:
            os.replace(path, final)
        print(f"[OK] ВИДЕО {number} ({number}.{fmt}) успешно скачано через yt-dlp")
    except Exception as ytdl_err:
        fail(number, f"Не удалось запустить yt-dlp для {number}: {ytdl_err}")


