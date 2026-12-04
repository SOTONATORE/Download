import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

try:
    from .dl_config import OUTPUT_DIR, fail, write_failed_report
    from .dl_ratelimit import get_pixabay_limiter, pixabay_reset_pause
    from .dl_duration import load_min_durations, DurationStats
    from .dl_media_io import (
        SourceStats, classify_pexels_pixabay_source,
        classify_failure_message, _url_gets_external_retry,
    )
    from .dl_sources import (
        LocExhaustedError, download_wikimedia_commons, download_pixabay_photo,
        download_pixabay_video, download_pexels_photo, download_pexels_video,
        download_direct_media, download_coverr_video, download_loc_gov,
        download_via_ytdlp,
    )
except ImportError:
    from dl_config import OUTPUT_DIR, fail, write_failed_report
    from dl_ratelimit import get_pixabay_limiter, pixabay_reset_pause
    from dl_duration import load_min_durations, DurationStats
    from dl_media_io import (
        SourceStats, classify_pexels_pixabay_source,
        classify_failure_message, _url_gets_external_retry,
    )
    from dl_sources import (
        LocExhaustedError, download_wikimedia_commons, download_pixabay_photo,
        download_pixabay_video, download_pexels_photo, download_pexels_video,
        download_direct_media, download_coverr_video, download_loc_gov,
        download_via_ytdlp,
    )

def parse_links(raw_text: str) -> dict:
    """Общий разбор строк 'номер: URL' - используется и для links.txt/
    INPUT_LINKS, и для backup_links.txt/INPUT_BACKUP_LINKS (тот же формат,
    целые номера сегментов - см. докстринг search.py про backup_links.txt)."""
    matches = re.findall(r'(\d+)\s*:\s*(https?://[^\s]+)', raw_text)
    return {int(num_str): url for num_str, url in matches}


class ProgressCounter:
    """Счётчик прогресса скачивания для ОДНОГО вызова parse_and_download_links
    (создаётся внутри неё, глобального состояния не держит). Общий для пула и
    LOC-цикла: один Lock, печать и инкремент под ним - порядок строк совпадает
    с порядком счётчика, проценты не убывают."""

    def __init__(self, total: int):
        self.total = total
        self.done = 0
        self.ok = 0
        self.failed = 0
        self._lock = threading.Lock()

    def run(self, number: int, primary_url: str, backup_url: str = "") -> None:
        """Обёртка вокруг download_number_with_backup: счётчик растёт в finally,
        исключение пробрасывается как раньше."""
        raised = True
        try:
            download_number_with_backup(number, primary_url, backup_url)
            raised = False
        finally:
            prefix = f"{number}: "
            with _failed_items_lock:
                is_failed = raised or any(item.startswith(prefix) for item in FAILED_ITEMS)
            with self._lock:
                self.done += 1
                if is_failed:
                    self.failed += 1
                else:
                    self.ok += 1
                status = "ОШИБКА" if is_failed else "скачан"
                print(
                    f"[ПРОГРЕСС] {self.done}/{self.total} "
                    f"({self.done * 100 / self.total:.0f}%) номер {number}: {status}",
                    flush=True,
                )

    def print_summary(self) -> None:
        if self.total == 0:
            return
        with self._lock:
            print(
                f"[ПРОГРЕСС] Готово: скачано {self.ok}, с ошибкой {self.failed} "
                f"из {self.total}",
                flush=True,
            )


def parse_and_download_links(env_name: str, backup_env_name: str = "") -> None:
    raw_text = os.environ.get(env_name, "")
    if not raw_text:
        print("Список ссылок пуст. Нечего скачивать.")
        return

    print("Начинаю разбор и скачивание файлов...")
    links = parse_links(raw_text)

    if not links:
        print("[ОШИБКА] Не удалось распознать ссылки формата 'номер: ссылка'")
        return

    # backup_env_name может быть пустой строкой (старый сценарий с ручными
    # ссылками, где backup-файла нет вообще) - тогда backup_links остаётся
    # пустым словарём, и download_number_with_backup для каждого номера просто
    # не находит backup (backup_url="") - это нормальный случай, не ошибка.
    backup_links = {}
    if backup_env_name:
        backup_raw_text = os.environ.get(backup_env_name, "")
        if backup_raw_text:
            backup_links = parse_links(backup_raw_text)

    print(
        f"Найдено ссылок для скачивания: {len(links)}"
        + (f" (с backup-ссылкой: {len(backup_links)})" if backup_env_name else "")
    )

    prepare_duration_check(links, backup_links)

    # Раунд 5: LOC остаётся полностью последовательным (не трогаем его rate-limiter
    # логику), всё остальное идёт через ThreadPoolExecutor - см. подробное обоснование
    # в блоке комментариев "Раунд 5" в начале файла. Важно: LOC-цикл ниже запускается
    # СРАЗУ ПОСЛЕ submit() пула, а не после его завершения - это даёт перекрытие по
    # времени (пока LOC ждёт свои 3.2с между запросами, пул параллельно докачивает
    # всё остальное в фоне), а не сложение времени LOC + времени всего остального.
    #
    # Бакет (LOC-последовательный / параллельный пул) определяется ТОЛЬКО по сайту
    # primary-ссылки, backup сюда не влияет - если backup окажется с другого сайта,
    # он всё равно физически безопасен для вызова из любого потока (все rate-limiter'ы
    # сайтов thread-safe сами по себе, см. ThreadRateLimiter/_wikimedia_semaphore/
    # _pexels_pixabay_semaphore выше, а LOC защищён _loc_lock), просто пойдёт туда же,
    # где обрабатывался provider primary для этого number.
    loc_items = []
    other_items = []
    for number, url in links.items():
        if "loc.gov" in url.lower():
            loc_items.append((number, url))
        else:
            other_items.append((number, url))

    print(
        f"[ИНФО] {len(other_items)} файлов пойдут параллельно (до {DOWNLOAD_CONCURRENCY} "
        f"потоков, pexels+pixabay внутри этого пула дополнительно ограничены "
        f"{PEXELS_PIXABAY_CONCURRENCY} потоками - общий ключ), {len(loc_items)} файлов "
        f"LOC - строго последовательно, тем же rate-limiter'ом, что и раньше, запущены "
        f"ОДНОВРЕМЕННО с пулом (не после него)."
    )

    progress = ProgressCounter(len(other_items) + len(loc_items))

    with ThreadPoolExecutor(max_workers=DOWNLOAD_CONCURRENCY) as executor:
        futures = [
            executor.submit(progress.run, number, url, backup_links.get(number, ""))
            for number, url in other_items
        ]

        for number, url in loc_items:
            progress.run(number, url, backup_links.get(number, ""))

        for future in as_completed(futures):
            future.result()  # пробрасываем неожиданные исключения - download_number_with_backup
                              # сам ловит и логирует всё ожидаемое через fail()

    progress.print_summary()



def _attempt_download(number: int, url: str) -> tuple[bool, str]:
    """Один вызов существующего download_media_item (без изменений внутри
    него) - возвращает (успех, текст_ошибки). Текст ошибки берётся из
    последней записи FAILED_ITEMS с префиксом "{number}: ", появившейся за
    время этого вызова."""
    prefix = f"{number}: "
    with _failed_items_lock:
        before = sum(1 for item in FAILED_ITEMS if item.startswith(prefix))
    download_media_item(number, url)
    with _failed_items_lock:
        entries = [item for item in FAILED_ITEMS if item.startswith(prefix)]
    if len(entries) > before:
        return False, entries[-1][len(prefix):]
    ok, reason = verify_downloaded_video(number)
    if not ok:
        fail(number, reason)
        return False, reason
    SOURCE_STATS.add(url)
    return True, ""


def _clear_failed_entries_for(number: int) -> None:
    """Убирает из FAILED_ITEMS промежуточные записи об этом number (после
    неудачного retry/перед переходом на backup) - в конце для этого number
    должна остаться максимум ОДНА итоговая запись (если он так и не скачался),
    а не по одной на каждую промежуточную попытку. Безопасно при параллельных
    потоках - см. комментарий в начале блока: с этим номером в это время
    работает только вызвавший поток."""
    prefix = f"{number}: "
    with _failed_items_lock:
        FAILED_ITEMS[:] = [item for item in FAILED_ITEMS if not item.startswith(prefix)]


def download_number_with_backup(number: int, primary_url: str, backup_url: str = "") -> None:
    """Верхнеуровневая обёртка над download_media_item для одного сегмента:

    1. Пробуем primary_url.
    2. Если провал И маршрут без своей ретрай-логики (_url_gets_external_retry)
       И сбой классифицирован как "transient" - делаем РОВНО ОДИН быстрый
       повторный вызов той же primary_url (без долгого бэкоффа - сразу).
    3. Если всё ещё провал - при наличии backup_url пробуем её (та же логика
       диспетчеризации по сайту, что и для primary - LOC/Wikimedia/yt-dlp
       маршрут для backup отработает своей внутренней логикой точно так же).
    4. Если и backup не спас (или его не было) - одна итоговая запись в
       FAILED_ITEMS через fail(), как раньше делал сам download_media_item.

    Раздельная пометка в лог при успехе через backup - сама site-функция не в
    курсе, что её вызвали как backup (её "[OK] ..." не трогаем), поэтому
    отдельная строка печатается здесь."""
    ok, message = _attempt_download(number, primary_url)

    if not ok and _url_gets_external_retry(primary_url):
        if classify_failure_message(message) == "transient":
            print(
                f"[ИНФО] {number}: похоже на транзиентный сбой соединения "
                f"({message}) - один быстрый повтор той же ссылки перед backup..."
            )
            _clear_failed_entries_for(number)
            ok, message = _attempt_download(number, primary_url)

    if ok:
        return

    if backup_url:
        _clear_failed_entries_for(number)
        print(f"[ИНФО] {number}: primary-ссылка не скачалась ({message}) - пробую backup-ссылку...")
        ok, backup_message = _attempt_download(number, backup_url)
        if ok:
            print(f"[OK] {number}: файл успешно скачан [через backup] ({backup_url})")
            DURATION_STATS.note_backup_success(number)
            return
        message = f"primary не скачался ({message}); backup тоже не скачался ({backup_message})"

    _clear_failed_entries_for(number)
    fail(number, message)


