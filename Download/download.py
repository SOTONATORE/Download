import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
import sys

try:
    from .dl_config import *
    from .dl_config import _KNOWN_HINT_EXTS
    from .dl_ratelimit import *
    from .dl_ratelimit import _extract_retry_after_seconds, _pexels_pixabay_throttled
    from .dl_duration import *
    from .dl_duration import _run_ffprobe, _url_looks_video, _stop, _is_video_file
    from .dl_media_io import *
    from .dl_media_io import _url_gets_external_retry
    from .dl_sources import *
    from .dl_sources import (
        _loc_wait_turn, _loc_raw_get, _loc_get, _loc_redact,
        _loc_get_json, _loc_num, _loc_is_photo,
    )
    from .dl_runner import *
    from .dl_runner import _attempt_download, _clear_failed_entries_for
    from .dl_selftest import _selftest
except ImportError:
    from dl_config import *
    from dl_config import _KNOWN_HINT_EXTS
    from dl_ratelimit import *
    from dl_ratelimit import _extract_retry_after_seconds, _pexels_pixabay_throttled
    from dl_duration import *
    from dl_duration import _run_ffprobe, _url_looks_video, _stop, _is_video_file
    from dl_media_io import *
    from dl_media_io import _url_gets_external_retry
    from dl_sources import *
    from dl_sources import (
        _loc_wait_turn, _loc_raw_get, _loc_get, _loc_redact,
        _loc_get_json, _loc_num, _loc_is_photo,
    )
    from dl_runner import *
    from dl_runner import _attempt_download, _clear_failed_entries_for
    from dl_selftest import _selftest

def main():
    if "--selftest" in sys.argv:
        _selftest()
        return
    try:
        get_pixabay_limiter()  # неверный PIXABAY_REQUESTS_PER_MINUTE - остановка до скачивания
    except ValueError as e:
        _stop(str(e))
    if os.path.exists(OUTPUT_DIR):
        import shutil
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    parse_and_download_links("INPUT_LINKS", "INPUT_BACKUP_LINKS")
    write_failed_report()
    print("[ИНФО] " + DURATION_STATS.summary_line())

    counts = {}
    for name in os.listdir(OUTPUT_DIR):
        e = ext_from_name(name)
        counts[e] = counts.get(e, 0) + 1
    saved = ", ".join(f"{e}: {counts.get(e, 0)}" for e in ("jpg", "png", "mp4", "mov", "avi"))
    rejects = FORMAT_REJECTS.summary_line()
    print("[ИНФО] " + (f"(до backup) {rejects}. " if rejects else "") + f"Сохранено: {saved}")
    print("[ИНФО] " + SOURCE_STATS.summary_line())
    print("[ИНФО] " + get_pixabay_limiter().stats.summary_line())


if __name__ == "__main__":
    main()
