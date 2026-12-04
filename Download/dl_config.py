import os
import re
import glob
import json
import sys
import random
import time
import threading
import urllib.parse
from urllib.parse import urlparse
import subprocess
import math
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from curl_cffi import requests as cffi_requests
from media_formats import (
    ext_from_name, is_allowed_ext, kind_of_ext, sniff_format, describe_rejected, FormatRejectStats,
)

# Живой прогресс в CI-логе: без этого stdout буферизуется блоками (не построчно, т.к.
# он не привязан к терминалу в GitHub Actions), и все print() из скрипта, скачивающего
# десятки файлов последовательно, могут появиться в логе одним куском в конце шага или
# с большой задержкой - выглядит как "зависло", хотя скрипт всё это время реально
# работал. sys.stdout.reconfigure(line_buffering=True) переключает стандартный вывод на
# построчный флаш немедленно при импорте модуля (до первого print), не заставляя
# добавлять flush=True в каждый print() по всему файлу. PYTHONUNBUFFERED=1 (см.
# download.yml, шаг "Run download script with input") решает ту же задачу ещё раньше -
# полностью отключает буферизацию на уровне интерпретатора, ДО того как этот код вообще
# успевает выполниться - оставлено здесь как подстраховка, если скрипт когда-нибудь
# запустят без этой переменной окружения (например локально).
sys.stdout.reconfigure(line_buffering=True)

OUTPUT_DIR = "downloaded_media"
FORMAT_REJECTS = FormatRejectStats()
# Расширения в URL, которым мы "верим" как заявке формата: если оно есть и не согласуется
# с содержимым (sniff_format) - отказ.
_KNOWN_HINT_EXTS = frozenset({"jpg", "jpeg", "png", "gif", "webp", "tif", "tiff", "pdf",
                              "mp4", "mov", "avi", "webm", "ogv", "mpg", "mpeg", "svg"})
PEXELS_API_KEY = os.environ.get("PEXELS_API_KEY", "")
PIXABAY_API_KEY = os.environ.get("PIXABAY_API_KEY", "")
COVERR_API_KEY = os.environ.get("COVERR_API_KEY", "")

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "*/*",
}

# ---------------------------------------------------------------------------
# Wikimedia — отдельный User-Agent, а НЕ общий BROWSER_HEADERS.
#
# Для остальных сайтов (loc.gov, coverr, generic-cffi) имитация браузера в
# BROWSER_HEADERS - осознанный анти-antibot приём, там UA-браузер - это то, что
# нужно. У Wikimedia наоборот: их API Etiquette прямо требует содержательный,
# идентифицирующий User-Agent (https://www.mediawiki.org/wiki/API:Etiquette),
# а не маскировку под браузер - этот урок уже был извлечён в search.py после
# эпизода с 403 "Please set a user-agent and respect our robot policy" (см.
# SESSION_USER_AGENT там же) и специального оверрайда для wikimedia в
# PREVIEW_HEADERS. download.py этот урок не унаследовал: тут для wikimedia
# по-прежнему шёл общий BROWSER_HEADERS с фейковым Chrome UA - т.е. ровно тот
# профиль ("анонимный, замаскированный под браузер, скриптовый трафик"), по
# которому новый anti-automation rate-limit Wikimedia 2026 года бьёт жёстче
# (см. https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits). Используется
# для ОБОИХ запросов - и к api.php, и к самому файлу (upload.wikimedia.org) -
# т.к. в search.py генерик-UA на превью-запросах (тоже к upload/thumb.
# wikimedia.org) уже давал 403 именно по этой причине.
WIKIMEDIA_HEADERS = {
    "User-Agent": "MediaSearchPipeline/1.0 "
                  "(https://github.com/SOTONATORE/Download; contact: fordlababit@gmail.com)",
    "Accept": "*/*",
}

# ---------------------------------------------------------------------------
# Учёт провалов скачивания (см. download_failed.txt) - раньше каждый [ОШИБКА]
# просто печатался в stdout CI-лога и терялся безвозвратно: чтобы узнать, что и
# почему не скачалось, приходилось руками читать весь лог шага целиком. Теперь
# каждый провал ещё и запоминается в FAILED_ITEMS через fail(), а в конце main()
# при непустом списке пишется download_failed.txt ("номер: причина" построчно) -
# его дальше workflow подмешивает в missing.txt и (только если он не пуст)
# прикладывает к релизу.
# ---------------------------------------------------------------------------

FAILED_ITEMS: list[str] = []
_failed_items_lock = threading.Lock()  # раунд 5: FAILED_ITEMS теперь пишут несколько
                                        # потоков одновременно (list.append сам по себе
                                        # атомарен под GIL, но лок оставлен явно - дешевле
                                        # и понятнее, чем полагаться на детали реализации
                                        # CPython, если код когда-нибудь перенесут).


def fail(number: int, message: str) -> None:
    print(f"[ОШИБКА] {message}")
    with _failed_items_lock:
        FAILED_ITEMS.append(f"{number}: {message}")


def log_429_details(site: str, context: str, resp) -> None:
    """Печатает Retry-After и обрезанное тело ответа при HTTP 429 - раньше на
    прогоне с реальным 429 у Wikimedia в логе не было ничего, кроме самого факта
    статус-кода: ни Retry-After, ни тела ответа код нигде не печатал, поэтому
    нельзя было сказать по факту, что именно ответил сервер (частота по IP,
    per-minute automation-лимит, что-то ещё). context - произвольная строка для
    привязки к конкретному номеру/запросу (у LOC на уровне _loc_get номер файла
    не всегда известен - это общая обёртка и для метаданных, и для файла, поэтому
    здесь не жёстко number, а строка). Работает и для LOC (там та же прореха в
    _loc_get), и для Wikimedia - единая точка, единый формат в логе."""
    retry_after = resp.headers.get("Retry-After", "<нет заголовка>") if resp is not None else "<нет ответа>"
    try:
        body_snippet = resp.text[:300].replace("\n", " ") if resp is not None else "<нет тела>"
    except Exception:
        body_snippet = "<не удалось прочитать тело>"
    print(
        f"[DEBUG] {site} 429 ({context}): Retry-After={retry_after!r}, "
        f"тело (первые 300 симв.): {body_snippet!r}"
    )



def write_failed_report(path: str = "download_failed.txt") -> None:
    """Пишет download_failed.txt ТОЛЬКО если реально что-то не скачалось (FAILED_ITEMS
    непустой) - если всё скачалось успешно, файл вообще не создаётся, чтобы workflow
    мог проверять его существование/непустоту (`[ -s download_failed.txt ]`) и не
    прикладывать к релизу пустой шум."""
    if not FAILED_ITEMS:
        return
    with open(path, "w", encoding="utf-8") as f:
        for line in FAILED_ITEMS:
            f.write(line + "\n")
    print(f"[ИНФО] Не удалось скачать {len(FAILED_ITEMS)} файлов - записано в {path}")


