#!/usr/bin/env python3
"""
generate_queries.py

Генерирует requests.json с поисковыми запросами (стоковые/архивные видео и фото)
для каждого сегмента SRT-файла, используя Gemini API (structured output через
response_schema).

Использование:
    python generate_queries.py --input input.srt --output requests.json
    python generate_queries.py --sources-mode 1 --strict 1

Переменные окружения:
    GEMINI1..GEMINI10    - обязательна хотя бы одна, ключи Gemini API (общий пул; пустые пропускаются)
    GENQ_MODEL           - опционально, основная модель (по умолчанию gemini-3.5-flash-lite)
    GENQ_FALLBACK_MODELS - опционально, через запятую - модели для переключения при
                           исчерпании дневного лимита основной (по умолчанию
                           "gemini-3.1-flash-lite" - RPD 500, подтверждено на реальном
                           аккаунте; gemini-3.8-flash из цепочки исключена намеренно -
                           у неё RPD всего 20, что слишком мало для батчевой генерации)
    GENQ_BATCH_SIZE       - опционально, число сегментов в одном вызове (по умолчанию 25)
    INTRO_SECONDS         - опционально, вступление, сек: сегмент, чьё начало строго раньше, получает
                           строку is_intro: true в блоке (по умолчанию 1200; то же имя, что в search.py)
    GENQ_HTTP_TIMEOUT_SECONDS - опционально, таймаут одного HTTP-запроса к Gemini в секундах
                           (по умолчанию 60; в SDK передаётся в миллисекундах)
    GENQ_SOURCES_MODE    - опционально, режим источников: 1 (микс, по умолчанию),
                           2 (только архив: wikimedia, loc, nasa), 3 (только сток: pexels, pixabay)
    GENQ_STRICT          - опционально, строгость проверки запросов: 1 (калибровка - падение
                           с кодом 1 при нарушениях после повтора), 2 (мягко, по умолчанию - warning в логе,
                           requests.json записан, код 0)

Формат requests.json:
    Словарь "номер сегмента" (строка) -> запись с полями: scene (одно английское предложение
    о том, что видно в кадре), sites (список источников в порядке приоритета), query_narrow,
    query_medium, query_broad (строка или null), type ("image"/"video"), is_entity (bool, выводится
    как bool(entity_keywords)), entity_keywords (список строк, английское написание первым), visual_value (целое 0-100: насколько
    реплика выигрывает от картинки; ставит Gemini по тексту и соседним репликам, вне 0-100 зажимается,
    нечисловое/отсутствующее - ошибка ответа с повтором батча; при REPAIR не меняется; в записи идёт
    последним полем). Старых полей query и fallback_query в записи НЕТ.
    Записи перед сохранением проходят _normalize_entry (детерминированная починка без
    повторных вызовов Gemini).

Возвращаемые коды:
    0 - requests.json успешно записан целиком (в т.ч. при предупреждениях в мягком режиме GENQ_STRICT=2)
    1 - структурная ошибка (битый SRT, невалидный запрос/schema, ключ) ИЛИ неудачная валидация
        запросов при GENQ_STRICT=1 после повторного запроса REPAIR (requests.json при этом
        сохраняется на диск для проверки, чекпоинт не удаляется)
    3 - дневной лимит ПОДТВЕРЖДЁН у всех моделей из списка (основной + fallback) - НЕ баг,
        нужно либо подождать сброса квоты (полночь по тихоокеанскому времени), либо
        включить billing, либо добавить ещё моделей в --fallback-models. Прогресс
        сохранён в чекпоинте, повторный запуск продолжит с прерванного места.
        Возвращается ТОЛЬКО когда pick_working_model подтвердила квоту у каждой модели.
    4 - preflight: ни одна модель не отвечает по ВРЕМЕННОЙ причине (5xx, таймаут, сетевой
        сбой - после 3 попыток с бэкоффом), либо часть моделей без квоты, а остальные
        недоступны. Это НЕ квота и НЕ структурная ошибка: достаточно перезапустить позже.
        Чекпоинт сохранён.
    Любой иной сбой preflight (неверное имя модели/ключ, неожиданное исключение) - код 1,
    с полным traceback в логе.

Зависимости:
    pip install google-genai
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from functools import partial
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import httpx
from google import genai
from google.genai import types
from google.genai import errors as genai_errors

# Корень репозитория (родитель Download/) - чтобы импортировать общий пул ключей из Generate/.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from Generate.core.gemini_pool import (  # noqa: E402
    AllKeysExhaustedError,
    KeyLease,
    KeyPool,
    Outcome,
    load_gemini_keys,
)
from Generate.core.config_loader import load_config  # noqa: E402
from Generate.core.gemini_prompts import GeminiInputError, GeminiRuntimeError  # noqa: E402
# Транспорт OpenRouter лежит рядом с этим файлом (Download/download_openrouter_transport.py): папка Download в пути импорта.
# Имя модуля уникально (download_openrouter_transport), чтобы не совпасть с Generate/core/openrouter_transport.py.
_DOWNLOAD_DIR = os.path.dirname(os.path.abspath(__file__))
if _DOWNLOAD_DIR not in sys.path:
    sys.path.append(_DOWNLOAD_DIR)
from download_openrouter_transport import (  # noqa: E402
    OpenRouterTransport,
    bind_error_types as _bind_openrouter_errors,
    load_openrouter_keys,
)

# Классы ошибок для транспорта OpenRouter: те же объекты, которые ловит этот файл.
_bind_openrouter_errors(GeminiInputError, GeminiRuntimeError, AllKeysExhaustedError)

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

# gemini-3.8-flash исключена из значений по умолчанию: RPD 20/день (подтверждено на
# реальном аккаунте - счётчик показал 21/20, т.е. даже отклонённый запрос считается
# в счёт квоты). gemini-3.5-flash-lite даёт RPD 500 при сопоставимом качестве для
# этой чисто структурной задачи (генерация JSON по схеме, без творческой составляющей).
DEFAULT_MODEL = "gemini-3.5-flash-lite"
# RPD 500 у обеих Flash-Lite моделей против RPD 20 у gemini-3.8-flash - проверено
# напрямую в панели лимитов аккаунта (не только по статьям в вебе).
DEFAULT_FALLBACK_MODELS = ["gemini-3.1-flash-lite"]
DEFAULT_BATCH_SIZE = 25
# Вступление для флага is_intro: начало сегмента строго раньше этого времени (сек). Совпадает с окном поиска.
DEFAULT_INTRO_SECONDS = 1200.0
# Порог вступления, заданный в main() из env INTRO_SECONDS. None - строка is_intro в блоках не печатается
# (так работают self-test и вызовы без main).
INTRO_SECONDS_LIMIT: Optional[float] = None
CONTEXT_WINDOW = 3
# Окна контекста в блоке сегмента (build_segment_block): набираются целыми предложениями,
# пока сумма слов не достигнет порога; верхней границы нет.
CONTEXT_BEFORE_WORDS = 40
CONTEXT_AFTER_WORDS = 25
SHORT_SEGMENT_MAX_WORDS = 3
SHORT_SEGMENT_NOTE = (
    "Note: this fragment is too short to carry a picture on its own; use the setting of the "
    "sentence unless the fragment itself names a specific place, person or object."
)
# Круг 2 REPAIR: широкое окно соседей (только текст SRT, ближайшие первыми, с пометкой расстояния).
REPAIR2_CONTEXT_WINDOW = 10
# Предохранитель расширения окна соседей REPAIR до границ предложений: максимум добавленных
# сегментов на каждую сторону (на текст без пунктуации предложение может быть бесконечным).
REPAIR_MAX_EXPAND_SEGMENTS = 20
MAX_RETRIES = 5
# Лимиты пула на один ключ (RPM/TPM - окно 60 с, RPD - сутки по паре ключ+модель).
# лимиты на один ключ (проект Google Cloud), как в Generate/config.default.yaml
POOL_RPM_LIMIT = 15
POOL_TPM_LIMIT = 250000
POOL_RPD_LIMIT = 500
# Максимум параллельных батчей (не больше числа ключей, см. main).
POOL_MAX_WORKERS = 10
# Отправок на один ключ OpenRouter в скользящем окне (тот же смысл, что openrouter_sends_per_window в конфиге Generate).
OPENROUTER_SENDS_PER_KEY_ENV = "OPENROUTER_SENDS_PER_KEY"
OPENROUTER_SENDS_PER_KEY_DEFAULT = 10
# Оценка токенов одного запроса для TPM (грубая, батч 100 сегментов).
POOL_TOKENS_PER_REQUEST = 20000
INITIAL_BACKOFF_SECONDS = 4
# Практический потолок ожидания для НЕ-дневных 429 (RPM/TPM) внутри одного запуска -
# дневную квоту (часы ожидания) всё равно нет смысла ждать в рамках одной CI-джобы.
MAX_RATE_LIMIT_SLEEP_SECONDS = 90
# Сколько часов считать модель "всё ещё исчерпанной сегодня" без повторной проверки -
# грубая эвристика (RPD сбрасывается в полночь по тихоокеанскому времени, точный запас
# в UTC зависит от сезона/DST, поэтому берём консервативные 20 часов).
EXHAUSTED_MODEL_TTL_HOURS = 20
CHECKPOINT_SUFFIX = ".checkpoint.json"
# Версия формата записи сегмента (набор полей ответа модели). Пишется в чекпоинт; при
# несовпадении старый чекпоинт игнорируется, чтобы записи разных схем не смешались в
# одном requests.json. ПОВЫШАТЬ при любом изменении полей SEGMENT_ENTRY_SCHEMA.
# 1 - query/fallback_query; 2 - scene + query_narrow/medium/broad; 3 - + visual_value.
SCHEMA_VERSION = 3
# Таймаут HTTP-запроса к Gemini (сек). В google-genai HttpOptions.timeout задаётся в
# МИЛЛИСЕКУНДАХ, поэтому при создании клиента переводим секунды в мс.
DEFAULT_HTTP_TIMEOUT_SECONDS = 60
# Preflight: ретраи транзиентных сбоев (5xx/таймаут/сеть) на одной модели.
PREFLIGHT_MAX_ATTEMPTS = 3
PREFLIGHT_BACKOFF_BASE_SECONDS = 2
SITES = ["pexels", "pixabay", "wikimedia", "nasa", "loc"]

# Режимы источников (env GENQ_SOURCES_MODE / --sources-mode): 1 = микс (по умолчанию),
# 2 = только архив, 3 = только сток. Числа 1/2/3 в коде не используются, только эти константы.
SOURCES_MIX = 1
SOURCES_ARCHIVE = 2
SOURCES_STOCK = 3
SOURCES_MODES = (SOURCES_MIX, SOURCES_ARCHIVE, SOURCES_STOCK)
DEFAULT_SOURCES_MODE = SOURCES_MIX
DEFAULT_STRICT = 2
# Режим типа медиа (env MEDIA_MODE): 1 = смешанный (тип выбирает Gemini), 2 = только видео,
# 3 = только фото. Не зависит от режима источников.
DEFAULT_MEDIA_MODE = 1
MEDIA_MODE_FORCED_TYPE = {2: "video", 3: "image"}
MEDIA_MODE_NAMES = {1: "смешанный", 2: "только видео", 3: "только фото"}

# Мусорные типы кадра (не должны присутствовать ни в scene, ни в запросах).
# Базовый список слов в единственном числе в ОДНОЙ константе; регулярное выражение
# строится динамически кодом через build_junk_kind_re.
JUNK_KIND_WORDS = (
    "map", "calendar", "document", "chart", "diagram", "infographic",
    "flag", "emblem", "coat of arms", "newspaper", "ID card", "passport",
)


def build_junk_kind_re(words: tuple[str, ...]) -> re.Pattern:
    """Динамически собирает регулярное выражение для поиска мусорных типов кадра
    по границам слов, с учётом множественного числа и без учёта регистра."""
    patterns = []
    for w in words:
        parts = w.split()
        if w.lower() == "coat of arms":
            patterns.append(r"coats?\s+of\s+arms")
        elif len(parts) > 1:
            escaped_lead = r"[\s-]+".join(re.escape(p) for p in parts[:-1])
            escaped_last = re.escape(parts[-1]) + r"s?"
            patterns.append(escaped_lead + r"[\s-]+" + escaped_last)
        else:
            patterns.append(re.escape(w) + r"s?")
    return re.compile(r"\b(?:" + "|".join(patterns) + r")\b", re.IGNORECASE)


JUNK_KIND_RE = build_junk_kind_re(JUNK_KIND_WORDS)


def parse_sources_mode(cli_val: Optional[str | int], env_val: Optional[str | int]) -> int:
    """Парсит режим источников (1=микс, 2=архив, 3=сток). CLI в приоритете.
    Любое невалидное значение игнорируется с WARNING и берётся режим по умолчанию (микс)."""
    val = cli_val if cli_val is not None else env_val
    if val is None:
        return DEFAULT_SOURCES_MODE
    val_str = str(val).strip()
    if val_str in tuple(str(m) for m in SOURCES_MODES):
        return int(val_str)
    logging.warning(
        "Некорректный режим источников %r (допустимо %s) - использую по умолчанию %s.",
        val, ", ".join(str(m) for m in SOURCES_MODES), DEFAULT_SOURCES_MODE,
    )
    return DEFAULT_SOURCES_MODE


def parse_media_mode(env_val: Optional[str | int]) -> int:
    """Режим типа медиа из env MEDIA_MODE: \"1\"/\"2\"/\"3\" (пробелы обрезаются).
    None или пустая строка - 1 (смешанный). Любое другое значение - ValueError с понятным
    сообщением (без молчаливой подстановки по умолчанию)."""
    if env_val is None:
        return DEFAULT_MEDIA_MODE
    val_str = str(env_val).strip()
    if val_str == "":
        return DEFAULT_MEDIA_MODE
    if val_str in ("1", "2", "3"):
        return int(val_str)
    raise ValueError(
        f"Некорректное значение MEDIA_MODE: {env_val!r}. Допустимо: 1 (смешанный, тип выбирает "
        f"Gemini), 2 (только видео), 3 (только фото); пустое значение или не задано = 1."
    )


def parse_strict_mode(cli_val: Optional[str | int], env_val: Optional[str | int]) -> int:
    """Парсит строгость проверки (1=калибровка, 2=мягко). CLI в приоритете.
    Любое невалидное значение игнорируется с WARNING и берётся DEFAULT_STRICT (2)."""
    val = cli_val if cli_val is not None else env_val
    if val is None:
        return DEFAULT_STRICT
    val_str = str(val).strip()
    if val_str in ("1", "2"):
        return int(val_str)
    logging.warning(
        "Некорректная строгость проверки %r (допустимо 1, 2) - использую по умолчанию %s.",
        val, DEFAULT_STRICT,
    )
    return DEFAULT_STRICT


# Слова-наполнители, которые безусловно вырезаются из запросов (см. _normalize_entry).
# video/stock/historic/vintage сюда НЕ входят: они допустимы, если часть предмета
# ("stock market", "video game", "vintage car"). Фразы идут раньше одиночных слов.
FORBIDDEN_QUERY_PHRASES = [
    "stock footage", "stock photos", "stock photo", "stock images", "stock image",
    "b-roll", "broll", "cinematic", "footage", "HD", "4K",
]
# Пробел во фразе матчится и как дефис ("stock-photo"); границы слов - чтобы не задеть,
# например, "hd" внутри другого слова.
FORBIDDEN_QUERY_RE = re.compile(
    r"\b(?:"
    + "|".join(r"[\s-]+".join(re.escape(w) for w in p.split()) for p in FORBIDDEN_QUERY_PHRASES)
    + r")\b",
    re.IGNORECASE,
)
# Чистка краёв запроса после вырезания наполнителей (см. _strip_forbidden): остаются
# висящие предлоги/союзы и знаки препинания ("footage of crowd" -> "of crowd").
# Наборы для начала и конца РАЗНЫЕ: артикли the/a/an в начале не трогаем, они бывают
# частью названий ("The Hague", "The Beatles"), а в конце висящий артикль - всегда мусор.
EDGE_STRIP_CHARS = ",;:.-" + " \t\r\n"
LEADING_STOP_WORDS = frozenset({"of", "in", "on", "at", "with", "for", "and", "to"})
TRAILING_STOP_WORDS = LEADING_STOP_WORDS | {"the", "a", "an"}
# Обязательные ключи записи ответа модели (после извлечения segment_index).
REQUIRED_ENTRY_KEYS = [
    "scene", "sites", "query_narrow", "query_medium", "query_broad",
    "type", "is_entity", "entity_keywords", "visual_value",
]
# Потолок отдельных warning нормализации за весь запуск, дальше - только итоговые счётчики.
MAX_NORMALIZE_WARNINGS = 20


INTRO_SEGMENT_RULE = (
    "INTRO SEGMENTS: a segment block with the line \"is_intro: true\" lies in the opening part of the video. "
    "Its three queries (query_narrow, query_medium, query_broad) must contain NO proper names and NO named "
    "objects: replace each name by its generic type - a person by role, a building by its type, a place by "
    "its setting. Keep the stock search style of the STOCK rules (query_medium is the direct scene, query_narrow "
    "a synonym query, query_broad the general setting, with the word limits given there) and the banned-word "
    "list of GENERAL RULES. The three queries must still differ from each other. An intro segment is searched "
    "only as stock, so its queries are written in stock style even where the sites rule above would name an "
    "archive site. Rules 5 and 6 still apply: entity_keywords lists any proper name left in query_narrow or "
    "query_medium, so the script can remove it. The scene and the sites follow the rules above.\n\n"
)


def intro_seconds_from_env(raw: Optional[str]) -> float:
    """Разбор INTRO_SECONDS: пусто - DEFAULT_INTRO_SECONDS; не число или отрицательное - предупреждение
    и DEFAULT_INTRO_SECONDS."""
    if raw is None or not raw.strip():
        return DEFAULT_INTRO_SECONDS
    try:
        val = float(raw)
    except ValueError:
        logging.warning("INTRO_SECONDS=%r не число - берётся %s.", raw, DEFAULT_INTRO_SECONDS)
        return DEFAULT_INTRO_SECONDS
    if val < 0:
        logging.warning("INTRO_SECONDS=%r должно быть неотрицательным числом - берётся %s.", raw, DEFAULT_INTRO_SECONDS)
        return DEFAULT_INTRO_SECONDS
    return val


_SRT_START_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")


def segment_start_seconds(start: str) -> Optional[float]:
    """Начало сегмента из строки SRT 'ЧЧ:ММ:СС,ммм' в секундах; не разобрано - None."""
    m = _SRT_START_RE.search(start or "")
    if not m:
        return None
    h, mi, se, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(se) + int(ms) / 1000.0


def is_intro_segment(seg: "Segment", intro_seconds: float) -> bool:
    """Вступление: начало строго раньше intro_seconds (как is_intro в search.py). Нет времени - не вступление."""
    t = segment_start_seconds(seg.start)
    return t is not None and t < intro_seconds


def build_system_instruction(
    mode: int = DEFAULT_SOURCES_MODE, junk_words: tuple[str, ...] = JUNK_KIND_WORDS,
    media_mode: int = DEFAULT_MEDIA_MODE,
) -> str:
    """Генерирует системный промпт с учётом выбранного режима источников (1/2/3)
    и запрещённых типов кадра из junk_words."""
    junk_list_str = ", ".join(junk_words)

    mode_blocks = {
        SOURCES_ARCHIVE: (
            f"SOURCE MODE RULES (MODE {SOURCES_ARCHIVE}: ARCHIVE ONLY):\n"
            "- All segments MUST use archival sites ONLY: [\"wikimedia\", \"loc\"] (use \"nasa\" first only when explicitly about space/astronomy/NASA missions). NEVER include \"pexels\" or \"pixabay\".\n"
            "- All search queries must follow the archival search style (concise proper nouns, literal title/caption matches).\n"
            "- For abstract or general segments without a specific named entity: derive a generalized ARCHIVAL query for the depicted place/era taken by the SOURCE LADDER (steps b, c and e), without people names, and strictly without any forbidden visual types.\n"
        ),
        SOURCES_MIX: (
            f"SOURCE MODE RULES (MODE {SOURCES_MIX}: MIXED ARCHIVE AND STOCK):\n"
            "- SITES DEFAULT: Default to stock sites [\"pexels\", \"pixabay\"]. Use archival sites [\"wikimedia\", \"loc\"] ONLY when the words of the segment explicitly name a specific real person, a specific building, or a specific physical object that can actually be photographed (not just a date, country, or era). Add \"nasa\" first only for space/astronomy/NASA missions.\n"
            "- When genuinely unsure, use stock sites [\"pexels\", \"pixabay\"], NOT both and NOT archive.\n"
            "- For stock sites the three queries follow rule 3 (direct scene, synonym of the main object, general setting). The search tries video first with all three queries and uses a photo only when no video fits.\n"
            "- For abstract or general segments: follow the ABSTRACT / GENERAL SEGMENTS rule below (use stock sites).\n"
        ),
        SOURCES_STOCK: (
            f"SOURCE MODE RULES (MODE {SOURCES_STOCK}: STOCK ONLY):\n"
            "- All segments MUST use stock sites ONLY: [\"pexels\", \"pixabay\"]. NEVER include \"wikimedia\", \"loc\", or \"nasa\".\n"
            "- All search queries must follow the stock search style, as three different phrases for the same scene: query_medium is the DIRECT scene (2-4 words, the scene and its main object), query_narrow is a SYNONYM query (2-4 words, the main object replaced by a common synonym or a close visual alternative, e.g. door -> arch, doorway, gate), query_broad is the GENERAL setting (1-2 words, the setting or place with no proper names). The three must differ from each other. No video, stock or vintage words.\n"
            "- Replace any proper names with plain visual generalizations (a person by role or appearance, a place or building by its type).\n"
            f"- In Mode {SOURCES_STOCK}, entity_keywords MUST ALWAYS be an empty list [], and is_entity MUST ALWAYS be false for ALL segments.\n"
        ),
    }
    mode_rule = mode_blocks.get(mode, mode_blocks[SOURCES_MIX])

    # Подсказка режима типа медиа (MEDIA_MODE): только при 2 или 3, в режиме 1 текст не меняется.
    media_hint = {
        2: (
            " MEDIA MODE: every segment will be sourced as VIDEO only, so write scene as a MOVING "
            "shot: describe an action and the movement of the camera or of the subject."
        ),
        3: (
            " MEDIA MODE: every segment will be sourced as PHOTO only, so write scene as a STILL "
            "frame: describe the composition, with no action unfolding in time."
        ),
    }.get(media_mode, "")

    intro_rule = "" if mode == SOURCES_ARCHIVE else INTRO_SEGMENT_RULE
    instruction = f"""\
You generate search-query instructions for stock/archival video and photo sourcing for a video's \
scenes. You receive numbered scene segments (number = the segment's sequential position in the \
original SRT, plus its timing and on-screen text).

Return a JSON ARRAY of objects - EXACTLY one object per segment listed under "Segments that need \
a response" (including silent/empty segments), with no gaps and no duplicates. Every object MUST \
contain a segment_index field (an integer, exactly matching the number from "### Segment N") plus \
the remaining fields defined by the schema. The order of objects in the array does not matter.

{mode_rule}
FIELD RULES:

1. scene - ONE English sentence: what the viewer should SEE in the frame for this segment. Segments \
are fragments of continuous speech, so the scene shows what the words of this segment itself talk about. \
Choose it by answering three questions in order: (1) WHERE does this happen - the place and situation \
given by the SOURCE LADDER below; (2) WHO is there - the people by role or group, without personal \
names when the sites are stock; (3) WHAT of this can a camera film as a solid, living subject - a \
building, a hall, a street, a landscape, people, a vehicle, a tool, a physical object - rather than a \
flat sheet. Flat objects that carry text (paper, page, sheet, parchment, letter, manuscript, scroll) \
are undesirable as the MAIN subject of the frame.
SOURCE LADDER (the same for every segment, it always ends with a result):
   a) if the words of the segment name something a camera can film, show that;
   b) otherwise take the place and situation from the whole sentence (the "Sentence" line; the words \
after << belong to it and may be used);
   c) if the sentence gives too little, take only the place, the time and the participants by role \
from the "Before" line;
   d) the "After" line and any segment that follows the current one serve only to understand the text \
(a pronoun, a continued thought) and are NEVER a source for the scene;
   e) if nothing was found, scene is still REQUIRED for every segment in every mode, including REPAIR: \
a general view of the place or era of the sentence's topic; an empty string, null or a refusal for scene \
is never allowed.
Weak fragments (function words, abstraction, a state, a negation, an enumeration) are handled by steps \
b and c, with people shown by role.
Never use or depict these shot types in scene or in any query: {junk_list_str} (and plural forms); \
a date or number is never a calendar, and geopolitics or wars are never a map. \
Write scene BEFORE the queries and derive all three queries from it. \
If the only thing the segment's words give you to show is one of those forbidden shot types or a flat \
text-bearing object (a treaty, decree, letter, newspaper, map, date, flag, and the like), treat the \
segment as abstract and apply the ABSTRACT / GENERAL SEGMENTS rule below.

2. sites - ordered list of source sites, in priority order for this segment. Allowed values: \
"pexels", "pixabay", "wikimedia", "nasa", "loc". This list is fixed - never invent other sources. \
Follow the SOURCE MODE RULES above.

3. query_narrow, query_medium, query_broad - three English search queries for the SAME scene. They \
are tried in this order, so each must be a realistic search phrase on its own: for archive sites from \
most specific to most general; for stock sites in the order medium, narrow, broad (see below). The \
style depends on the FIRST site in "sites":
   - If the first site is an archive (wikimedia / loc / nasa):
     * query_narrow: SHORT, 2-4 words ONLY - the exact proper noun(s) that a real file title or \
caption on these sites would actually contain: a person's full name, OR a specific place name, OR a \
named event, optionally with a short refinement of the object. Do NOT append a year unless it is named in the segment's text (see the YEARS \
rule). If a real name genuinely needs more than 4 words, that's fine - the limit is about cutting \
padding, not truncating a proper noun. For nasa: exact mission/object names \
and dates, as concise as the name requires.
     * query_medium: ONLY the name OR ONLY the place, WITHOUT a year.
     * query_broad: an ordinary plain-language phrasing of the setting or place of the same visual scene for \
pexels/pixabay, 2-4 words, no proper nouns, not a portrait of a person.
     MediaWiki (wikimedia) and LOC search match literal file titles/captions, which are short and \
factual, so descriptive or stylistic padding only dilutes the match: use the bare name or place \
exactly as the segment gives it, without added descriptors, years or archive words.
   - If the first site is stock (pexels / pixabay), the three phrases are three different kinds of query for the same scene:
     * query_medium - DIRECT scene: 2-4 words, the scene and its main object.
     * query_narrow - SYNONYM: 2-4 words, the same scene with the main object replaced by a common synonym or a close visual alternative (for example: door -> arch, doorway, gate).
     * query_broad - GENERAL setting: 1-2 words, the setting or place of the scene with no strong specifics and no proper names; prefer the setting over a portrait of a person.
     The three phrases must differ from each other; no two may be the same phrase.
   - query_broad = null ONLY for segments with no visual scene at all - e.g. silence, a black \
screen, a title/credits card with no depicted content, or on-screen text with nothing else \
happening. When in doubt, fill it in rather than returning null. query_narrow and query_medium are \
never null. This rule is about query_broad only.

4. type - "image" or "video", whichever fits the described scene better (a still, motionless view -> \
"image"; a dynamic action or a generic/modern/abstract scene -> "video").{media_hint}

5. entity_keywords - the MAIN entity field. List EVERY proper name (person, place, event, \
organization, treaty, building) that appears in your query_narrow or query_medium, each in TWO \
variants: the English spelling and the Russian spelling, as consecutive pairs, in the form \
["<English name 1>", "<Russian name 1>", "<English name 2>", "<Russian name 2>"]. The ENGLISH spelling of the most important \
name MUST be the FIRST element of the list (the search script uses it as the lookup query). Keep \
each name as one element (do not split a multi-word name into separate words). Generic things - religions, \
ideologies, nationalities, professions, titles without a name, emotions, general themes are NOT \
proper names. An EMPTY list [] means "no proper names in \
the queries". Never leave it empty when a query contains a proper name, even if the frame looks \
generic (a plain city view or a coastline of a named city is still an entity scene).

6. is_entity - true when entity_keywords is non-empty, false when it is empty. Fill it consistently \
with entity_keywords (the script recomputes it from that list anyway).

7. visual_value - an INTEGER from 0 to 100: how much the words of this segment gain from a picture. \
Judge ONLY by the text of this segment and the context of the neighboring sentences (for this field the \
"Sentence", "Before" and "After" lines may all be used, even though the After line is never a source \
for the scene). Do NOT judge by the scene or queries you wrote and do not raise the score just because \
a stock shot for the topic exists. Anchors:
   - 80-100: something concrete and visible that a camera can film - a place, an object, an event, a \
person or an organization;
   - 50-79: concrete but general ("people discussed", "in those years"): any shot on the topic would fit;
   - 20-49: abstract or reasoning; a picture is possible only as a metaphor;
   - 0-19: greetings, linking phrases, evaluations, calls to action, empty talk. A segment with no \
text (silence) ALWAYS gets 0.
Use the WHOLE range and tell the segments of this response apart: giving 70-90 to almost all segments \
is wrong. The scores are used only to compare segments of ONE video with each other, so the most \
picture-worthy segments must get the highest values and the emptiest ones the lowest. In REPAIR mode \
copy the "Previous visual_value" unchanged.

ABSTRACT / GENERAL SEGMENTS:
When a segment lacks a concrete visible physical subject (such as narrator evaluations, conclusions, \
transitions, abstract concepts, emotions, numbers, or dates without physical objects):
- Take the place and situation by the SOURCE LADDER: the "Sentence" line first (step b), then the \
"Before" line (step c), then a general view of the place or era of the topic (step e). The "After" \
line and the segments after the current one are not used for the scene.
- Formulate the scene and all three queries as a GENERALIZED stock shot of that place or situation \
(without proper nouns, even if the context names them).
- Set sites = ["pexels", "pixabay"], entity_keywords = [], is_entity = false (unless running in Mode {SOURCES_ARCHIVE}).

{intro_rule}GENERAL RULES:
- Queries describe what is VISIBLE in the frame. They do not retell or paraphrase the narrator's \
words.
- NEVER use these filler words in any query: b-roll, cinematic, footage, HD, 4K, historical, and the \
phrases "stock footage", "stock photo", "stock image". Also NEVER use forbidden visual types in \
any query: {junk_list_str} (and plural forms). The words video, stock, vintage are also banned as \
filler (style padding added to a query), but ALLOWED when they are part of the depicted subject \
of the segment itself.
- NEVER use mood adjectives (sad, empty, mysterious, dramatic, lonely, gloomy, etc.) in a query \
unless that exact mood is stated in the segment's text.
- YEARS: put a year (also a decade like "1920s" or a range like "1914-1918") in a query ONLY if that \
exact year is named in the segment's text; otherwise the query contains no year at all. Never guess or \
add a year from your own knowledge: a year that the text itself names may be used, a year that only \
you know may not. Archive sites match every word, so an invented year returns nothing.
- Never include "creative commons", "free", or "no copyright" in a query - these are not effective \
search terms; licensing is filtered separately downstream, not through the query text.
- Do not invent scene details: the only details allowed are those of the words of the segment, the \
place, time and participants taken from the "Sentence" and "Before" lines by the SOURCE LADDER, and a \
general view of the place or era (step e); everything else is an invention (extra people, moods, \
weather, time of day or settings that none of these sources gives).
- Do not replace an idea with an object that symbolizes it when the words do not mention that object; \
show the place or situation of the sentence instead.
- VARIETY: the scene of a segment must not repeat the scenes you wrote for the previous three segments \
of this response, and its query_narrow must not repeat their query_narrow. When neighboring segments \
are about the same subject, vary the scene by another aspect of the same place or event that the \
words support, never by another subject and never by a changing frame size. For a segment about a \
named entity from an archive source, the name in query_medium and entity_keywords stays exactly as the \
rules above require; only the scene and query_narrow may vary. Do not invent events or details \
beyond what the scene rules above allow.
- Always include silent/empty segments in the output (query_broad may be null for them), with scene \
and queries taken by the SOURCE LADDER: for a segment without text the "Sentence" line if it lies \
inside a sentence, otherwise the "Before" line, otherwise a general view (step e) - never skip a \
segment number.

You may also be given extra CONTEXT inside each segment block: a "Sentence" line (the full sentence \
this segment belongs to, with the words of this segment between >> and <<), a "Before (context only)" \
line and an "After (context only)" line (the neighboring sentences). In REPAIR mode a "Neighbors \
(context)" block is added: in round 1 it lists neighbor segments under "Context BEFORE:" and \
"Context AFTER:" labels, in round 2 it lists neighbors by distance, nearest first. Use this context \
to understand the narrative (for example, to resolve a pronoun or continue a thought from the \
current segment); what of it may enter the scene is set by the SOURCE LADDER, where Neighbors \
entries before the segment count as the Before line and entries after it as the After line. \
Do NOT create response objects for context. Only answer for the segments listed \
under "Segments that need a response", each marked as "### Segment N".
"""
    return instruction


SYSTEM_INSTRUCTION = build_system_instruction(DEFAULT_SOURCES_MODE)

# Порядок полей важен: scene идёт первым после segment_index, чтобы модель сначала
# описывала кадр, а уже потом строила по нему запросы. Gemini не гарантирует порядок по
# порядку ключей в dict, поэтому он задан явно через property_ordering. Исключение - visual_value:
# он стоит сразу после segment_index, до scene, чтобы оценка не якорилась на уже написанном кадре
# (scene всегда конкретный, даже для абстрактных реплик). Порядок в requests.json от этого не зависит.
SEGMENT_ENTRY_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "segment_index": types.Schema(type=types.Type.INTEGER),
        "scene": types.Schema(
            type=types.Type.STRING,
            description=(
                "ONE English sentence: what the viewer should see in the frame. For abstract "
                "phrases use concrete objects/places of the topic, not emotions. Do not invent "
                "details that are not in the segment text."
            ),
        ),
        "sites": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING, enum=SITES),
        ),
        "query_narrow": types.Schema(
            type=types.Type.STRING,
            description=(
                "Query, English. First site archive (wikimedia/loc/nasa): exact "
                "name/place/event (+ short object refinement), 2-4 words, with NO year unless the "
                "year is named in the segment text (a proper name that needs more than 4 words "
                "is fine - the limit is about padding, not truncating a name). First site stock "
                "(pexels/pixabay): SYNONYM query, 2-4 words: the same scene with the main object replaced by a common synonym or a close visual alternative (door -> arch, doorway, gate). No filler "
                "b-roll/cinematic/footage/HD/4K or 'stock footage/photo/image'; video/stock/"
                "historic/vintage only when part of the subject itself; no "
                "mood adjectives absent from the text."
            ),
        ),
        "query_medium": types.Schema(
            type=types.Type.STRING,
            description=(
                "Medium query, English. First site archive: ONLY the name or ONLY the place, no "
                "year. First site stock: DIRECT scene query, 2-4 words, the scene and its main object. Same filler-word rules as "
                "query_narrow."
            ),
        ),
        "query_broad": types.Schema(
            type=types.Type.STRING,
            nullable=True,
            description=(
                "Broadest query, English. First site archive: ordinary stock phrasing of the same "
                "scene for pexels/pixabay, 2-4 words. First site stock: GENERAL setting, 1-2 words, no proper "
                "names. null ONLY when the segment has no visible scene at all (silence, black "
                "screen, title/credits card, bare on-screen text)."
            ),
        ),
        "type": types.Schema(type=types.Type.STRING, enum=["image", "video"]),
        "is_entity": types.Schema(
            type=types.Type.BOOLEAN,
            description=(
                "true if entity_keywords is non-empty, false if it is empty (the script "
                "recomputes this from entity_keywords)."
            ),
        ),
        "entity_keywords": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING),
            description=(
                "ALL proper names (person, place, event, organization, treaty, building) from "
                "query_narrow/query_medium, each as English spelling then Russian spelling. "
                "English spelling of the main name FIRST. Empty list = no proper names."
            ),
        ),
        "visual_value": types.Schema(
            type=types.Type.INTEGER,
            description=(
                "Integer 0-100: how much the segment's words gain from a picture, judged only "
                "by the segment text and neighboring sentences. 80-100 concrete visible "
                "(place/object/event/person/organization); 50-79 concrete but general; "
                "20-49 abstract, metaphor only; 0-19 greeting/link/evaluation/call/empty. "
                "Silence = 0. Use the whole range; do not give 70-90 to almost everything."
            ),
        ),
    },
    property_ordering=[
        "segment_index",
        "visual_value",
        "scene",
        "sites",
        "query_narrow",
        "query_medium",
        "query_broad",
        "type",
        "is_entity",
        "entity_keywords",
    ],
    required=[
        "segment_index",
        "scene",
        "sites",
        "query_narrow",
        "query_medium",
        "query_broad",
        "type",
        "is_entity",
        "entity_keywords",
        "visual_value",
    ],
)

RESPONSE_SCHEMA = types.Schema(type=types.Type.ARRAY, items=SEGMENT_ENTRY_SCHEMA)


def _genai_schema_to_json(schema: types.Schema) -> dict:
    """types.Schema -> обычная JSON-схема. Берутся только поля, которые задаёт RESPONSE_SCHEMA."""
    out: dict = {}
    if schema.type is not None:
        type_name = schema.type.value.lower()
        out["type"] = [type_name, "null"] if schema.nullable else type_name
    if schema.description:
        out["description"] = schema.description
    if schema.enum:
        out["enum"] = list(schema.enum)
    if schema.properties:
        out["properties"] = {k: _genai_schema_to_json(v) for k, v in schema.properties.items()}
    if schema.required:
        out["required"] = list(schema.required)
    if schema.items is not None:
        out["items"] = _genai_schema_to_json(schema.items)
    return out


# OpenRouter принимает в корне JSON-объект, поэтому тот же массив завёрнут в {"segments": [...]}.
OPENROUTER_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"segments": _genai_schema_to_json(RESPONSE_SCHEMA)},
    "required": ["segments"],
}


@dataclass
class Segment:
    index: int
    start: str
    end: str
    text: str


class DailyQuotaExceededError(RuntimeError):
    """Дневной лимит запросов (RPD) для пары (ключ, модель) исчерпан - ретраить этот же ключ
    и эту модель бессмысленно до сброса квоты. Имя ключа - только имя переменной, не значение."""

    def __init__(self, model: str, message: str, key_name: str = ""):
        super().__init__(message)
        self.model = model
        self.key_name = key_name


class AllModelsQuotaExhaustedError(RuntimeError):
    """pick_working_model: у КАЖДОЙ модели из списка подтверждена исчерпанная дневная квота."""


class ModelUnavailableError(Exception):
    """pick_working_model: рабочей модели не нашлось, но причина не (только) квота -
    5xx/таймаут/сеть после ретраев. reasons: model -> описание последней ошибки."""

    def __init__(self, reasons: dict[str, str], quota_models: list[str]):
        self.reasons = reasons
        self.quota_models = quota_models
        super().__init__(
            "Модели недоступны по временной причине: "
            + "; ".join(f"{m}: {r}" for m, r in reasons.items())
            + (f". Квота исчерпана у: {', '.join(quota_models)}" if quota_models else "")
        )


# Транзиентные сбои preflight: 5xx, таймауты, сетевые ошибки, пустой ответ.
_PREFLIGHT_TRANSIENT_ERRORS = (
    genai_errors.ServerError,
    httpx.HTTPError,  # TimeoutException, TransportError и т.п.
    TimeoutError,
    OSError,  # ConnectionError, ssl.SSLError
    ValueError,  # пустой ответ на проверочный запрос
)


