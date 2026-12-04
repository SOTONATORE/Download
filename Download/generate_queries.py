import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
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


try:
    from .gq_config import (
        _REPO_ROOT,
        _DOWNLOAD_DIR,
        DEFAULT_MODEL,
        DEFAULT_FALLBACK_MODELS,
        DEFAULT_BATCH_SIZE,
        DEFAULT_INTRO_SECONDS,
        INTRO_SECONDS_LIMIT,
        CONTEXT_WINDOW,
        CONTEXT_BEFORE_WORDS,
        CONTEXT_AFTER_WORDS,
        SHORT_SEGMENT_MAX_WORDS,
        SHORT_SEGMENT_NOTE,
        REPAIR2_CONTEXT_WINDOW,
        REPAIR_MAX_EXPAND_SEGMENTS,
        MAX_RETRIES,
        POOL_RPM_LIMIT,
        POOL_TPM_LIMIT,
        POOL_RPD_LIMIT,
        POOL_MAX_WORKERS,
        OPENROUTER_SENDS_PER_KEY_ENV,
        OPENROUTER_SENDS_PER_KEY_DEFAULT,
        POOL_TOKENS_PER_REQUEST,
        INITIAL_BACKOFF_SECONDS,
        MAX_RATE_LIMIT_SLEEP_SECONDS,
        EXHAUSTED_MODEL_TTL_HOURS,
        CHECKPOINT_SUFFIX,
        SCHEMA_VERSION,
        DEFAULT_HTTP_TIMEOUT_SECONDS,
        PREFLIGHT_MAX_ATTEMPTS,
        PREFLIGHT_BACKOFF_BASE_SECONDS,
        SITES,
        SOURCES_MIX,
        SOURCES_ARCHIVE,
        SOURCES_STOCK,
        SOURCES_MODES,
        DEFAULT_SOURCES_MODE,
        DEFAULT_STRICT,
        DEFAULT_MEDIA_MODE,
        MEDIA_MODE_FORCED_TYPE,
        MEDIA_MODE_NAMES,
        JUNK_KIND_WORDS,
        build_junk_kind_re,
        JUNK_KIND_RE,
        parse_sources_mode,
        parse_media_mode,
        parse_strict_mode,
        FORBIDDEN_QUERY_PHRASES,
        FORBIDDEN_QUERY_RE,
        EDGE_STRIP_CHARS,
        LEADING_STOP_WORDS,
        TRAILING_STOP_WORDS,
        REQUIRED_ENTRY_KEYS,
        MAX_NORMALIZE_WARNINGS,
        INTRO_SEGMENT_RULE,
        intro_seconds_from_env,
        _SRT_START_RE,
        segment_start_seconds,
        is_intro_segment,
        build_system_instruction,
        SYSTEM_INSTRUCTION,
        SEGMENT_ENTRY_SCHEMA,
        RESPONSE_SCHEMA,
        _genai_schema_to_json,
        OPENROUTER_RESPONSE_SCHEMA,
        Segment,
        DailyQuotaExceededError,
        AllModelsQuotaExhaustedError,
        ModelUnavailableError,
        _PREFLIGHT_TRANSIENT_ERRORS,
    )
    from .gq_srt import (
        SRT_BLOCK_RE,
        parse_srt,
        source_hash,
        SENTENCE_END_CHARS,
        SENTENCE_CLOSERS,
        SENTENCE_OPENERS,
        NO_BREAK_ABBREVIATIONS,
        LOWERCASE_CONTINUES_ABBREVIATIONS,
        Sentence,
        _strip_closers,
        _ends_sentence,
        merge_segments_into_sentences,
    )
    from .gq_prompt import (
        _collect_context_sentences,
        build_segment_block,
        _repair_round_rule,
        build_prompt,
    )
    from .gq_errors import (
        _STATUS_CODE_RE,
        _QUOTA_ID_RE,
        _RETRY_HOURS_RE,
        _RETRY_SECONDS_RE,
        _RETRY_DELAY_FIELD_RE,
        _extract_status_code,
        _is_daily_quota_error,
        _extract_retry_delay_seconds,
        _now_iso,
        _hours_since,
    )
    from .gq_normalize import (
        _normalize_warn_left,
        _warn_limited,
        _trim_query_edges,
        _strip_forbidden,
        _HISTORIC_RE,
        strip_historic_filler,
        _YEAR_PAT,
        _YEAR_LEAD_WORDS,
        _YEAR_RE,
        _TEXT_YEAR_RE,
        strip_unsupported_years,
        _GENERIC_CAPS_WORDS,
        _NAME_CONNECTORS,
        _ARCHIVE_SITES,
        fallback_entity_keywords,
        _clean_keywords,
        _parse_visual_value,
        _normalize_entry,
    )
    from .gq_validate import (
        FORBIDDEN_SHOT_TYPE_CODE,
        _collect_entry_issues,
        validate_entries,
        BROAD_BANNED_WORDS,
        BROAD_BANNED_RE,
        is_archive_named_entry,
        check_archive_broad_words,
        validate_with_broad_guard,
        chunk_repair_indices,
        _neighbor_window,
        format_neighbors_context,
    )
    from .gq_llm import (
        _segments_from_items,
        call_gemini_batch,
        OPENROUTER_JSON_NOTE,
        call_openrouter_batch,
        _resolve_text_family,
        _make_openrouter_clients,
        _close_transports,
        pick_working_model,
        schema_preflight_check,
    )
    from .gq_checkpoint import (
        checkpoint_path_for,
        load_checkpoint,
        save_checkpoint,
    )
    from .gq_pool import (
        _make_client_cache,
        openrouter_sends_per_key,
        openrouter_thread_count,
        OpenRouterLeasePool,
        _run_pool_tasks,
        _run_repair_round,
        summarize_visual_values,
        run_repair_cycle,
        make_batches,
    )
    from .gq_self_test import (
        run_self_tests,
    )
except ImportError:
    from gq_config import (
        _REPO_ROOT,
        _DOWNLOAD_DIR,
        DEFAULT_MODEL,
        DEFAULT_FALLBACK_MODELS,
        DEFAULT_BATCH_SIZE,
        DEFAULT_INTRO_SECONDS,
        INTRO_SECONDS_LIMIT,
        CONTEXT_WINDOW,
        CONTEXT_BEFORE_WORDS,
        CONTEXT_AFTER_WORDS,
        SHORT_SEGMENT_MAX_WORDS,
        SHORT_SEGMENT_NOTE,
        REPAIR2_CONTEXT_WINDOW,
        REPAIR_MAX_EXPAND_SEGMENTS,
        MAX_RETRIES,
        POOL_RPM_LIMIT,
        POOL_TPM_LIMIT,
        POOL_RPD_LIMIT,
        POOL_MAX_WORKERS,
        OPENROUTER_SENDS_PER_KEY_ENV,
        OPENROUTER_SENDS_PER_KEY_DEFAULT,
        POOL_TOKENS_PER_REQUEST,
        INITIAL_BACKOFF_SECONDS,
        MAX_RATE_LIMIT_SLEEP_SECONDS,
        EXHAUSTED_MODEL_TTL_HOURS,
        CHECKPOINT_SUFFIX,
        SCHEMA_VERSION,
        DEFAULT_HTTP_TIMEOUT_SECONDS,
        PREFLIGHT_MAX_ATTEMPTS,
        PREFLIGHT_BACKOFF_BASE_SECONDS,
        SITES,
        SOURCES_MIX,
        SOURCES_ARCHIVE,
        SOURCES_STOCK,
        SOURCES_MODES,
        DEFAULT_SOURCES_MODE,
        DEFAULT_STRICT,
        DEFAULT_MEDIA_MODE,
        MEDIA_MODE_FORCED_TYPE,
        MEDIA_MODE_NAMES,
        JUNK_KIND_WORDS,
        build_junk_kind_re,
        JUNK_KIND_RE,
        parse_sources_mode,
        parse_media_mode,
        parse_strict_mode,
        FORBIDDEN_QUERY_PHRASES,
        FORBIDDEN_QUERY_RE,
        EDGE_STRIP_CHARS,
        LEADING_STOP_WORDS,
        TRAILING_STOP_WORDS,
        REQUIRED_ENTRY_KEYS,
        MAX_NORMALIZE_WARNINGS,
        INTRO_SEGMENT_RULE,
        intro_seconds_from_env,
        _SRT_START_RE,
        segment_start_seconds,
        is_intro_segment,
        build_system_instruction,
        SYSTEM_INSTRUCTION,
        SEGMENT_ENTRY_SCHEMA,
        RESPONSE_SCHEMA,
        _genai_schema_to_json,
        OPENROUTER_RESPONSE_SCHEMA,
        Segment,
        DailyQuotaExceededError,
        AllModelsQuotaExhaustedError,
        ModelUnavailableError,
        _PREFLIGHT_TRANSIENT_ERRORS,
    )
    from gq_srt import (
        SRT_BLOCK_RE,
        parse_srt,
        source_hash,
        SENTENCE_END_CHARS,
        SENTENCE_CLOSERS,
        SENTENCE_OPENERS,
        NO_BREAK_ABBREVIATIONS,
        LOWERCASE_CONTINUES_ABBREVIATIONS,
        Sentence,
        _strip_closers,
        _ends_sentence,
        merge_segments_into_sentences,
    )
    from gq_prompt import (
        _collect_context_sentences,
        build_segment_block,
        _repair_round_rule,
        build_prompt,
    )
    from gq_errors import (
        _STATUS_CODE_RE,
        _QUOTA_ID_RE,
        _RETRY_HOURS_RE,
        _RETRY_SECONDS_RE,
        _RETRY_DELAY_FIELD_RE,
        _extract_status_code,
        _is_daily_quota_error,
        _extract_retry_delay_seconds,
        _now_iso,
        _hours_since,
    )
    from gq_normalize import (
        _normalize_warn_left,
        _warn_limited,
        _trim_query_edges,
        _strip_forbidden,
        _HISTORIC_RE,
        strip_historic_filler,
        _YEAR_PAT,
        _YEAR_LEAD_WORDS,
        _YEAR_RE,
        _TEXT_YEAR_RE,
        strip_unsupported_years,
        _GENERIC_CAPS_WORDS,
        _NAME_CONNECTORS,
        _ARCHIVE_SITES,
        fallback_entity_keywords,
        _clean_keywords,
        _parse_visual_value,
        _normalize_entry,
    )
    from gq_validate import (
        FORBIDDEN_SHOT_TYPE_CODE,
        _collect_entry_issues,
        validate_entries,
        BROAD_BANNED_WORDS,
        BROAD_BANNED_RE,
        is_archive_named_entry,
        check_archive_broad_words,
        validate_with_broad_guard,
        chunk_repair_indices,
        _neighbor_window,
        format_neighbors_context,
    )
    from gq_llm import (
        _segments_from_items,
        call_gemini_batch,
        OPENROUTER_JSON_NOTE,
        call_openrouter_batch,
        _resolve_text_family,
        _make_openrouter_clients,
        _close_transports,
        pick_working_model,
        schema_preflight_check,
    )
    from gq_checkpoint import (
        checkpoint_path_for,
        load_checkpoint,
        save_checkpoint,
    )
    from gq_pool import (
        _make_client_cache,
        openrouter_sends_per_key,
        openrouter_thread_count,
        OpenRouterLeasePool,
        _run_pool_tasks,
        _run_repair_round,
        summarize_visual_values,
        run_repair_cycle,
        make_batches,
    )
    from gq_self_test import (
        run_self_tests,
    )

def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if "--self-test" in sys.argv[1:]:
        return run_self_tests()

    parser = argparse.ArgumentParser(description="Генерация поисковых запросов из SRT через Gemini")
    parser.add_argument("--input", default=os.environ.get("GENQ_INPUT", "input.srt"))
    parser.add_argument("--output", default=os.environ.get("GENQ_OUTPUT", "requests.json"))
    parser.add_argument(
        "--batch-size", type=int, default=int(os.environ.get("GENQ_BATCH_SIZE", DEFAULT_BATCH_SIZE))
    )
    parser.add_argument("--model", default=os.environ.get("GENQ_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--fallback-models",
        default=os.environ.get("GENQ_FALLBACK_MODELS", ",".join(DEFAULT_FALLBACK_MODELS)),
        help="Через запятую - модели для переключения при исчерпании дневного лимита основной.",
    )
    parser.add_argument(
        "--sources-mode", default=None,
        help="Режим источников: 1 (микс, по умолчанию), 2 (только архив), 3 (только сток).",
    )
    parser.add_argument(
        "--strict", default=None,
        help="Строгость проверки запросов: 1 (калибровка/код 1 при ошибках), 2 (мягко/warning, код 0; по умолчанию).",
    )
    parser.add_argument(
        "--skip-schema-preflight", action="store_true",
        help="Пропустить проверку response_schema на 2 синтетических сегментах (не рекомендуется).",
    )
    parser.add_argument(
        "--text-model", default=None,
        help="семейство текстовой модели: gemini, gemma, nemotron, nemotron-super-vl (по умолчанию из конфига)",
    )
    args = parser.parse_args()
    # Порог вступления для флага is_intro (env INTRO_SECONDS, по умолчанию 1200).
    global INTRO_SECONDS_LIMIT
    INTRO_SECONDS_LIMIT = intro_seconds_from_env(os.environ.get("INTRO_SECONDS"))
    logging.info("Вступление: сегменты с началом раньше %s с получают is_intro: true.", INTRO_SECONDS_LIMIT)

    # Семейство текстовой модели: --text-model или default_text_model из конфига (как в cli).
    try:
        cfg = load_config()
        text_family, text_provider, text_models = _resolve_text_family(cfg, args.text_model)
    except GeminiInputError as e:
        logging.error("%s", e)
        return 2
    logging.info("Текстовая модель: семейство %s, провайдер %s", text_family, text_provider)

    if text_provider == "openrouter":
        # Ключи OPENROUTER1..OPENROUTER10: та же проверка и то же сообщение, что у cli (до ключей Gemini).
        try:
            key_pairs = load_openrouter_keys(os.environ)
        except GeminiInputError as e:
            logging.error("%s", e)
            return 2
    else:
        # Пул ключей GEMINI1..GEMINI10. Значения ключей в лог не выводятся.
        try:
            key_pairs = load_gemini_keys(os.environ)
        except Exception:
            logging.error(
                "Не задан ни один ключ Gemini: задайте хотя бы одну переменную GEMINI1..GEMINI10."
            )
            return 1

    if not os.path.isfile(args.input):
        logging.error("Входной файл не найден: %s", args.input)
        return 1

    sources_mode = parse_sources_mode(args.sources_mode, os.environ.get("GENQ_SOURCES_MODE"))
    strict_mode = parse_strict_mode(args.strict, os.environ.get("GENQ_STRICT"))

    try:
        media_mode = parse_media_mode(os.environ.get("MEDIA_MODE"))
    except ValueError as e:
        logging.error("%s", e)
        return 1
    # Режим типа медиа доходит до call_gemini_batch через partial (и в основном цикле, и в REPAIR)
    call_fn = call_openrouter_batch if text_provider == "openrouter" else call_gemini_batch
    call_batch = partial(call_fn, media_mode=media_mode)
    logging.info("Режим типа медиа: %s (%s)", media_mode, MEDIA_MODE_NAMES[media_mode])

    mode_names = {SOURCES_MIX: "микс", SOURCES_ARCHIVE: "только архив", SOURCES_STOCK: "только сток"}
    logging.info(
        "Режим источников: %s (%s), строгость проверки: %s (%s)",
        sources_mode, mode_names[sources_mode], strict_mode,
        "калибровка / код 1" if strict_mode == 1 else "мягко / код 0",
    )

    try:
        segments = parse_srt(args.input)
    except ValueError as e:
        logging.error("Ошибка парсинга SRT: %s", e)
        return 1
    logging.info("Распарсено сегментов: %s", len(segments))

    src_hash = source_hash(segments)
    checkpoint_path = checkpoint_path_for(args.output)
    try:
        results, exhausted_models = load_checkpoint(checkpoint_path, src_hash)
    except ValueError as e:
        logging.error("%s", e)
        return 1

    try:
        http_timeout_s = float(
            os.environ.get("GENQ_HTTP_TIMEOUT_SECONDS", DEFAULT_HTTP_TIMEOUT_SECONDS)
        )
        if http_timeout_s <= 0:
            raise ValueError("должен быть > 0")
    except ValueError as e:
        logging.error("Некорректный GENQ_HTTP_TIMEOUT_SECONDS: %s", e)
        return 1
    # HttpOptions.timeout в google-genai - миллисекунды. Действует на все вызовы клиента,
    # включая call_gemini_batch.
    # Один genai.Client на каждый ключ пула, кэш по имени переменной (не по значению).
    if text_provider == "openrouter":
        or_sends = openrouter_sends_per_key()
        or_threads = openrouter_thread_count(len(key_pairs), or_sends)
        clients = _make_openrouter_clients(cfg, text_models or [], key_pairs, sends_per_key=or_sends)
        atexit.register(_close_transports, clients)
        logging.info("Ключей в пуле OpenRouter: %d", len(key_pairs))
        logging.info("OpenRouter: ключей %d, потоков %d, отправок на ключ %d в окне",
                     len(key_pairs), or_threads, or_sends)
    else:
        clients = _make_client_cache(key_pairs, int(http_timeout_s * 1000))
        logging.info("HTTP-таймаут запроса к Gemini: %.1fs; ключей в пуле: %d", http_timeout_s, len(key_pairs))

    pool = KeyPool(
        key_pairs,
        rpm_limit=POOL_RPM_LIMIT,
        tpm_limit=POOL_TPM_LIMIT,
        rpd_limit=POOL_RPD_LIMIT,
    )

    if text_provider == "openrouter":
        # Для OpenRouter цепочка моделей берётся из семейства; --model и --fallback-models не используются.
        candidates = list(text_models or [])
        if not candidates:
            logging.error("В семействе %s не задано ни одной модели.", text_family)
            return 2
    else:
        fallback_models = [m.strip() for m in args.fallback_models.split(",") if m.strip()]
        candidates = [args.model] + [m for m in fallback_models if m != args.model]

    # pick_working_model сохраняет прежний контракт (модель, остаток очереди). Проверку модели
    # выполняет первый ключ пула; квота дальше ведётся по каждому ключу в пуле.
    if text_provider == "openrouter":
        # Проверку доступности модели у OpenRouter не делаем: ошибки видны в батчах и повторяются там.
        current_model = candidates[0]
        fallback_queue = candidates[1:]
        logging.info("Текстовая модель OpenRouter: %s (проверка доступности пропущена)", current_model)
    else:
        try:
            current_model, fallback_queue = pick_working_model(clients[key_pairs[0][0]], candidates, exhausted_models)
        except AllModelsQuotaExhaustedError as e:
            save_checkpoint(checkpoint_path, src_hash, results, exhausted_models)
            logging.error(
                "Не удалось найти рабочую модель среди %s - дневной лимит исчерпан у всех (%s). "
                "Прогресс (%s из %s сегментов) сохранён в чекпоинте %s. Запустите скрипт "
                "повторно позже (лимит сбрасывается в полночь по тихоокеанскому времени) или "
                "добавьте больше моделей в --fallback-models / GENQ_FALLBACK_MODELS.",
                candidates, e, len(results), len(segments), checkpoint_path,
            )
            return 3
        except ModelUnavailableError as e:
            save_checkpoint(checkpoint_path, src_hash, results, exhausted_models)
            logging.error(
                "Не удалось найти рабочую модель среди %s - это НЕ подтверждённая дневная квота, "
                "а временная недоступность: %s. Прогресс (%s из %s сегментов) сохранён в "
                "чекпоинте %s. Повторите запуск позже.",
                candidates, e, len(results), len(segments), checkpoint_path,
            )
            return 4
        except Exception:
            save_checkpoint(checkpoint_path, src_hash, results, exhausted_models)
            logging.exception(
                "Preflight модели завершился неожиданной ошибкой (не квота). Чекпоинт сохранён в %s.",
                checkpoint_path,
            )
            return 1

    if text_provider != "gemini":
        logging.info("Preflight по response_schema пропущен: провайдер %s без response_schema.", text_provider)
    elif not args.skip_schema_preflight:
        # Явный тайминг preflight-звонка (логику намеренно не трогаем - см. обсуждение):
        # пока не ясно, разовая ли это задержка Gemini или повторяющаяся аномалия, поэтому
        # просто фиксируем цифру на каждом прогоне и смотрим, повторяется ли она дальше.
        preflight_start = time.monotonic()
        try:
            schema_preflight_check(clients[key_pairs[0][0]], current_model)
        except Exception as e:
            logging.error(
                "Preflight по response_schema не пройден за %.2fs: %s. Основной цикл не запускается.",
                time.monotonic() - preflight_start, e,
            )
            return 1
        logging.info("Preflight по response_schema занял %.2fs.", time.monotonic() - preflight_start)

    # Склейка в предложения - один раз по всему списку, до разбиения на батчи
    sentence_index = merge_segments_into_sentences(segments)
    batches = make_batches(segments, args.batch_size, CONTEXT_WINDOW)

    # Батчи, ещё не попавшие в чекпоинт. Выполняются параллельно через пул ключей.
    todo = []
    for batch_num, (batch, context_before, context_after) in enumerate(batches, start=1):
        if all(str(s.index) in results for s in batch):
            logging.info(
                "Батч %s/%s (сегменты %s..%s) уже есть в чекпоинте, пропускаю.",
                batch_num, len(batches), batch[0].index, batch[-1].index,
            )
            continue
        todo.append((batch_num, batch, context_before, context_after))

    lock = threading.Lock()

    def run_batch(client, model, task):
        batch_num, batch, context_before, context_after = task
        logging.info(
            "Батч %s/%s: сегменты %s..%s (модель: %s)",
            batch_num, len(batches), batch[0].index, batch[-1].index, model,
        )
        return call_batch(
            client, model, batch, context_before, context_after,
            mode=sources_mode, sentence_index=sentence_index,
        )

    def on_batch_done(task, batch_result):
        batch_num = task[0]
        results.update(batch_result)
        save_checkpoint(checkpoint_path, src_hash, results, exhausted_models)
        progress_pct = len(results) / len(segments) * 100
        logging.info(
            "Батч %s/%s готов (%.0f%% сегментов): %s из %s",
            batch_num, len(batches), progress_pct, len(results), len(segments),
        )

    if text_provider == "openrouter":
        # OpenRouter: без эксклюзивного замка ключа на время запроса; разрешение на отправку даёт транспорт
        first_pool = OpenRouterLeasePool(list(clients), exhausted_models)
        first_workers, first_per_key = or_threads, or_sends
    else:
        first_pool, first_workers, first_per_key = pool, POOL_MAX_WORKERS, 1
    code, current_model = _run_pool_tasks(
        first_pool, clients, todo, run_batch, lock, on_batch_done, current_model, first_workers,
        exhausted_pairs=exhausted_models,
        on_quota=lambda: save_checkpoint(checkpoint_path, src_hash, results, exhausted_models),
        per_key_threads=first_per_key,
    )
    if code is not None:
        save_checkpoint(checkpoint_path, src_hash, results, exhausted_models)
        if code == 3:
            logging.error(
                "Дневной лимит исчерпан у всех ключей пула. Прогресс (%s из %s сегментов) сохранён в "
                "чекпоинте %s. Запустите скрипт повторно позже (лимит сбрасывается в полночь по "
                "тихоокеанскому времени) или добавьте ключи/модели.",
                len(results), len(segments), checkpoint_path,
            )
        else:
            logging.error(
                "Батч не обработан после %s попыток. Прерываю выполнение, requests.json НЕ будет "
                "записан (чекпоинт с %s готовыми сегментами сохранён в %s).",
                MAX_RETRIES, len(results), checkpoint_path,
            )
        return code

    # Пост-проверка, исправление REPAIR, статистика и завершение
    return run_repair_cycle(
        pool=pool,
        clients=clients,
        current_model=current_model,
        segments=segments,
        results=results,
        exhausted_models=exhausted_models,
        checkpoint_path=checkpoint_path,
        src_hash=src_hash,
        sources_mode=sources_mode,
        strict_mode=strict_mode,
        output_path=args.output,
        call_batch_fn=call_batch,
        sentence_index=sentence_index,
    )


if __name__ == "__main__":
    sys.exit(main())
