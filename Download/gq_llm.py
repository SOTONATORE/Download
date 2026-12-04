from __future__ import annotations

try:
    from .gq_config import *  # noqa: F401,F403
except ImportError:
    from gq_config import *  # noqa: F401,F403

import json
import logging
import os
import random
import time
from typing import Optional

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

try:
    from .gq_config import (
        _PREFLIGHT_TRANSIENT_ERRORS,
        AllModelsQuotaExhaustedError,
        DEFAULT_HTTP_TIMEOUT_SECONDS,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        DailyQuotaExceededError,
        EXHAUSTED_MODEL_TTL_HOURS,
        INITIAL_BACKOFF_SECONDS,
        MAX_RATE_LIMIT_SLEEP_SECONDS,
        MAX_RETRIES,
        ModelUnavailableError,
        OPENROUTER_RESPONSE_SCHEMA,
        PREFLIGHT_BACKOFF_BASE_SECONDS,
        PREFLIGHT_MAX_ATTEMPTS,
        RESPONSE_SCHEMA,
        SYSTEM_INSTRUCTION,
        Segment,
        build_system_instruction,
    )
    from .gq_errors import (
        _extract_retry_delay_seconds,
        _extract_status_code,
        _hours_since,
        _is_daily_quota_error,
        _now_iso,
    )
    from .gq_normalize import _normalize_entry
    from .gq_prompt import build_prompt
    from .gq_srt import Sentence
except ImportError:
    from gq_config import (
        _PREFLIGHT_TRANSIENT_ERRORS,
        AllModelsQuotaExhaustedError,
        DEFAULT_HTTP_TIMEOUT_SECONDS,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        DailyQuotaExceededError,
        EXHAUSTED_MODEL_TTL_HOURS,
        INITIAL_BACKOFF_SECONDS,
        MAX_RATE_LIMIT_SLEEP_SECONDS,
        MAX_RETRIES,
        ModelUnavailableError,
        OPENROUTER_RESPONSE_SCHEMA,
        PREFLIGHT_BACKOFF_BASE_SECONDS,
        PREFLIGHT_MAX_ATTEMPTS,
        RESPONSE_SCHEMA,
        SYSTEM_INSTRUCTION,
        Segment,
        build_system_instruction,
    )
    from gq_errors import (
        _extract_retry_delay_seconds,
        _extract_status_code,
        _hours_since,
        _is_daily_quota_error,
        _now_iso,
    )
    from gq_normalize import _normalize_entry
    from gq_prompt import build_prompt
    from gq_srt import Sentence

# ---------------------------------------------------------------------------
# Вызов Gemini с ретраями
# ---------------------------------------------------------------------------

def _segments_from_items(items: list, batch: list[Segment], media_mode: int) -> dict[str, dict]:
    """Разбор списка сегментов ответа: нормализация записей и проверка номеров.

    Общая часть для Gemini и OpenRouter: одни и те же правила проверки после разбора JSON.
    """
    expected_indices = {s.index for s in batch}
    result: dict[str, dict] = {}
    fix_stats: Counter = Counter()
    seg_texts = {s.index: s.text for s in batch}
    for item in items:
        if not isinstance(item, dict) or "segment_index" not in item:
            raise ValueError(f"В элементе ответа нет segment_index: {item}")
        idx = item.pop("segment_index")
        result[str(idx)] = _normalize_entry(item, idx, fix_stats, seg_texts.get(idx), media_mode=media_mode)

    got_indices = {int(k) for k in result.keys()}
    missing = expected_indices - got_indices
    extra = got_indices - expected_indices
    if missing or extra:
        raise ValueError(
            f"Несовпадение номеров сегментов в ответе батча [{batch[0].index}.."
            f"{batch[-1].index}]: не хватает {sorted(missing)}, лишние {sorted(extra)}"
        )

    fixed_entries = fix_stats.pop("_entries", 0)
    years_cut_total = fix_stats.pop("_years_cut", 0)
    entity_derived_total = fix_stats.pop("_entity_derived", 0)
    logging.info(
        "Нормализация батча [%s..%s]: исправлено записей %s из %s, вырезано годов: %s, "
        "is_entity выведен из ключевых слов: %s%s",
        batch[0].index, batch[-1].index, fixed_entries, len(result), years_cut_total,
        entity_derived_total,
        ("; причины: " + ", ".join(f"{k}={v}" for k, v in sorted(fix_stats.items())))
        if fix_stats else "",
    )
    return result


def call_gemini_batch(
    client: "genai.Client",
    model: str,
    batch: list[Segment],
    context_before: list[Segment] | None = None,
    context_after: list[Segment] | None = None,
    mode: int = DEFAULT_SOURCES_MODE,
    repair_info: dict[int, dict] | None = None,
    sentence_index: tuple[list[Sentence], dict[int, Sentence]] | None = None,
    media_mode: int = DEFAULT_MEDIA_MODE,
) -> dict:
    prompt = build_prompt(
        batch, context_before, context_after, repair_info=repair_info, sentence_index=sentence_index
    )

    config = types.GenerateContentConfig(
        system_instruction=build_system_instruction(mode, media_mode=media_mode),
        response_mime_type="application/json",
        response_schema=RESPONSE_SCHEMA,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            if not response.text:
                raise ValueError("Пустой ответ от Gemini API")

            parsed = json.loads(response.text)
            if not isinstance(parsed, list):
                raise ValueError(
                    f"Ожидался JSON-массив, получен {type(parsed).__name__}: {str(parsed)[:300]}"
                )

            return _segments_from_items(parsed, batch, media_mode)

        except genai_errors.ClientError as e:
            code = _extract_status_code(e)

            if code == 429 and _is_daily_quota_error(e):
                # Дневная квота - ретраить эту модель бессмысленно в принципе.
                raise DailyQuotaExceededError(model, str(e)) from e

            if code == 429:
                # RPM/TPM - временное ограничение, ждём подсказанное API время (с потолком).
                delay = _extract_retry_delay_seconds(e)
                if delay is None:
                    delay = INITIAL_BACKOFF_SECONDS * (2 ** (attempt - 1))
                capped_delay = min(delay, MAX_RATE_LIMIT_SLEEP_SECONDS)
                logging.warning(
                    "Батч [%s..%s]: 429 (не дневная квота) на модели %s, попытка %s/%s. "
                    "API просит подождать %.1fs (жду %.1fs). %s",
                    batch[0].index, batch[-1].index, model, attempt, MAX_RETRIES,
                    delay, capped_delay, e,
                )
                if attempt < MAX_RETRIES:
                    time.sleep(capped_delay)
                last_error = e
                continue

            # Любой другой 4xx (400/401/403/404/...) - структурная ошибка запроса или
            # ключа, ретраить бессмысленно. Печатаем полное тело ответа API.
            logging.error(
                "Клиентская ошибка Gemini API (код %s), запрос некорректен либо ключ "
                "невалиден - НЕ ретраю. Полный ответ API: %s",
                code, e,
            )
            raise

        except genai_errors.ServerError as e:
            last_error = e  # 5xx - транзиентная ошибка сервера, есть смысл повторить
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            last_error = e
        except Exception as e:  # сетевые сбои и т.п.
            last_error = e

        if attempt < MAX_RETRIES:
            wait = INITIAL_BACKOFF_SECONDS * (2 ** (attempt - 1))
            logging.warning(
                "Батч [%s..%s]: попытка %s/%s не удалась (%s). Повтор через %ss.",
                batch[0].index, batch[-1].index, attempt, MAX_RETRIES, last_error, wait,
            )
            time.sleep(wait)

    raise RuntimeError(
        f"Не удалось получить ответ для батча [{batch[0].index}..{batch[-1].index}] "
        f"после {MAX_RETRIES} попыток: {last_error}"
    )


# Добавка к промпту для OpenRouter: формат ответа (схему передаёт транспорт в json_schema).
OPENROUTER_JSON_NOTE = (
    "\n\nRespond with ONLY one JSON object of the form {\"segments\": [...]}. The array must contain "
    "exactly one object per segment of this batch, following the JSON schema of this request. "
    "No prose, no markdown."
)


def call_openrouter_batch(
    transport: "OpenRouterTransport",
    model: str,
    batch: list[Segment],
    context_before: list[Segment] | None = None,
    context_after: list[Segment] | None = None,
    mode: int = DEFAULT_SOURCES_MODE,
    repair_info: dict[int, dict] | None = None,
    sentence_index: tuple[list[Sentence], dict[int, Sentence]] | None = None,
    media_mode: int = DEFAULT_MEDIA_MODE,
) -> dict:
    """То же, что call_gemini_batch, но через OpenRouter: ответ - JSON-объект {"segments": [...]}.

    Разбор и проверка номеров - общие с Gemini (_segments_from_items). Повторы и паузы - как у Gemini.
    """
    prompt = build_prompt(
        batch, context_before, context_after, repair_info=repair_info, sentence_index=sentence_index
    ) + OPENROUTER_JSON_NOTE
    system = build_system_instruction(mode, media_mode=media_mode)
    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            text = transport.generate_json(model, system, prompt, OPENROUTER_RESPONSE_SCHEMA)
            if not text:
                raise ValueError("Пустой ответ от OpenRouter")

            parsed = json.loads(text)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("segments"), list):
                raise ValueError(
                    f"Ожидался JSON-объект с массивом segments: {str(parsed)[:300]}"
                )
            return _segments_from_items(parsed["segments"], batch, media_mode)

        except GeminiRuntimeError as e:
            if e.daily_quota:
                # дневная квота у OpenRouter: тот же сигнал смены ключа, что и у Gemini
                raise DailyQuotaExceededError(model, str(e)) from e
            if e.status is not None and 400 <= e.status < 500 and e.status != 429:
                # структурная ошибка запроса или ключа - ретраить бессмысленно (тело ответа не выводим)
                logging.error(
                    "Клиентская ошибка OpenRouter (код %s), запрос некорректен либо ключ невалиден - НЕ ретраю.",
                    e.status,
                )
                raise
            last_error = e  # 429 (не дневная квота) и 5xx - временные, повторяем
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            last_error = e
        except Exception as e:  # сетевые сбои и т.п.
            last_error = e

        if attempt < MAX_RETRIES:
            wait = INITIAL_BACKOFF_SECONDS * (2 ** (attempt - 1))
            logging.warning(
                "Батч [%s..%s]: попытка %s/%s не удалась (%s). Повтор через %ss.",
                batch[0].index, batch[-1].index, attempt, MAX_RETRIES, last_error, wait,
            )
            time.sleep(wait)

    raise RuntimeError(
        f"Не удалось получить ответ для батча [{batch[0].index}..{batch[-1].index}] "
        f"после {MAX_RETRIES} попыток: {last_error}"
    )


def _resolve_text_family(cfg, requested: Optional[str]) -> tuple[str, str, Optional[list[str]]]:
    """Семейство текстовой модели, как cli.resolve_text_family: --text-model или default_text_model.

    Продублировано здесь, чтобы не импортировать cli (тяжёлый импорт всего конвейера).
    Возвращает (имя, провайдер, модели); у gemini модели None - берутся из gemini_models.
    """
    name = requested or cfg.default_text_model
    if name not in cfg.text_model_families:
        raise GeminiInputError(
            f"Ошибка входных данных: неизвестное семейство текстовой модели «{name}». "
            f"Доступны: {', '.join(sorted(cfg.text_model_families))}.")
    spec = cfg.text_model_families[name]
    return name, spec["provider"], spec["models"]


def _make_openrouter_clients(cfg, models: list[str], key_pairs,
                             sends_per_key: Optional[int] = None) -> dict[str, "OpenRouterTransport"]:
    """Один OpenRouterTransport на каждый ключ пула (кэш по имени переменной, как у genai.Client).

    Каждый транспорт видит только свой ключ: выбор ключа делает внешний KeyPool. Лимиты - как в
    cli._make_transport (openrouter_limits на каждую модель семейства).
    """
    limits = (cfg.openrouter_limits["rpm"], cfg.openrouter_limits["tpm"], cfg.openrouter_limits["rpd"])
    model_limits = {m: limits for m in models}
    return {
        name: OpenRouterTransport(
            keys=[(name, value)],
            model_limits=model_limits,
            base_url=cfg.openrouter_base_url,
            max_output_tokens=cfg.openrouter_max_output_tokens,
            sends_per_window=openrouter_sends_per_key() if sends_per_key is None else sends_per_key,
        )
        for name, value in key_pairs
    }


def _close_transports(transports: dict) -> None:
    """Закрывает httpx-клиенты транспортов при выходе из процесса."""
    for transport in transports.values():
        transport.close()


def pick_working_model(
    client: "genai.Client", candidates: list[str], exhausted_models: dict[str, str]
) -> tuple[str, list[str]]:
    """Пробует модели по очереди (основная + fallback), пропуская без лишнего запроса
    те, что уже отмечены исчерпанными сегодня. Возвращает (рабочая_модель, остаток_очереди).
    Мутирует exhausted_models при обнаружении новой исчерпанной модели.

    Транзиентные сбои (5xx/таймаут/сеть) ретраятся PREFLIGHT_MAX_ATTEMPTS раз с
    экспоненциальным бэкоффом и джиттером; если не помогло - модель считается временно
    недоступной и берётся следующая. ClientError с дневной 429 - без ретраев.

    Исключения:
      AllModelsQuotaExhaustedError - у ВСЕХ моделей подтверждена дневная квота (код 3);
      ModelUnavailableError - рабочей модели нет, и не только из-за квоты (код 4);
      genai_errors.ClientError (не дневная 429) - ключ/имя модели/доступ, пробрасывается (код 1).
    """
    remaining = list(candidates)
    quota_models: list[str] = []
    unavailable: dict[str, str] = {}
    while remaining:
        model = remaining[0]
        known_exhausted_at = exhausted_models.get(model)
        if known_exhausted_at and _hours_since(known_exhausted_at) < EXHAUSTED_MODEL_TTL_HOURS:
            logging.info(
                "Модель %s уже отмечена исчерпанной %.1fч назад - пропускаю без запроса.",
                model, _hours_since(known_exhausted_at),
            )
            quota_models.append(model)
            remaining.pop(0)
            continue

        logging.info("Preflight: проверяю модель %s (без response_schema)...", model)
        quota_hit = False
        last_error: Optional[BaseException] = None
        for attempt in range(1, PREFLIGHT_MAX_ATTEMPTS + 1):
            attempt_start = time.monotonic()
            try:
                response = client.models.generate_content(
                    model=model,
                    contents="Ответь одним словом: OK",
                    config=types.GenerateContentConfig(
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    ),
                )
                if not response.text:
                    raise ValueError("Пустой ответ на проверочный запрос без schema")
                logging.info(
                    "Модель %s доступна (preflight-вызов %.2fs, попытка %s/%s). Ответ: %r",
                    model, time.monotonic() - attempt_start, attempt, PREFLIGHT_MAX_ATTEMPTS,
                    response.text.strip()[:50],
                )
                return model, remaining[1:]
            except genai_errors.ClientError as e:
                elapsed = time.monotonic() - attempt_start
                if _extract_status_code(e) == 429 and _is_daily_quota_error(e):
                    logging.warning(
                        "У модели %s уже исчерпан дневной лимит (preflight-вызов %.2fs): %s",
                        model, elapsed, e,
                    )
                    exhausted_models[model] = _now_iso()
                    quota_hit = True
                    break
                logging.error(
                    "Preflight не пройден для модели %s (код %s, НЕ дневная квота, %.2fs) - "
                    "похоже проблема в ключе/имени модели/доступе, а не в лимитах. "
                    "Полный ответ: %s",
                    model, _extract_status_code(e), elapsed, e,
                )
                raise
            except _PREFLIGHT_TRANSIENT_ERRORS as e:
                last_error = e
                logging.warning(
                    "Preflight модели %s: попытка %s/%s не удалась за %.2fs (%s: %s).",
                    model, attempt, PREFLIGHT_MAX_ATTEMPTS, time.monotonic() - attempt_start,
                    type(e).__name__, e,
                )
                if attempt < PREFLIGHT_MAX_ATTEMPTS:
                    base = PREFLIGHT_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                    time.sleep(base * random.uniform(0.5, 1.5))  # джиттер +-50%

        remaining.pop(0)
        if quota_hit:
            quota_models.append(model)
            continue
        unavailable[model] = f"{type(last_error).__name__}: {last_error}"
        logging.error(
            "Модель %s временно недоступна после %s попыток (%s) - пробую следующую, если есть.",
            model, PREFLIGHT_MAX_ATTEMPTS, unavailable[model],
        )

    if unavailable:
        raise ModelUnavailableError(unavailable, quota_models)
    raise AllModelsQuotaExhaustedError(
        f"У всех моделей из списка ({', '.join(candidates)}) на сегодня исчерпан дневной лимит."
    )


def schema_preflight_check(client: "genai.Client", model: str) -> None:
    """Проверка response_schema на 2 синтетических сегментах - изолирует проблемы в
    самой схеме/конфиге от проблем с ключом/моделью (которые уже проверил pick_working_model)."""
    logging.info("Preflight: проверяю response_schema на 2 синтетических сегментах...")
    tiny_batch = [
        Segment(index=999901, start="00:00:00,000", end="00:00:01,000", text="A man walks through a forest."),
        Segment(index=999902, start="00:00:01,000", end="00:00:02,000", text=""),
    ]
    call_gemini_batch(client, model, tiny_batch)
    logging.info("Preflight по response_schema пройден.")


