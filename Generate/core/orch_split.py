from __future__ import annotations

import errno
import hashlib
import inspect
import json
import logging
import math
import os
import queue
import re
import secrets
import shutil
import tempfile
import threading
import time
import zipfile
from collections import deque
from datetime import datetime, timezone
from types import MappingProxyType
from dataclasses import InitVar, asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import httpx

try:
    from . import gemini_orchestrator as go
    from . import gemini_prompts as gp
    from . import weights_log as wl
    from .budget import BudgetError, BudgetTracker
    from .log_setup import (_MASK, CONSOLE_SKIP_EXTRA, INTERNAL_PORTS, KEY_EVENT_EXTRA, mask_external,
                            mask_fetched_text, mask_remote_text, secret_mask_values, set_known_secrets)
    from .log_setup import WORKER_LOG_EXTRA, print_worker_group
    from .missing import parse_missing
    from .segment_split import all_photo, select_video_segments, to_segments
    from .prompt_pipeline import (  # noqa: F401
        PHOTO_NUM_FRAMES, _prompt_ready, _video_prompt_ready, build_i2v_prompts, build_prompts,
    )
    from .video_value import SCORE_BATCH_SIZE, score_segments, write_distribution
    from .config_loader import (
        DEFAULT_MODEL_PROFILE, load_profile_requires_input_image, load_profile_seed_mode, profile_refs_enabled,
    )
    from .naming import clip_filename
    from . import previews
    from .card_roles import plan_card_roles
    from . import ssh_probe
    from .release_adapter import (  # noqa: F401
        CARD_DIAGNOSTIC_FILES, LINKS_FILENAME, PROMPTS_FILENAME, ReleaseInfo, ReleaseStore, ReleaseUploader,
    )
    from .vast_client import (  # noqa: F401
        WORKER_HTTP_PORT, GpuOffer, InstanceInfo, OfferFilter, VastClient, VastDestroyError,
        VastError, VastInstanceNotFound, VastRuntimeError, remove_instance_fields,
    )
except ImportError:  # pragma: no cover
    import gemini_orchestrator as go  # type: ignore
    import gemini_prompts as gp  # type: ignore
    import weights_log as wl  # type: ignore
    from card_roles import plan_card_roles  # type: ignore
    from budget import BudgetError, BudgetTracker  # type: ignore
    from log_setup import (_MASK, CONSOLE_SKIP_EXTRA, INTERNAL_PORTS, KEY_EVENT_EXTRA, mask_external,  # type: ignore
                           mask_fetched_text, mask_remote_text, secret_mask_values, set_known_secrets)
    from log_setup import WORKER_LOG_EXTRA, print_worker_group  # type: ignore
    from missing import parse_missing  # type: ignore
    from segment_split import all_photo, select_video_segments, to_segments  # type: ignore
    from prompt_pipeline import (  # type: ignore  # noqa: F401
        PHOTO_NUM_FRAMES, _prompt_ready, _video_prompt_ready, build_i2v_prompts, build_prompts,
    )
    from video_value import SCORE_BATCH_SIZE, score_segments, write_distribution  # type: ignore
    from config_loader import (  # type: ignore
        DEFAULT_MODEL_PROFILE, load_profile_requires_input_image, load_profile_seed_mode, profile_refs_enabled,
    )
    from naming import clip_filename  # type: ignore
    import previews  # type: ignore
    import ssh_probe  # type: ignore
    from release_adapter import (  # type: ignore  # noqa: F401
        CARD_DIAGNOSTIC_FILES, LINKS_FILENAME, PROMPTS_FILENAME, ReleaseInfo, ReleaseStore, ReleaseUploader,
    )
    from vast_client import (  # type: ignore  # noqa: F401
        WORKER_HTTP_PORT, GpuOffer, InstanceInfo, OfferFilter, VastClient, VastDestroyError,
        VastError, VastInstanceNotFound, VastRuntimeError, remove_instance_fields,
    )

try:
    from .orch_types import *  # noqa: F401,F403
except ImportError:
    from orch_types import *  # type: ignore  # noqa: F401,F403

def record_scan_samples(hist: dict, offers) -> None:
    """Добавляет пробу min_bid каждого предложения в историю по ключу (offer_id, machine_id).
    На ключ хранится не больше STABLE_WINDOW последних проб (deque с ограничением): память ограничена."""
    for o in offers:
        key = (o.offer_id, o.machine_id)
        dq = hist.get(key)
        if dq is None:
            dq = hist[key] = deque(maxlen=STABLE_WINDOW)
        dq.append((float(o.price_per_hr), o))


def rank_stable_offers(hist: dict, min_price: float, max_spread: float) -> list:
    """Стабильные предложения по истории, по возрастанию min_bid. Допускается предложение, у которого
    одновременно: проб не меньше STABLE_MIN_SAMPLES; (max - min) / min по последним STABLE_WINDOW пробам
    не больше max_spread; последняя проба min_bid не меньше min_price."""
    rows = []
    for dq in hist.values():
        if len(dq) < STABLE_MIN_SAMPLES:
            continue
        vals = [b for b, _ in list(dq)[-STABLE_WINDOW:]]
        last_bid, last_offer = dq[-1]
        if last_bid < min_price:
            continue
        lo = min(vals)
        if (max(vals) - lo) / lo > max_spread:
            continue
        rows.append(last_offer)
    rows.sort(key=lambda o: o.price_per_hr)
    return rows
READY_REASON = "воркер не готов"
# fix 3: причина от воркера (GET /health, поле reason) и текст снятия карты при отказе весов
WEIGHTS_FAILED_REASON = "weights_failed"
WEIGHTS_FAILED_RETIRE = "загрузка весов не удалась"
ACCEPT_REASON = "задача не принята"
PORTAL_NOT_IMPLEMENTED = "проверка через портал не реализована (SPEC 8.2, 13.1)"

# Число слотов референсов в workflow (как REF_SLOTS в worker/comfy_client.py)
REFS_MAX = 10


def _valid_refs(value) -> bool:
    """Поле refs из prompts.json: список различных целых чисел от 1 до REFS_MAX (bool не считается числом)."""
    if not isinstance(value, list):
        return False
    if any(isinstance(x, bool) or not isinstance(x, int) or not 1 <= x <= REFS_MAX for x in value):
        return False
    return len(set(value)) == len(value)


def _entry_refs(entry) -> Optional[list]:
    """Поле refs задачи из prompts.json: сначала верхний уровень entry["refs"], затем entry["extra"]["refs"].

    Генерация пишет refs внутрь extra; превью и старые файлы пишут на верхний уровень. None — поля нет.
    """
    if not isinstance(entry, dict):
        return None
    refs = entry.get("refs")
    if refs is None:
        extra = entry.get("extra")
        refs = extra.get("refs") if isinstance(extra, dict) else None
    return refs


def group_by_stack(nums: list, stack_of: Callable) -> list:
    """Переставляет номера так, что задачи одного стека (набора референсов) идут подряд.

    Стеки идут в порядке первого появления в исходном списке (порядок SRT); внутри стека порядок
    сохраняется. Сами номера клипов не меняются. Задачи без референсов образуют группу с ключом ().
    Если все номера без референсов, порядок не меняется.
    """
    groups: dict = {}
    for num in nums:
        groups.setdefault(stack_of(num), []).append(num)
    return [num for group in groups.values() for num in group]


_DONE_STATUSES = frozenset({"done", "completed", "ready"})
# A2: generated_links.txt обновляется после каждых N клипов, выгруженных в фоне
LINKS_REFRESH_EVERY = 20
# A2: период записи в лог, пока фоновая выгрузка ещё идёт при остановке
UPLOAD_JOIN_LOG_SEC = 60.0
_FAILED_STATUSES = frozenset({"failed", "error"})
# Нехватка видеопамяти при рендере: фраза из текста ComfyUI, которую воркер передаёт в ошибке задачи (worker/comfy_client.py)
OUT_OF_MEMORY_TEXT = "out of memory"



def make_value_sender(transport, gemini_options: dict):
    """Отправитель запроса оценки video_value через ManagedTransport (лимитер, цепочка моделей)."""
    opts = gemini_options
    managed = go.ManagedTransport(
        transport, opts.get("models", go.DEFAULT_MODELS),
        rpm_limit=opts.get("rpm_limit", 15), tpm_limit=opts.get("tpm_limit", 250_000),
        rpd_limit=opts.get("rpd_limit", 500))
    # оценка video_value: рассуждения выключены, чтобы весь вывод шёл в JSON
    return lambda prompt: managed.generate_json("", "", prompt, VALUE_SCHEMA,
                                                reasoning_effort="none")  # noqa: E731


def _all_video(segs, intro_seconds) -> dict:
    """Только видео-профиль (фото нет): все сегменты в видео, оценка Gemini не нужна (STEP 3b, V1).

    Ключи те же, что у select_video_segments; бюджет и видео-секунды считаются по сегментам.
    """
    ordered = sorted(segs, key=lambda s: (s.start, s.id))
    total = sum(s.duration for s in ordered)
    return {
        "video": [s.id for s in ordered],
        "photo": [],
        "budget_seconds": total,
        "video_seconds": total,
        "intro_seconds_used": intro_seconds,
    }


def _transport_provider(transport) -> str:
    """Провайдер текстового транспорта: атрибут provider у него самого или у внутренней обёртки (_inner).

    Нужен, потому что _ReworkCounter в cli.py не объявляет provider и хранит настоящий транспорт в _inner.
    Без атрибута считается gemini, как в gemini_orchestrator.
    """
    current = transport
    for _ in range(3):  # обёрток на практике одна; предел защищает от цикла
        provider = getattr(current, "provider", None)
        if isinstance(provider, str):
            return provider
        current = getattr(current, "_inner", None)
        if current is None:
            break
    return "gemini"


def _value_workers(transport, gemini_options: Optional[dict] = None) -> int:
    """Число потоков оценки video_value.

    Для OpenRouter: при переданных gemini_options — openrouter_thread_count(keys, openrouter_sends_per_window)
    (до keys * sends_per_window, как у генерации промптов); без них — min(keys, MAX_PARALLEL_BATCHES).
    Для Gemini и прочих транспортов: 1.
    """
    if _transport_provider(transport) != "openrouter":
        return 1
    try:
        keys = gp._provider_key_count("openrouter")
    except Exception:  # ключей нет или их не удалось прочитать: один поток, как раньше
        return 1
    if gemini_options is not None:
        return gp.openrouter_thread_count(keys, gemini_options.get("openrouter_sends_per_window"))
    return max(1, min(keys, gp.MAX_PARALLEL_BATCHES))


def split_for_run(srt_segments, missing, *, video_model, video_percent, intro_seconds,
                  send, distribution_path, photo_on=True, workers: int = 1) -> dict:
    """STEP 3b: распределение видео/фото для номеров из missing.txt, до любых промптов.

    video_model == "none": все сегменты в фото, send не вызывается.
    photo_on False (фото-профиля нет): все сегменты в видео, send не вызывается.
    иначе: оценка video_value через send (Gemini), затем select_video_segments.
    workers: число параллельных батчей оценки (передаётся в score_segments; по умолчанию 1).
    Ошибка оценки останавливает запуск: запасного значения по умолчанию нет.
    distribution_path None: файл не пишется, распределение всё равно считается и записывается в журнал.
    """
    segs = to_segments(srt_segments, missing)
    if video_model == "none":
        values = {}
        result = all_photo(segs)
    elif not photo_on:
        values = {}
        result = _all_video(segs, intro_seconds)
    else:
        batches = math.ceil(len(segs) / SCORE_BATCH_SIZE)
        parallel = max(1, min(workers, batches))
        # баннер начала: видно в журнале GitHub до первого запроса оценки
        log.info("=== Генерация распределения видео/фото: VIDEO_PERCENT %.1f%%, сегментов %d, батчей %d, "
                 "параллельно %d ===", video_percent, len(segs), batches, parallel)
        # журнал плана батчей до первого запроса
        log.info("Оценка video_value: сегментов %d, батчей %d по %d, VIDEO_PERCENT %.1f%%",
                 len(segs), batches, SCORE_BATCH_SIZE, video_percent)
        try:
            values = score_segments(segs, send, workers=workers)
        except ValueError as exc:
            log.info("=== Распределение видео/фото не удалось: %s ===", exc)
            raise gp.GeminiRuntimeError(
                f"Оценка video_value через Gemini не удалась: {exc} Запуск остановлен, запасного значения нет."
            ) from None
        result = select_video_segments(segs, values, video_percent, intro_seconds)
        log.info("=== Распределение видео/фото готово: видео %d сегментов, фото %d сегментов ===",
                 len(result["video"]), len(result["photo"]))
    if distribution_path is not None:
        write_distribution(distribution_path, result, segs, values)
        log.info("Распределение записано в файл: %s.", distribution_path)
    else:
        log.warning("Папка артефакта не задана: распределение записано только в журнал.")
    log.info("Распределение видео/фото: видео %d сегментов, фото %d сегментов; VIDEO_PERCENT %.1f%%; "
             "бюджет видео %.1f с, видео %.1f с.",
             len(result["video"]), len(result["photo"]), video_percent,
             result["budget_seconds"], result["video_seconds"])
    return result


def plan_split(srt_segments, missing, *, video_model, video_percent, intro_seconds, transport,
               gemini_options: dict, photo_on: bool, distribution_path) -> dict:
    """Единое правило распределения для запуска и для проверки: оценка Gemini только при обоих видах."""
    send = None
    workers = 1
    if video_model != "none" and photo_on:
        send = make_value_sender(transport, gemini_options)
        # параллельность по ключам OpenRouter; для Gemini остаётся один поток
        workers = _value_workers(transport)
    return split_for_run(srt_segments, missing, video_model=video_model, video_percent=video_percent,
                         intro_seconds=intro_seconds, send=send, distribution_path=distribution_path,
                         photo_on=photo_on, workers=workers)



def wanted_segment_numbers(segments: list, missing_path, segments_all: bool) -> list:
    """Номера клипов для запуска и проверки.

    segments_all (segments: all в profile.yaml ниши): все номера SRT по возрастанию, missing.txt не читается.
    Иначе — parse_missing, как раньше.
    """
    if segments_all:
        numbers = sorted({s.num for s in segments})
        log.info("Сегменты для ниши: все из SRT (missing.txt не используется), сегментов %d.", len(numbers))
        return numbers
    return parse_missing(missing_path, segments)

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
