from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

try:  # пакетный и «плоский» импорт (как в остальных модулях core)
    from .srt_parser import Segment
    from .cues_loader import build_batch_cue_guide, format_segment_cue
    from .model_constants import PRESET_NONE, PROFILE_NAME_PATTERN
    from .frame_rules import rephrase_note  # правило для запрещённых типов кадра (шаг 4)
    from .prompt_check import (PROBLEM_CAMERA_MOTION, find_camera_motion, find_problems,  # проверка промптов (шаг 6)
                           make_problem, problem_ru, rework_remark,
                           CONTENT_HINT_BY_REASON, content_reasons, ethnicity_reasons, ethnicity_hits, RELAXABLE_RULES,
                           CONTENT_REASON_RU, PROBLEM_PEOPLE_COUNT, PROBLEM_ETHNICITY, people_hint, problem_code, problem_label,
                           RulesValues, PEOPLE_LIMIT, EMOTION_VALUES, SUBJECT_SOURCE_VALUES,
                           PROBLEM_MANY_OF_ONE, MANY_OF_ONE_VEHICLES_HINT_EN, animal_plurals_by_count,
                           PROBLEM_REF_TAG, PROBLEM_DUPLICATE_PROMPT, validate_allowed_shot_items,
                           PROBLEM_DANGLING_TEXT, PROBLEM_LETTERING_NOT_IN_SEGMENT, frame_has_lettering)
except ImportError:  # pragma: no cover
    from srt_parser import Segment  # type: ignore
    from cues_loader import build_batch_cue_guide, format_segment_cue  # type: ignore
    from model_constants import PRESET_NONE, PROFILE_NAME_PATTERN  # type: ignore
    from frame_rules import rephrase_note  # type: ignore
    from prompt_check import (PROBLEM_CAMERA_MOTION, find_camera_motion, find_problems,  # type: ignore
                          make_problem, problem_ru, rework_remark,
                          CONTENT_HINT_BY_REASON, content_reasons, ethnicity_reasons, ethnicity_hits, RELAXABLE_RULES,
                          CONTENT_REASON_RU, PROBLEM_PEOPLE_COUNT, PROBLEM_ETHNICITY, people_hint, problem_code, problem_label,
                           RulesValues, PEOPLE_LIMIT, EMOTION_VALUES, SUBJECT_SOURCE_VALUES,
                           PROBLEM_MANY_OF_ONE, MANY_OF_ONE_VEHICLES_HINT_EN, animal_plurals_by_count,
                           PROBLEM_REF_TAG, PROBLEM_DUPLICATE_PROMPT, validate_allowed_shot_items,
                           PROBLEM_DANGLING_TEXT, PROBLEM_LETTERING_NOT_IN_SEGMENT, frame_has_lettering)

try:  # отметка «ключевое событие» для консоли GitHub (см. log_setup.ConsoleFilter)
    from .log_setup import KEY_EVENT_EXTRA
except ImportError:
    try:
        from log_setup import KEY_EVENT_EXTRA  # type: ignore
    except ImportError:  # log_setup тянет vast_client, а тот — httpx; без httpx модуль грузится, значение то же
        KEY_EVENT_EXTRA = {"console_key": True}


try:
    from .gemini_types import (API_BASE_URL,API_KEY_HEADER,GeminiInputError,GeminiRuntimeError,log)
except ImportError:  # pragma: no cover
    from gemini_types import (API_BASE_URL,API_KEY_HEADER,GeminiInputError,GeminiRuntimeError,log)  # type: ignore

def _silence_http_logs() -> None:
    for name in ("httpx", "httpcore"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)


_SAFE_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,40}$")


def _safe_error_fields(response: Any) -> tuple:
    """(code, daily_quota, retry_after) из тела ошибки. Текст сообщения из тела не берётся."""
    code, daily, retry = "", False, None
    try:
        err = response.json().get("error", {})
        c = err.get("status") or err.get("code")
        if isinstance(c, str):
            c = c.upper()
            if _SAFE_CODE_RE.match(c):
                code = c
        for d in err.get("details", []) or []:
            if not isinstance(d, dict):
                continue
            for v in d.get("violations", []) or []:
                qid = str(v.get("quotaId", "")) if isinstance(v, dict) else ""
                # суточная квота: как _is_daily_quota_error в Download/generate_queries.py (без учёта регистра)
                if "perday" in qid.lower():
                    daily = True
            delay = d.get("retryDelay")
            if isinstance(delay, str):
                m = re.fullmatch(r"(\d+(?:\.\d+)?)s", delay)
                if m:
                    retry = float(m.group(1))
    except Exception:
        pass
    if code == "QUOTA_EXCEEDED":   # запасной признак суточной квоты
        daily = True
    return code, daily, retry


def _quota_log_fields(response: Any) -> list:
    """Безопасные поля тела 429 для диагностики: какая квота исчерпана. Только перечисленные ключи;
    error.message, содержимое запроса и ключ API не берутся. Для сбоя разбора возвращается неполный список."""
    def _text(value: Any) -> str:
        if value is None or isinstance(value, (dict, list)):
            return ""  # вложенные структуры в лог не пишем
        return str(value)[:200]

    out: list = []
    try:
        err = response.json().get("error", {})
        if not isinstance(err, dict):
            return out
        out.append({"status": _text(err.get("status")), "code": _text(err.get("code"))})
        for d in err.get("details", []) or []:
            if not isinstance(d, dict):
                continue
            item = {"@type": _text(d.get("@type"))}
            for key in ("quotaId", "quotaMetric", "quotaValue", "retryDelay"):
                if key in d:
                    item[key] = _text(d.get(key))
            violations = [
                {k: _text(v.get(k)) for k in ("quotaMetric", "quotaId", "quotaValue") if k in v}
                for v in (d.get("violations", []) or []) if isinstance(v, dict)
            ]
            if violations:
                item["violations"] = violations
            out.append(item)
    except Exception:
        pass
    return out

# Значения по умолчанию для лимитов пула: совпадают с config.default.yaml. Конфиг (cli) передаёт свои значения явно.
DEFAULT_POOL_RPM = 15         # запросов в минуту
DEFAULT_POOL_TPM = 250_000    # токенов в минуту
DEFAULT_POOL_RPD = 500        # запросов в сутки на одну модель
# Оценка токенов для TPM: те же константы, что в gemini_orchestrator (CHARS_PER_TOKEN, output_reserve_tokens).
POOL_CHARS_PER_TOKEN = 3
POOL_OUTPUT_RESERVE_TOKENS = 2000


def _pool_module():
    """Модуль пула подгружается при создании транспорта: gemini_pool сам импортирует gemini_prompts."""
    try:
        from . import gemini_pool as gpool
    except ImportError:  # плоский импорт, как в остальных модулях core
        import gemini_pool as gpool  # type: ignore
    return gpool


def _retry_after_header(response: Any) -> Optional[float]:
    """Заголовок Retry-After в секундах. Дата в HTTP-формате или мусор дают None."""
    try:
        value = float(response.headers.get("Retry-After", ""))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


class RealTransport:
    """Реальный транспорт Gemini на httpx поверх общего пула ключей (gemini_pool).

    Для каждого вызова generate_json берётся ключ (lease) из пула; ключ уходит только в заголовок
    x-goog-api-key; в URL, логи и исключения он не попадает. Исход запроса возвращается в пул."""

    def __init__(self, *, pool: Any = None, timeout: float = 120.0, client: Any = None,
                 base_url: str = API_BASE_URL, environ: Any = None,
                 rpm_limit: int = DEFAULT_POOL_RPM, tpm_limit: int = DEFAULT_POOL_TPM,
                 rpd_limit: int = DEFAULT_POOL_RPD, model_limits: Any = None):
        # лимиты передаются в пул; без явных значений берутся DEFAULT_POOL_* (совпадают с конфигом по умолчанию)
        # model_limits: модель -> (rpm, tpm, rpd); для остальных моделей действуют общие лимиты
        try:
            import httpx
        except ImportError:
            raise GeminiInputError("Не установлен пакет httpx.") from None
        self._gpool = _pool_module()
        if pool is None:
            # ключи читаются здесь, при создании пула; в самом запросе окружение не трогаем
            keys = self._gpool.load_gemini_keys(os.environ if environ is None else environ)
            pool = self._gpool.KeyPool(keys, rpm_limit=rpm_limit, tpm_limit=tpm_limit, rpd_limit=rpd_limit,
                                       model_limits=model_limits)
        self._pool = pool
        self._tpm = tpm_limit    # оценка токенов не должна превышать TPM пула
        _silence_http_logs()
        self._httpx = httpx
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout)
        self._base_url = base_url.rstrip("/")

    def __repr__(self) -> str:
        return "RealTransport()"

    def close(self) -> None:
        """Закрывает внутренний httpx.Client. Клиент, переданный снаружи, не закрывается.
        Повторный вызов безопасен."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "RealTransport":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def generate_json(self, model: str, system: str, user: str, schema: dict) -> str:
        gpool = self._gpool
        url = f"{self._base_url}/{model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json",
                                 "responseJsonSchema": schema},
        }
        tokens = min((len(system) + len(user)) // POOL_CHARS_PER_TOKEN + 1 + POOL_OUTPUT_RESERVE_TOKENS,
                     self._tpm)
        try:
            lease = self._pool.acquire(model, tokens=tokens)
        except gpool.AllKeysExhaustedError:
            # все ключи исчерпали суточную квоту: признак daily_quota, чтобы ManagedTransport сменил модель
            # или остановил прогон (как раньше, без временного сбоя)
            raise GeminiRuntimeError(
                "Все ключи Gemini исчерпали суточную квоту.",
                status=429, code="RESOURCE_EXHAUSTED", daily_quota=True) from None
        # заголовок с ключом живёт только внутри этого вызова и никуда не передаётся
        headers = {API_KEY_HEADER: lease.api_key, "Content-Type": "application/json"}
        try:
            resp = self._client.post(url, headers=headers, json=body)
        except self._httpx.HTTPError as e:
            # ключ не виноват: состояние не меняется; в сообщение идёт только имя класса ошибки
            self._pool.release(lease, gpool.Outcome.NETWORK_ERROR, model)
            raise GeminiRuntimeError(
                f"Сбой сети при обращении к Gemini ({type(e).__name__}).") from None
        except Exception as e:
            # любой сбой до ответа тоже без штрафа ключу
            self._pool.release(lease, gpool.Outcome.NETWORK_ERROR, model)
            raise GeminiRuntimeError(
                f"Непредвиденный сбой при обращении к Gemini ({type(e).__name__}).") from None

        status = resp.status_code
        if status == 200:
            self._pool.release(lease, gpool.Outcome.SUCCESS, model)
        else:
            code, daily, retry = _safe_error_fields(resp)
            if status == 429:
                if daily:
                    self._pool.release(lease, gpool.Outcome.DAILY_QUOTA, model)
                else:
                    self._pool.release(lease, gpool.Outcome.RATE_LIMITED, model,
                                       retry_after=_retry_after_header(resp))
            else:
                # 500, 503, 504 и прочие ошибки (в том числе 4xx): ключ не виноват, состояние не меняется
                self._pool.release(lease, gpool.Outcome.SERVER_ERROR, model)
            extra = f", код {code}" if code else ""
            err = GeminiRuntimeError(
                f"Gemini вернул ошибку: HTTP {status}{extra}.",
                status=status, code=code, daily_quota=daily, retry_after=retry)
            if status == 429:
                # диагностика: какая квота исчерпана; ключ, промпт и текст ответа в лог не пишутся
                log.warning("HTTP 429 от Gemini, модель %s: признаки квоты %s; оценка входных токенов: %d.",
                            model, json.dumps(_quota_log_fields(resp), ensure_ascii=False),
                            round((len(system) + len(user)) / 4))
            if status == 429 and daily:
                # квота исчерпана только у этого ключа для этой модели: пул может выдать другой ключ.
                # ManagedTransport по этому признаку повторит модель, а не переключит её.
                err.key_exhausted_only = True
            raise err
        try:
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        except Exception:
            # пустой/заблокированный ответ: пусть валидатор пометит батч и сделает retry
            return ""