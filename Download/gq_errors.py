from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional

from google.genai import errors as genai_errors

# ---------------------------------------------------------------------------
# Разбор ошибок Gemini API (коды, quotaId, retryDelay)
# ---------------------------------------------------------------------------

_STATUS_CODE_RE = re.compile(r"\b([1-5]\d{2})\b")
_QUOTA_ID_RE = re.compile(r"quotaId['\"]?\s*:\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
_RETRY_HOURS_RE = re.compile(r"retry in\s+([\d.]+)\s*hours?\b", re.IGNORECASE)
_RETRY_SECONDS_RE = re.compile(r"retry in\s+([\d.]+)\s*s(?:econds)?\b", re.IGNORECASE)
_RETRY_DELAY_FIELD_RE = re.compile(r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]", re.IGNORECASE)


def _extract_status_code(e: Exception) -> Optional[int]:
    """Достаёт HTTP-код из исключения даже если атрибут .code недоступен в текущей
    версии SDK - парсим из текстового представления ошибки как запасной вариант."""
    code = getattr(e, "code", None)
    if isinstance(code, int):
        return code
    m = _STATUS_CODE_RE.search(str(e))
    return int(m.group(1)) if m else None


def _is_daily_quota_error(e: Exception) -> bool:
    m = _QUOTA_ID_RE.search(str(e))
    return bool(m and "perday" in m.group(1).lower())


def _extract_retry_delay_seconds(e: Exception) -> Optional[float]:
    s = str(e)
    m = _RETRY_HOURS_RE.search(s)
    if m:
        return float(m.group(1)) * 3600
    m = _RETRY_SECONDS_RE.search(s)
    if m:
        return float(m.group(1))
    m = _RETRY_DELAY_FIELD_RE.search(s)
    if m:
        return float(m.group(1))
    return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hours_since(iso_ts: str) -> float:
    try:
        then = datetime.fromisoformat(iso_ts)
    except ValueError:
        return 9999.0
    return (datetime.now(timezone.utc) - then).total_seconds() / 3600


