"""Логирование воркера, маскирование секретов и буфер логов."""
from __future__ import annotations

import collections
import logging
import os
import re
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Deque, Optional, Tuple

try:
    from Generate.worker.comfy_output import COMFY_LOG_LOGGER, COMFY_MARK, PIECE_LIMIT
except ImportError:
    from worker.comfy_output import COMFY_LOG_LOGGER, COMFY_MARK, PIECE_LIMIT

try:
    from .worker_constants import (
        BUILD_ENV, BUILD_UNKNOWN, DEFAULT_LOG_DIR, LOG_DIR_ENV, LOG_FORMAT,
        LOG_LEVEL_ENV, LOG_LEVELS, SEGMENT_LINES, SEGMENT_NAME, STDOUT_HANDLER_NAME,
    )
except ImportError:
    from worker_constants import (
        BUILD_ENV, BUILD_UNKNOWN, DEFAULT_LOG_DIR, LOG_DIR_ENV, LOG_FORMAT,
        LOG_LEVEL_ENV, LOG_LEVELS, SEGMENT_LINES, SEGMENT_NAME, STDOUT_HANDLER_NAME,
    )

# ---------------------------------------------------------------------------
# Маскирование секретов в логах (SPEC 0.1). До этого воркер не маскировал ничего.
# ---------------------------------------------------------------------------

MASK = "***"
# Значения короче этого не регистрируются: маска испортила бы обычный текст логов.
MIN_SECRET_LEN = 8
_SECRET_VALUES: set = set()
_SECRETS_LOCK = threading.Lock()
# (шаблон, нужна ли группа-префикс): префикс («Authorization:») остаётся, значение заменяется
_SECRET_PATTERNS = (
    (re.compile(r"(?i)(authorization\s*:)[^\r\n]*"), True),
    (re.compile(r"(?i)(x-worker-token\s*[:=]\s*)\S+"), True),
    (re.compile(r"(?i)(bearer\s+)\S+"), True),
    (re.compile(r"sk-[A-Za-z0-9_-]{8,}"), False),
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), False),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), False),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), False),
)


def register_secret(value: Optional[str]) -> None:
    """Регистрирует значение секрета (токен воркера, HF_TOKEN) для маскирования."""
    if value and len(value) >= MIN_SECRET_LEN:
        with _SECRETS_LOCK:
            _SECRET_VALUES.add(value)


def mask_secrets(text: str) -> str:
    """Заменяет известные секреты и выглядящие как ключи строки на «***»."""
    with _SECRETS_LOCK:
        values = sorted(_SECRET_VALUES, key=len, reverse=True)
    for value in values:
        text = text.replace(value, MASK)
    for pattern, keep_prefix in _SECRET_PATTERNS:
        if keep_prefix:
            text = pattern.sub(lambda m: m.group(1) + MASK, text)
        else:
            text = pattern.sub(MASK, text)
    return text


# Адреса перенаправлений aria2 (Hugging Face, CDN) могут нести подписанную query-часть: она не нужна в логе (SPEC 0.1)
_URL_QUERY_RE = re.compile(r"(https?://[^\s?#]+)\?\S*")


def strip_url_queries(text: str) -> str:
    """Заменяет query-часть http(s)-адресов на «?***». Путь адреса остаётся для диагностики."""
    return _URL_QUERY_RE.sub(lambda m: m.group(1) + "?" + MASK, text)


class MaskingFormatter(logging.Formatter):
    """Форматтер, который маскирует всю строку (включая трассировку) перед выводом."""

    def format(self, record: logging.LogRecord) -> str:
        return mask_secrets(super().format(record))


# ---------------------------------------------------------------------------
# Буфер логов и настройка логирования (SPEC 8.4)
# ---------------------------------------------------------------------------

def normalize_build(value: Optional[str]) -> str:
    """Значение сборки для строки «Сборка воркера: …»: без переводов строк и пробелов по краям."""
    text = " ".join(str(value or "").split())
    return text or BUILD_UNKNOWN


def build_line(build: Optional[str]) -> str:
    return f"Сборка воркера: {normalize_build(build)}"


def _escape_entry(text: str) -> str:
    # Запись занимает одну физическую строку файла: обратная косая черта удваивается,
    # перевод строки записывается как два символа «\n» (обратно разбирается в _unescape_entry).
    return text.replace("\\", "\\\\").replace("\n", "\\n")


_UNESCAPE_RE = re.compile(r"\\(.)", re.DOTALL)


def _unescape_entry(text: str) -> str:
    return _UNESCAPE_RE.sub(lambda m: "\n" if m.group(1) == "n" else m.group(1), text)


def worker_log_dir() -> Optional[str]:
    """Каталог сегментов: WORKER_LOG_DIR не задана — DEFAULT_LOG_DIR; задана пустой — временный каталог (None)."""
    raw = os.environ.get(LOG_DIR_ENV)
    if raw is None:
        return DEFAULT_LOG_DIR
    return raw.strip() or None


class LogSegmentStore:
    """Строки лога в файлах seg-NNNNNN.log по SEGMENT_LINES строк. Номер строки сквозной, с 1.

    Строка N лежит в сегменте (N-1)//SEGMENT_LINES + 1 на месте (N-1)%SEGMENT_LINES.
    В памяти держатся только счётчики и позиция незавершённой строки в текущем файле; строки
    читаются с диска. Каждая часть маскируется до записи. Файл сбрасывается после каждой записи.
    Незавершённая строка (часть из ComfyUI) уже в файле, но в GET /logs не видна, пока не закрыта.
    """

    def __init__(self, directory: Optional[str]) -> None:
        self.dir = self._prepare_dir(directory)
        self._remove_previous()
        self._lock = threading.RLock()
        self._seq = 0                          # закрытых строк
        self._seg = 0                          # номер текущего файла
        self._seg_count = 0                    # закрытых строк в текущем файле
        self._fh: Any = None
        self._open_pos: Optional[int] = None   # байт в текущем файле, с которого начата незакрытая строка
        self._queued: collections.deque = collections.deque()  # готовые строки, ждущие закрытия незакрытой
        self._closed = False

    @staticmethod
    def _prepare_dir(directory: Optional[str]) -> Path:
        if directory:
            path = Path(directory)
            try:
                path.mkdir(parents=True, exist_ok=True)
                return path
            except OSError as exc:
                print(f"Каталог логов недоступен ({type(exc).__name__}): логи пишутся во временный каталог.",
                      file=sys.stderr, flush=True)
        return Path(tempfile.mkdtemp(prefix="worker_logs_"))

    def _remove_previous(self) -> None:
        """Файлы сегментов прошлого запуска удаляются при создании хранилища: номера строк начинаются с 1."""
        for path in self.dir.glob("seg-*.log"):
            path.unlink(missing_ok=True)

    def _begin_entry(self) -> None:
        if self._fh is None or self._seg_count >= SEGMENT_LINES:
            if self._fh is not None:
                self._fh.close()
            self._seg += 1
            self._seg_count = 0
            self._fh = open(self.dir / SEGMENT_NAME.format(self._seg), "ab")
        self._fh.seek(0, os.SEEK_END)
        self._open_pos = self._fh.tell()

    def write(self, text: str) -> None:
        """Часть строки (без перевода строки). Маска применяется до записи в файл."""
        data = _escape_entry(mask_secrets(text)).encode("utf-8")
        with self._lock:
            if self._closed:
                return
            if self._open_pos is None:
                self._begin_entry()
            self._fh.write(data)
            self._fh.flush()

    def commit(self) -> None:
        """Закрывает строку: перевод строки в файл, строка получает номер. Затем пишутся строки, ждавшие её."""
        with self._lock:
            if self._closed:
                return
            if self._open_pos is None:
                self._begin_entry()
            self._fh.write(b"\n")
            self._fh.flush()
            self._open_pos = None
            self._seq += 1
            self._seg_count += 1
            self._drain_locked()

    def cancel(self) -> None:
        """Отменяет незавершённую строку: её части удаляются из файла (строка с «\\r» заменяется последним состоянием).
        Трогает только свою незакрытую строку: строки других источников не удаляются."""
        with self._lock:
            if self._closed or self._open_pos is None:
                return
            self._fh.flush()
            os.ftruncate(self._fh.fileno(), self._open_pos)
            self._fh.seek(0, os.SEEK_END)
            self._open_pos = None
            self._drain_locked()

    def write_line(self, parts: list) -> None:
        """Строка целиком (части без перевода строки). Маска, запись и перевод строки выполняются под одной
        блокировкой, поэтому строки других источников в неё не попадают. Если открыта незакрытая строка
        (части длиннее PIECE_LIMIT), эта строка ждёт её закрытия и пишется сразу после неё."""
        data = b"".join(_escape_entry(mask_secrets(part)).encode("utf-8") for part in parts)
        with self._lock:
            if self._closed:
                return
            self._queued.append(data)
            self._drain_locked()

    def _drain_locked(self) -> None:
        """Пишет ожидающие строки, пока нет незакрытой строки. Вызывать под блокировкой."""
        while self._queued and self._open_pos is None and not self._closed:
            data = self._queued.popleft()
            self._begin_entry()
            self._fh.write(data + b"\n")
            self._fh.flush()
            self._open_pos = None
            self._seq += 1
            self._seg_count += 1

    def add_entry(self, text: str) -> None:
        self.write_line([text])

    def read(self, since: Optional[int] = None, tail: Optional[int] = None) -> Tuple[list, int]:
        """(строки, номер последней строки). since: строки с номером больше since; tail без since."""
        with self._lock:
            last = self._seq
            if since is not None:
                first = since + 1
            elif tail is not None:
                first = max(1, last - tail + 1)
            else:
                first = 1
            if first > last:
                return [], last
            out: list = []
            for seg in range((first - 1) // SEGMENT_LINES + 1, (last - 1) // SEGMENT_LINES + 2):
                seg_first = (seg - 1) * SEGMENT_LINES + 1
                seg_last = min(seg * SEGMENT_LINES, last)
                parts = self._segment_bytes(seg).split(b"\n")
                chosen = parts[max(first, seg_first) - seg_first: seg_last - seg_first + 1]
                out.extend(_unescape_entry(p.decode("utf-8", errors="replace")) for p in chosen)
            return out, last

    def _segment_bytes(self, seg: int) -> bytes:
        with open(self.dir / SEGMENT_NAME.format(seg), "rb") as fh:
            return fh.read()

    @property
    def count(self) -> int:
        return self._seq

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._queued.clear()
            if self._fh is not None:
                self._fh.close()
                self._fh = None


class LogBuffer:
    """Буфер логов за весь запуск воркера: строки лежат на диске в сегментах (LogSegmentStore).
    Строки не вытесняются. max_lines принимается для совместимости и не используется (этап 9в2).
    Каждая строка имеет номер с 1 в порядке поступления.
    """

    def __init__(self, log_dir: Optional[str] = None, max_lines: Optional[int] = None) -> None:
        self._store = LogSegmentStore(log_dir)

    def add(self, line: str) -> None:
        self._store.add_entry(line)

    def write_piece(self, text: str) -> None:
        self._store.write(text)

    def end_piece(self) -> None:
        self._store.commit()

    def cancel_piece(self) -> None:
        self._store.cancel()

    def write_line(self, parts: list) -> None:
        self._store.write_line(parts)

    def read(self, since: Optional[int] = None, tail: Optional[int] = None) -> Tuple[list, int]:
        """(строки, номер последней строки). since: только строки с номером больше since; tail без since."""
        return self._store.read(since=since, tail=tail)

    def tail(self, n: Optional[int] = None) -> list:
        return self._store.read(tail=n)[0]

    def __len__(self) -> int:
        return self._store.count

    def close(self) -> None:
        self._store.close()


_COMFY_RECORD_FORMAT = logging.Formatter(LOG_FORMAT)


def _comfy_header() -> str:
    """Начало строки ComfyUI в буфере: как у записи логгера COMFY_LOG_LOGGER (время, уровень, имя, пометка)."""
    record = logging.LogRecord(COMFY_LOG_LOGGER, logging.INFO, __file__, 0, COMFY_MARK, None, None)
    return _COMFY_RECORD_FORMAT.format(record)


class _LineSink:
    """Приёмник частей строки для ComfyOutputReader. Части копятся в памяти и пишутся в буфер одной записью
    по окончании строки (LogSegmentStore.write_line): строка ComfyUI не перемешивается с записями других
    источников (телеметрия, журнал, bootstrap.log). Только строка длиннее PIECE_LIMIT без перевода строки
    начинает писаться в буфер как незакрытая запись по частям (write_piece), как и раньше.
    header — начало строки (для ComfyUI: как у записи логгера), prefix — пометка перед текстом."""

    def __init__(self, logbuf: LogBuffer, *, header: Optional[Callable[[], str]] = None,
                 prefix: str = "") -> None:
        self._logbuf = logbuf
        self._header = header
        self._prefix = prefix
        self._parts: list = []
        self._size = 0
        self._spilled = False          # строка уже открыта в буфере по частям

    def write_piece(self, text: str) -> None:
        if self._spilled:
            self._logbuf.write_piece(text)
            return
        if not self._parts:            # первая часть строки: начало и пометка
            text = (self._header() if self._header else "") + self._prefix + text
        self._parts.append(text)
        self._size += len(text)
        if self._size > PIECE_LIMIT:
            self._spilled = True
            self._logbuf.write_piece("".join(self._parts))
            self._parts = []

    def cancel_line(self) -> None:
        if self._spilled:
            self._logbuf.cancel_piece()
        self._reset()

    def end_line(self) -> None:
        if self._spilled:
            self._logbuf.end_piece()
        elif self._parts:
            self._logbuf.write_line(self._parts)
        self._reset()

    def _reset(self) -> None:
        self._parts = []
        self._size = 0
        self._spilled = False


class BufferHandler(logging.Handler):
    """Пишет отформатированные записи в LogBuffer (то же, что уходит в stdout)."""

    def __init__(self, buffer: LogBuffer) -> None:
        super().__init__()
        self.buffer = buffer
        self.setFormatter(MaskingFormatter(LOG_FORMAT))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.buffer.add(self.format(record))
        except Exception:  # журнал не должен ронять обработку запроса
            self.handleError(record)


def read_log_level(raw: Optional[str]) -> Tuple[str, bool]:
    """(уровень, корректно ли задан). Пусто = INFO. Неизвестное значение = INFO с предупреждением.

    Значение в сообщении не печатается: оно может оказаться чем угодно (SPEC 0.1).
    """
    value = (raw or "").strip()
    if not value:
        return "INFO", True
    if value in LOG_LEVELS:
        return value, True
    return "INFO", False


def configure_logging(level: str) -> None:
    """Вывод в stdout с маскированием; уровень корневого логгера = level."""
    root = logging.getLogger()
    for existing in list(root.handlers):
        if existing.get_name() == STDOUT_HANDLER_NAME:
            root.removeHandler(existing)
    handler = logging.StreamHandler(sys.stdout)
    handler.set_name(STDOUT_HANDLER_NAME)
    handler.setFormatter(MaskingFormatter(LOG_FORMAT))
    root.addHandler(handler)
    root.setLevel(getattr(logging, level))


