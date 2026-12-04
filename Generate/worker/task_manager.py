"""Управление очередью задач, выполнением ComfyUI и переключением профилей."""
from __future__ import annotations

import collections
import hashlib
import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional, Tuple

try:
    from Generate.worker.comfy_client import (
        ComfyClient, ComfyError, inject_workflow, new_second_pass_seed, set_profile_type)
    from Generate.worker.comfy_output import COMFY_MARK, ComfyOutputReader, PIECE_LIMIT
except ImportError:
    from worker.comfy_client import (
        ComfyClient, ComfyError, inject_workflow, new_second_pass_seed, set_profile_type)
    from worker.comfy_output import COMFY_MARK, ComfyOutputReader, PIECE_LIMIT

try:
    from .worker_constants import (
        DEFAULT_IDLE_TIMEOUT_MIN, DEFAULT_MAX_UNACKED, DEFAULT_OUTPUT_DIR,
        SWITCH_BUSY_TEXT, SWITCH_EXIT_REFUSED, SWITCH_RUNNING_TEXT, SWITCH_STATES,
        _RE_RANGE,
    )
    from .worker_logging import mask_secrets
except ImportError:
    from worker_constants import (
        DEFAULT_IDLE_TIMEOUT_MIN, DEFAULT_MAX_UNACKED, DEFAULT_OUTPUT_DIR,
        SWITCH_BUSY_TEXT, SWITCH_EXIT_REFUSED, SWITCH_RUNNING_TEXT, SWITCH_STATES,
        _RE_RANGE,
    )
    from worker_logging import mask_secrets

log = logging.getLogger("Generate.worker.server")

class BacklogFullError(Exception):
    """Слишком много готовых, но не подтверждённых клипов."""


class RangeNotSatisfiableError(Exception):
    """Запрошенный диапазон байт не пересекается с файлом."""


# ---------------------------------------------------------------------------
# Диапазоны (RFC 7233)
# ---------------------------------------------------------------------------

def parse_range(header: Optional[str], size: int) -> Optional[Tuple[int, int]]:
    """Разбирает заголовок Range. None = отдать файл целиком.

    Некорректный по синтаксису или многодиапазонный заголовок игнорируется (200).
    Неудовлетворимый диапазон вызывает RangeNotSatisfiableError (416).
    """
    if not header:
        return None
    match = _RE_RANGE.match(header.strip())
    if not match:
        return None
    first, last = match.groups()
    if not first and not last:
        return None
    if not first:  # суффикс: последние N байт
        length = int(last)
        if length == 0 or size == 0:
            raise RangeNotSatisfiableError()
        return max(size - length, 0), size - 1
    start = int(first)
    if start >= size:
        raise RangeNotSatisfiableError()
    end = int(last) if last else size - 1
    if end < start:
        return None
    return start, min(end, size - 1)


# ---------------------------------------------------------------------------
# Dead-Man Switch (SPEC 8.3(а))
# ---------------------------------------------------------------------------

class DeadManSwitch:
    """Вызывает callback, если не было аутентифицированных запросов дольше timeout."""

    def __init__(self, timeout_seconds: float, callback: Callable[[], None],
                 check_interval: float = 5.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.timeout = float(timeout_seconds)
        self._callback = callback
        self._interval = check_interval
        self._clock = clock
        self._last = clock()
        self._fired = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def fired(self) -> bool:
        return self._fired

    def touch(self) -> None:
        with self._lock:
            self._last = self._clock()

    def check(self) -> bool:
        """Одна проверка. True, если выключатель сработал (сейчас или ранее)."""
        with self._lock:
            if self._fired:
                return True
            if self._clock() - self._last < self.timeout:
                return False
            self._fired = True
        # воркер только останавливает себя; уничтожение карты делает наблюдатель (SPEC 8.3, а)
        log.error("Нет запросов от раннера дольше %g с: остановка воркера.", self.timeout)
        try:
            self._callback()
        except Exception as exc:  # callback не должен ронять монитор
            log.error("Ошибка в обработчике остановки воркера: %s.", type(exc).__name__)
        return True

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            if self.check():
                break

    def start(self) -> None:
        if self._thread is not None:
            return
        self.touch()
        self._thread = threading.Thread(target=self._loop, name="dead-man-switch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------
# Менеджер задач
# ---------------------------------------------------------------------------

@dataclass
class _Task:
    task_id: str
    num: int
    prompt: str
    num_frames: int
    seed: int
    received: str = ""
    state: str = "queued"
    stage: str = "в очереди"
    error: Optional[str] = None
    path: Optional[Path] = None
    size_bytes: Optional[int] = None
    second_seed: Optional[int] = None  # сид второго прохода этого клипа (первый проход = seed)
    refs: Optional[Tuple[int, ...]] = None  # номера референсов задачи (отсортированы); None = без изменений workflow
    input_image: Optional[str] = None  # имя входного кадра clip_N.png (для I2V-профилей); None = без изменений
    acked: bool = False
    lines: Deque[str] = field(default_factory=collections.deque)  # журнал клипа целиком, без хвоста (этап 9в)


def _clock_text() -> str:
    return time.strftime("%H:%M:%S")


def prompt_fingerprint(prompt: str) -> str:
    """Короткий SHA-256 префикс промпта: по нему можно сверить клип с prompts.json без текста."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def _scrub(task: "_Task", text: str) -> str:
    """Текст без текста промпта и без секретов: в логи и ответы попадает только это (SPEC 0.1)."""
    if task.prompt:
        text = text.replace(task.prompt, "[текст промпта скрыт]")
    return mask_secrets(text)


class SwitchingError(Exception):
    """Воркер переключает модель: новые клипы не принимаются."""


def switch_refusal(manager: Any) -> Optional[str]:
    """Причина отказа в переключении или None, если переключение можно начать.

    Решение принимается только при простое: нет задач в очереди и в работе, нет непринятых клипов,
    и переключение ещё не идёт. Вызывать под блокировкой менеджера (TaskManager.begin_switch),
    чтобы между проверкой и переключением новый клип не успел попасть в очередь.
    """
    if manager.is_switching():
        return SWITCH_RUNNING_TEXT
    if manager.busy() or manager.unacked_count() > 0:
        return SWITCH_BUSY_TEXT
    return None


class TaskManager:
    """Последовательно выполняет задачи через ComfyUI (одна карта = один клип за раз)."""

    def __init__(self, comfy: Any, workflow: Optional[dict] = None,
                 bindings: Optional[dict] = None, output_dir: Any = DEFAULT_OUTPUT_DIR,
                 extra_inputs: Optional[dict] = None, max_unacked: int = DEFAULT_MAX_UNACKED,
                 task_timeout: float = 600.0,
                 on_event: Optional[Callable[[str], None]] = None,
                 input_dir: Any = None) -> None:
        self.comfy = comfy
        self.workflow = workflow if workflow is not None else {}
        self.bindings = bindings if bindings is not None else {}
        self.output_dir = Path(output_dir)
        self._input_dir: Optional[Path] = Path(input_dir) if input_dir is not None else None
        self.extra_inputs = extra_inputs or {}
        self.max_unacked = max_unacked
        self.task_timeout = task_timeout
        self._on_event = on_event  # снимок телеметрии при старте и конце клипа; не должен мешать задаче
        self._tasks: Dict[str, _Task] = {}
        # RLock: switch_refusal вызывает busy() и unacked_count() уже под блокировкой (begin_switch)
        self._lock = threading.RLock()
        self._switching = False  # идёт переключение профиля: новые клипы отклоняются (503)
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    # --- жизненный цикл ---
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="task-runner", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._queue.put(None)

    # --- публичный API ---
    def _unacked_locked(self) -> int:
        return sum(1 for t in self._tasks.values() if t.state == "done" and not t.acked)

    def unacked_count(self) -> int:
        with self._lock:
            return self._unacked_locked()

    def busy(self) -> bool:
        with self._lock:
            return any(t.state in ("queued", "running") for t in self._tasks.values())

    def is_switching(self) -> bool:
        with self._lock:
            return self._switching

    def begin_switch(self) -> Optional[str]:
        """Атомарно: если простой, ставит «переключается» и возвращает None; иначе текст отказа."""
        with self._lock:
            reason = switch_refusal(self)
            if reason is None:
                self._switching = True
            return reason

    def end_switch(self, workflow: dict, bindings: dict) -> None:
        """Переключение прошло: новые workflow и привязки ставятся под блокировкой, приём клипов снова открыт."""
        with self._lock:
            self.workflow = workflow
            self.bindings = bindings
            self._switching = False

    def abort_switch(self) -> None:
        """Переключение не удалось: workflow и привязки прежние, приём клипов снова открыт."""
        with self._lock:
            self._switching = False

    def _open_task_locked(self, num: int) -> Optional[_Task]:
        """Задача этого клипа, ещё не подтверждённая и не завершившаяся ошибкой (SPEC 8.1, идемпотентность)."""
        for task in self._tasks.values():
            if task.num == num and not task.acked and task.state != "error":
                return task
        return None

    def get_input_dir(self) -> Path:
        if self._input_dir is not None:
            return self._input_dir
        try:
            from .niche_refs import comfy_input_dir
        except ImportError:
            from niche_refs import comfy_input_dir
        return comfy_input_dir()

    def submit(self, num: int, prompt: str, num_frames: int, seed: int,
               refs: Optional[Tuple[int, ...]] = None,
               input_image: Optional[str] = None) -> str:
        """Ставит клип в очередь. Идемпотентность: если для того же номера есть открытая задача
        (не подтверждена и не в ошибке), возвращается её id и новая задача не создаётся.
        Проверка идёт до лимита очереди: повтор не должен получить 429 из-за собственной задачи."""
        received = _clock_text()
        with self._lock:
            if self._switching:
                raise SwitchingError()
            existing = self._open_task_locked(num)
            if existing is not None:
                task_id = existing.task_id
            else:
                if self._unacked_locked() >= self.max_unacked:
                    raise BacklogFullError()
                task_id = uuid.uuid4().hex
                task = _Task(task_id, num, prompt, num_frames, seed, received=received,
                             refs=refs, input_image=input_image)
                self._log(task, "задача принята, в очереди")
                self._tasks[task_id] = task
        if existing is not None:
            log.info("Клип %d уже принят (id %s): повтор не создаёт новую задачу.", num, task_id[:8])
            return task_id
        self._queue.put(task_id)
        # текст промпта в лог не пишем: только номер клипа, время, длина и хеш (SPEC 0.1)
        log.info("Клип %d принят в %s (id %s, промпт %d симв., sha256 %s).",
                 num, received, task_id[:8], len(prompt), prompt_fingerprint(prompt))
        return task_id

    def snapshot(self, task_id: str) -> Optional[dict]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            return {"state": task.state, "stage": task.stage,
                    "log_tail": "\n".join(task.lines),
                    "size_bytes": task.size_bytes, "error": task.error,
                    "seed_first": task.seed, "seed_second": task.second_seed}

    def file_info(self, task_id: str) -> Optional[Tuple[Path, int]]:
        """(путь, размер) готового и не подтверждённого файла, иначе None."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.state != "done" or task.acked or task.path is None:
                return None
            path = task.path
        try:
            return path, path.stat().st_size
        except OSError:
            return None

    def ack(self, task_id: str) -> bool:
        """Подтверждение скачивания: удаляет файл (и временное входное изображение). False, если задачи нет."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            path = task.path
            input_image = task.input_image
            task.acked = True
            task.size_bytes = None
            task.path = None
            task.input_image = None
            self._log(task, "скачивание подтверждено, файл удалён")
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                log.error("Не удалось удалить файл клипа: %s.", type(exc).__name__)
        if input_image is not None:
            try:
                try:
                    from .niche_refs import comfy_input_dir
                except ImportError:
                    from niche_refs import comfy_input_dir
                inp_dir = self.get_input_dir() if hasattr(self, "get_input_dir") else comfy_input_dir()
                (inp_dir / input_image).unlink(missing_ok=True)
            except OSError as exc:
                log.error("Не удалось удалить входное изображение: %s.", type(exc).__name__)
        log.info("Клип подтверждён и удалён (id %s).", task_id[:8])
        return True

    # --- внутреннее ---
    @staticmethod
    def _log(task: _Task, line: str) -> None:
        # журнал клипа отдаётся целиком (log_tail): строка маскируется при записи (этап 9в)
        task.lines.append(mask_secrets(f"[{time.strftime('%H:%M:%S')}] {line}"))

    def _set(self, task: _Task, state: str, stage: str) -> None:
        with self._lock:
            task.state = state
            task.stage = stage
            self._log(task, stage)

    def _loop(self) -> None:
        while True:
            task_id = self._queue.get()
            if task_id is None:
                return
            with self._lock:
                task = self._tasks.get(task_id)
            if task is not None:
                self._run(task)

    def _resolve_output(self, rel: str) -> Path:
        root = self.output_dir.resolve()
        full = (root / rel).resolve()
        if root != full and root not in full.parents:
            raise ComfyError("Путь результата выходит за пределы папки вывода ComfyUI.")
        if not full.is_file():
            raise ComfyError("Файл результата не найден на диске.")
        return full

    def _notify(self, text: str) -> None:
        """Событие для телеметрии: только постановка в очередь снимка, ошибка здесь клип не задевает."""
        if self._on_event is None:
            return
        try:
            self._on_event(text)
        except Exception:
            pass

    def _run(self, task: _Task) -> None:
        self._notify(f"начало клипа {task.num}")
        try:
            self._run_body(task)
        finally:
            self._notify(f"конец клипа {task.num}")

    def _run_body(self, task: _Task) -> None:
        started: Optional[float] = None
        try:
            self._set(task, "running", "подстановка параметров в workflow")
            prefix = f"clip_{task.num}_{task.task_id[:8]}"
            second_seed = new_second_pass_seed()
            with self._lock:
                task.second_seed = second_seed
            graph = inject_workflow(self.workflow, self.bindings, task.prompt,
                                    task.num_frames, task.seed, prefix, self.extra_inputs,
                                    second_seed=second_seed, refs=task.refs,
                                    input_image=task.input_image)
            self._set(task, "running", "постановка в очередь ComfyUI")
            started = time.monotonic()
            log.info("Клип %d: старт рендера в %s (id %s), сид первого прохода %d, сид второго прохода %d.",
                     task.num, _clock_text(), task.task_id[:8], task.seed, second_seed)
            prompt_id = self.comfy.queue_prompt(graph)
            self._set(task, "running", "генерация в ComfyUI")
            rel = self.comfy.wait_for_completion(prompt_id, timeout=self.task_timeout)
            path = self._resolve_output(rel)
            size = path.stat().st_size
            duration = time.monotonic() - started
            with self._lock:
                task.path = path
                task.size_bytes = size
            self._set(task, "done", "готово")
            log.info("Клип %d: конец рендера в %s, длительность %.1f с, размер %d байт (id %s).",
                     task.num, _clock_text(), duration, size, task.task_id[:8])
        except ComfyError as exc:
            self._fail(task, str(exc), started)
        except Exception as exc:  # без подробностей, чтобы не утекли лишние данные
            self._fail(task, f"Внутренняя ошибка воркера: {type(exc).__name__}.", started)
            # трассировка только на уровне DEBUG: в ней могут оказаться фрагменты данных запроса
            log.debug("Трассировка клипа %d:\n%s", task.num, _scrub(task, traceback.format_exc()))

    def _fail(self, task: _Task, message: str, started: Optional[float] = None) -> None:
        # полный текст ошибки, но без промпта и секретов (SPEC 0.1)
        message = _scrub(task, message)
        took = f", через {time.monotonic() - started:.1f} с" if started is not None else ""
        with self._lock:
            task.state = "error"
            task.stage = "ошибка"
            task.error = message
            self._log(task, f"ошибка: {message}")
        log.error("Задача клипа %d завершилась ошибкой%s: %s", task.num, took, message)


# ---------------------------------------------------------------------------
# HTTP-слой
# ---------------------------------------------------------------------------

