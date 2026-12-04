"""HTTP-сервис воркера на карте Vast.ai (SPEC разделы 8.1, 8.3(а), 8.4).

Только стандартная библиотека и httpx (через comfy_client) (SPEC 0.2).
Все сообщения на русском (SPEC 0.5). Токен WORKER_TOKEN берётся из окружения
и никогда не попадает в логи и тела ответов (SPEC 0.1).
"""
from __future__ import annotations

import collections
import hashlib
import hmac
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional, Tuple
from urllib.parse import parse_qs

try:
    from Generate.worker.comfy_client import (
        ComfyClient, ComfyError, REF_SLOTS, inject_workflow, new_second_pass_seed, set_profile_type)
    from Generate.worker.comfy_output import (
        COMFY_LOG_LOGGER, COMFY_MARK, ComfyOutputReader, PIECE_LIMIT)
    from Generate.worker.telemetry import SystemSampler, TelemetrySampler
except ImportError:  # запуск прямо на карте, без пакета Generate
    from worker.comfy_client import (
        ComfyClient, ComfyError, REF_SLOTS, inject_workflow, new_second_pass_seed, set_profile_type)
    from worker.comfy_output import COMFY_LOG_LOGGER, COMFY_MARK, ComfyOutputReader, PIECE_LIMIT
    from worker.telemetry import SystemSampler, TelemetrySampler

log = logging.getLogger("Generate.worker.server")


try:
    from .worker_constants import *  # noqa: F401, F403
    from .worker_constants import _ID_RE, _RE_ACK, _RE_FILE, _RE_INPUT_IMAGE, _RE_PROFILE_NAME, _RE_RANGE, _RE_TASK  # noqa: F401
    from .worker_logging import (  # noqa: F401
        MASK, MIN_SECRET_LEN, _SECRET_VALUES, _comfy_header, BufferHandler, _LineSink,
        LogBuffer, LogSegmentStore, MaskingFormatter, build_line, configure_logging,
        mask_secrets, normalize_build, read_log_level, register_secret, strip_url_queries,
        worker_log_dir,
    )
    from .task_manager import (  # noqa: F401
        BacklogFullError, DeadManSwitch, RangeNotSatisfiableError, SwitchingError,
        TaskManager, _Task, _clock_text, _scrub, parse_range, prompt_fingerprint,
        switch_refusal,
    )
    from .niche_refs import (  # noqa: F401
        NicheRefsError, SwitchFailed, _validate_input_image, _validate_payload,
        _yaml_flag_true, comfy_input_dir, copy_niche_refs, find_profile_folder,
        prepare_niche_refs, validate_profile_name,
    )
    from .http_handler import _make_handler  # noqa: F401
except ImportError:
    from worker_constants import *  # noqa: F401, F403
    from worker_constants import _ID_RE, _RE_ACK, _RE_FILE, _RE_INPUT_IMAGE, _RE_PROFILE_NAME, _RE_RANGE, _RE_TASK  # noqa: F401
    from worker_logging import (  # noqa: F401
        MASK, MIN_SECRET_LEN, _SECRET_VALUES, _comfy_header, BufferHandler, _LineSink,
        LogBuffer, LogSegmentStore, MaskingFormatter, build_line, configure_logging,
        mask_secrets, normalize_build, read_log_level, register_secret, strip_url_queries,
        worker_log_dir,
    )
    from task_manager import (  # noqa: F401
        BacklogFullError, DeadManSwitch, RangeNotSatisfiableError, SwitchingError,
        TaskManager, _Task, _clock_text, _scrub, parse_range, prompt_fingerprint,
        switch_refusal,
    )
    from niche_refs import (  # noqa: F401
        NicheRefsError, SwitchFailed, _validate_input_image, _validate_payload,
        _yaml_flag_true, comfy_input_dir, copy_niche_refs, find_profile_folder,
        prepare_niche_refs, validate_profile_name,
    )
    from http_handler import _make_handler  # noqa: F401

# ---------------------------------------------------------------------------
# Приложение
# ---------------------------------------------------------------------------

class WorkerApp:
    def __init__(self, token: str, comfy: Any, *, host: str = "0.0.0.0",
                 port: int = DEFAULT_PORT,
                 idle_timeout_seconds: float = DEFAULT_IDLE_TIMEOUT_MIN * 60.0,
                 on_idle_timeout: Optional[Callable[[], None]] = None,
                 check_interval: float = 5.0, workflow: Optional[dict] = None,
                 bindings: Optional[dict] = None, output_dir: Any = DEFAULT_OUTPUT_DIR,
                 extra_inputs: Optional[dict] = None,
                 max_unacked: int = DEFAULT_MAX_UNACKED,
                 task_timeout: float = 600.0,
                 log_level: str = "INFO",
                 build_id: str = BUILD_UNKNOWN,
                 comfy_log_path: Optional[str] = None,
                 telemetry_gpu_stats: Optional[Callable[[], dict]] = None,
                 telemetry_interval_check: float = 1.0,
                 ready_flag: Optional[str] = None,
                 comfy_flag: Optional[str] = None,
                 comfy_dead_flag: Optional[str] = None,
                 bootstrap_log_path: Optional[str] = None,
                 template_log_path: Optional[str] = None,
                 log_dir: Optional[str] = None,
                 profile_name: Optional[str] = None,
                 models_root: Any = None,
                 switch_script: Any = None,
                 weights_plan_script: Any = None,
                 nishes_root: Any = None,
                 input_dir: Any = None) -> None:
        if not token:
            raise ValueError("Не задан токен воркера: переменная окружения WORKER_TOKEN пуста.")
        if log_level not in LOG_LEVELS:
            raise ValueError("Уровень логов воркера должен быть INFO или DEBUG.")
        self.token = token
        self.log_level = log_level
        register_secret(token)
        register_secret(os.environ.get("HF_TOKEN", ""))
        self.logbuf = LogBuffer(log_dir)  # строки на диске, сегменты по SEGMENT_LINES (этап 9в2)
        self.build_id = normalize_build(build_id)
        self.logbuf.add(build_line(self.build_id))  # первая строка буфера (SPEC 8.4)
        self._log_handler = BufferHandler(self.logbuf)
        self._log_attached = False
        self.comfy = comfy
        self._input_dir: Optional[Path] = Path(input_dir) if input_dir is not None else None
        # Телеметрия: видеопамять берётся из /system_stats ComfyUI (check_health), см. telemetry.py
        self.sysampler = SystemSampler(gpu_stats=telemetry_gpu_stats or comfy.check_health,
                                       disk_path=output_dir)
        self.telemetry = TelemetrySampler(self.sysampler.snapshot, log_level,
                                          check_interval=telemetry_interval_check)
        self.manager = TaskManager(comfy, workflow, bindings, output_dir, extra_inputs,
                                   max_unacked, task_timeout, on_event=self.telemetry.notify,
                                   input_dir=input_dir)
        # Профиль модели (POST /profile, шаг W4): стартовый из MODEL_PROFILE, по умолчанию ltx25 (как в setup.sh)
        self.profile_name = profile_name or os.environ.get(MODEL_PROFILE_ENV) or DEFAULT_MODEL_PROFILE
        self.models_root = Path(models_root) if models_root else MODELS_ROOT_DEFAULT
        self.nishes_root = Path(nishes_root) if nishes_root else NISHES_ROOT_DEFAULT
        self.switch_script = Path(switch_script) if switch_script else SWITCH_SCRIPT_DEFAULT
        self.weights_plan_script = Path(weights_plan_script) if weights_plan_script else WEIGHTS_PLAN_DEFAULT
        self.switch_state = "idle"     # idle, switching, ready, failed, refused (SWITCH_STATES)
        self.switch_reason = ""
        # референсы ниши при старте (стартовый MODEL_PROFILE — ниша с refs_enabled): копия до первой задачи
        try:
            prepare_niche_refs(self.profile_dir, self.nishes_root, self.get_input_dir())
        except NicheRefsError as exc:
            self.switch_state = "failed"   # /task отказывает с причиной, как при сбое переключения
            self.switch_reason = mask_secrets(str(exc))
            log.error("Референсы ниши не скопированы при старте: %s", self.switch_reason)
        self.deadman = DeadManSwitch(idle_timeout_seconds,
                                     on_idle_timeout or self._default_shutdown,
                                     check_interval)
        # Вывод ComfyUI: файл из setup.sh; без пути строки ComfyUI в буфер не попадают
        self.comfy_reader: Optional[ComfyOutputReader] = None
        if comfy_log_path:
            self.comfy_reader = ComfyOutputReader(
                comfy_log_path, _LineSink(self.logbuf, header=_comfy_header), mask_secrets)
        # Файл готовности: без пути /health не ждёт файла (тесты, прямой запуск); в main() путь всегда задан
        self.ready_flag: Optional[Path] = Path(ready_flag) if ready_flag else None
        self.failed_flag: Optional[Path] = Path(str(ready_flag) + FAILED_FLAG_SUFFIX) if ready_flag else None
        # Файл «ComfyUI отвечает» (Правило A): без пути поле comfy_alive всегда false
        self.comfy_flag: Optional[Path] = Path(comfy_flag) if comfy_flag else None
        # Файл «ComfyUI умер» (Part 4): без пути состояние dead не выставляется
        self.comfy_dead_flag: Optional[Path] = Path(comfy_dead_flag) if comfy_dead_flag else None
        # Лог setup.sh и aria2: хвост с начала файла, маска и срез query-частей адресов (SPEC 8.1, 0.1)
        self.bootstrap_reader: Optional[ComfyOutputReader] = None
        if bootstrap_log_path:
            self.bootstrap_reader = ComfyOutputReader(
                bootstrap_log_path, _LineSink(self.logbuf),
                lambda text: mask_secrets(strip_url_queries(text)))
        # Лог ComfyUI шаблона: тот же читатель, что у bootstrap.log (без второго), строки с пометкой [comfyui]
        self.template_reader: Optional[ComfyOutputReader] = None
        self.template_log_path = template_log_path or None
        if self.template_log_path:
            self.template_reader = ComfyOutputReader(
                self.template_log_path, _LineSink(self.logbuf, prefix=TEMPLATE_COMFY_PREFIX),
                lambda text: mask_secrets(strip_url_queries(text)))
        self.httpd = ThreadingHTTPServer((host, port), _make_handler(self))
        self.httpd.daemon_threads = True
        self._serve_thread: Optional[threading.Thread] = None

    def get_input_dir(self) -> Path:
        return self._input_dir if self._input_dir is not None else comfy_input_dir()

    @property
    def profile_dir(self) -> Path:
        return find_profile_folder(self.models_root, self.nishes_root, self.profile_name)

    def request_switch(self, name: str) -> Tuple[int, dict]:
        """Принимает переключение: (код ответа, тело). Отказ не трогает веса и ComfyUI.

        Порядок проверок: имя, папка профиля, простой карты (begin_switch под блокировкой менеджера).
        Простой и отсутствие новых клипов гарантируются тем, что begin_switch ставит флаг переключения
        атомарно с проверкой, а submit под той же блокировкой отказывает (503), пока флаг стоит.
        """
        error = validate_profile_name(name)
        if error is not None:
            return 400, {"error": error}
        new_dir = find_profile_folder(self.models_root, self.nishes_root, name)
        if not new_dir.is_dir() or any(not (new_dir / fname).is_file() for fname in PROFILE_REQUIRED_FILES):
            return 400, {"error": "Папка профиля не найдена или в ней нет profile.yaml, workflow.json или bindings.json."}
        reason = self.manager.begin_switch()
        if reason is not None:
            return 409, {"error": reason}
        self.switch_reason = ""
        self.switch_state = "switching"
        threading.Thread(target=self._run_switch, args=(name, new_dir),
                         name="profile-switch", daemon=True).start()
        log.info("Переключение профиля на «%s» принято.", name)
        return 202, {"profile": name, "switch": "switching"}

    def _run_switch(self, name: str, new_dir: Path) -> None:
        """Фон: проверить новый профиль, запустить switch_profile.sh, при успехе сменить workflow и привязки.

        Новые workflow и привязки читаются до запуска скрипта: если файлы битые, веса не трогаются.
        Смена workflow и привязок идёт под блокировкой менеджера (end_switch) и только при простое.
        """
        old_dir = self.profile_dir
        try:
            try:
                info = self._read_profile_meta(new_dir)
                workflow = _load_json_file(str(new_dir / "workflow.json"), "workflow")
                bindings = _load_json_file(str(new_dir / "bindings.json"), "привязки")
            except (SwitchFailed, ValueError, ComfyError) as exc:
                # до запуска скрипта веса не тронуты: это отказ, карта продолжает работать
                self._switch_refused(str(exc))
                return
            rc, script_line = self._run_switch_script(old_dir, new_dir)
            if rc == SWITCH_EXIT_REFUSED:
                self._switch_refused(script_line or "скрипт отказал в переключении.")
                return
            if rc != 0:
                raise SwitchFailed(script_line or f"скрипт переключения завершился с кодом {rc}.")
            # референсы ниши до смены workflow: первая задача читает ref_N.png из папки входа ComfyUI
            try:
                prepare_niche_refs(new_dir, self.nishes_root, self.get_input_dir())
            except NicheRefsError as exc:
                raise SwitchFailed(str(exc)) from None
            set_profile_type(info["type"])
            self.manager.end_switch(workflow, bindings)
            self.profile_name = name
            self.switch_state = "ready"
            log.info("Переключение профиля на «%s» выполнено.", name)
        except (SwitchFailed, ValueError, ComfyError) as exc:
            self._switch_failed(str(exc))
        except Exception as exc:  # без подробностей: тип ошибки, не текст
            self._switch_failed(f"внутренняя ошибка переключения: {type(exc).__name__}.")
        finally:
            # «переключается» не должно остаться навсегда, даже если обработчик выше сам дал сбой
            if self.switch_state == "switching":
                self._switch_failed("переключение завершилось без результата.")

    def _switch_refused(self, reason: str) -> None:
        """Отказ до изменений: workflow, профиль и приём клипов прежние, карта остаётся в работе."""
        self.manager.abort_switch()
        self.switch_reason = mask_secrets(reason)
        self.switch_state = "refused"
        log.warning("Переключение профиля отклонено: %s", self.switch_reason)

    def _switch_failed(self, reason: str) -> None:
        """Сбой после удаления весов: карта не готова, /task отказывает, orchestrator заменит карту."""
        self.manager.abort_switch()
        self.switch_reason = mask_secrets(reason)
        self.switch_state = "failed"
        log.error("Переключение профиля не удалось: %s", self.switch_reason)

    def _read_profile_meta(self, new_dir: Path) -> dict:
        """Тип профиля из weights_plan.py meta (строки type=..., needs_token=..., files_total=...)."""
        proc = subprocess.run([sys.executable, str(self.weights_plan_script), "meta", str(new_dir)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise SwitchFailed("описание весов нового профиля не читается.")
        values = {}
        for line in proc.stdout.splitlines():
            key, sep, value = line.partition("=")
            if sep:
                values[key] = value
        if values.get("type") not in ("image", "video"):
            raise SwitchFailed("в описании нового профиля неизвестный тип.")
        return {"type": values["type"]}

    @staticmethod
    def _weights_base_url(new_dir: Path) -> str:
        """base_url из weights.json нового профиля (нужен, если HF_BASE_URL не задан в окружении)."""
        try:
            with open(new_dir / "weights.json", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return ""
        base = data.get("base_url") if isinstance(data, dict) else None
        return base if isinstance(base, str) else ""

    def _switch_env(self, new_dir: Path) -> dict:
        """Окружение для switch_profile.sh: унаследованное от setup.sh, плюс то, что setup.sh не экспортирует."""
        env = dict(os.environ)
        comfy_dir = env.get("COMFY_DIR", "")
        if not env.get("COMFY_MODELS_DIR") and comfy_dir:
            env["COMFY_MODELS_DIR"] = os.path.join(comfy_dir, "models")
        if not env.get("HF_BASE_URL"):
            env["HF_BASE_URL"] = self._weights_base_url(new_dir)
        env.setdefault("WORKER_BOOTSTRAP_LOG", DEFAULT_BOOTSTRAP_LOG)
        return env

    def _run_switch_script(self, old_dir: Path, new_dir: Path) -> Tuple[int, str]:
        """Запуск switch_profile.sh: (код выхода, последняя строка «[switch]» — причина или пусто)."""
        proc = subprocess.Popen(
            ["bash", str(self.switch_script), str(old_dir), str(new_dir)],
            env=self._switch_env(new_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        out_lines = []
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                out_lines.append(line)
                log.info("%s", line)  # строки скрипта уже без токенов; маска формата дополнительно применяется
        proc.wait()
        last = next((line for line in reversed(out_lines) if line.startswith("[switch]")), "")
        return proc.returncode, last

    def is_ready(self) -> bool:
        """Файл готовности есть (или путь не задан). Его создаёт setup.sh после ответа ComfyUI (SPEC 8.1)."""
        return self.ready_flag is None or self.ready_flag.exists()

    def comfy_alive(self) -> bool:
        """Файл «ComfyUI отвечает» есть (Правило A): setup.sh создал его на первом ответе 200. Без пути — false."""
        return self.comfy_flag is not None and self.comfy_flag.exists()

    def comfy_state(self) -> str:
        """Состояние ComfyUI по файлам: alive (есть файл «отвечает»), dead (есть файл «умер»), иначе starting.
        Проверка alive идёт первой: отвечающий ComfyUI не может считаться мёртвым даже при старом файле смерти."""
        if self.comfy_alive():
            return "alive"
        if self.comfy_dead_flag is not None and self.comfy_dead_flag.exists():
            return "dead"
        return "starting"

    def failure_reason(self) -> str:
        """Причина, по которой воркер не готов и сервер ждёт (fix 2): «weights_failed» или пусто.
        Пусто, если готовность уже есть или файла причины нет (обычная загрузка, ожидание ComfyUI)."""
        if self.failed_flag is None or self.is_ready():
            return ""
        return WEIGHTS_FAILED_REASON if self.failed_flag.exists() else ""

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    def _default_shutdown(self) -> None:
        """По умолчанию: останавливает HTTP-сервер, процесс воркера завершается."""
        threading.Thread(target=self.httpd.shutdown, name="idle-shutdown", daemon=True).start()

    def _attach_logs(self) -> None:
        """Буфер получает записи логгера «Generate.worker» (и его потомков); уровень из GEN_LOG_LEVEL.
        Строки ComfyUI идут в буфер напрямую (propagate=False): их уже выводит tee в контейнерный лог."""
        worker_log = logging.getLogger("Generate.worker")
        worker_log.setLevel(getattr(logging, self.log_level))
        if not self._log_attached:
            worker_log.addHandler(self._log_handler)
            comfy_log = logging.getLogger(COMFY_LOG_LOGGER)
            comfy_log.addHandler(self._log_handler)
            comfy_log.propagate = False
            self._log_attached = True

    def _detach_logs(self) -> None:
        if self._log_attached:
            logging.getLogger("Generate.worker").removeHandler(self._log_handler)
            comfy_log = logging.getLogger(COMFY_LOG_LOGGER)
            comfy_log.removeHandler(self._log_handler)
            comfy_log.propagate = True
            self._log_attached = False

    def _start_workers(self) -> None:
        self._attach_logs()
        log.info("Воркер запущен: уровень логов %s, буфер логов без ограничения числа строк.",
                 self.log_level)
        self.manager.start()
        self.deadman.start()
        self.telemetry.start()  # первый снимок «запуск воркера» ставится в очередь здесь
        if self.comfy_reader is not None:
            self.comfy_reader.start()
        if self.bootstrap_reader is not None:
            self.bootstrap_reader.start()
        if self.template_reader is not None:
            self.template_reader.start()
        else:
            self.logbuf.add(TEMPLATE_COMFY_NOT_SET)  # B1: одна строка при старте, если путь не задан

    def serve_forever(self) -> None:
        self._start_workers()
        log.info("Воркер слушает порт %d.", self.port)
        try:
            self.httpd.serve_forever()
        finally:
            self.close()

    def start_background(self) -> threading.Thread:
        self._start_workers()
        self._serve_thread = threading.Thread(target=self.httpd.serve_forever,
                                              name="worker-http", daemon=True)
        self._serve_thread.start()
        return self._serve_thread

    def close(self) -> None:
        log.info("Воркер останавливается.")
        self.deadman.stop()
        self.manager.stop()
        self.telemetry.stop()
        if self.comfy_reader is not None:
            self.comfy_reader.stop()
        if self.bootstrap_reader is not None:
            self.bootstrap_reader.stop()
        if self.template_reader is not None:
            self.template_reader.stop()
        if self._serve_thread is not None:
            self.httpd.shutdown()
            self._serve_thread.join(timeout=5)
            self._serve_thread = None
        self.httpd.server_close()
        self._detach_logs()
        self.logbuf.close()


def _load_json_file(path: Optional[str], what: str) -> dict:
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Не удалось прочитать {what} из файла «{path}»: {type(exc).__name__}.") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{what.capitalize()} в файле «{path}» должен быть JSON-объектом.")
    return data


def main() -> int:
    build = os.environ.get(BUILD_ENV, "")
    # первая строка вывода контейнера: по ней видно, какой коммит собран в образе
    print(build_line(build), flush=True)
    level, level_ok = read_log_level(os.environ.get(LOG_LEVEL_ENV))
    configure_logging(level)
    if not level_ok:
        # значение не печатаем; на карте лучше продолжить с INFO, чем потерять оплаченный запуск
        log.warning("Значение %s не распознано (допустимо INFO или DEBUG): используется INFO.",
                    LOG_LEVEL_ENV)
    token = os.environ.get("WORKER_TOKEN", "")
    if not token:
        log.error("Не задана переменная окружения WORKER_TOKEN, запуск невозможен.")
        return 2
    try:
        port = int(os.environ.get("WORKER_HTTP_PORT", DEFAULT_PORT))
        idle_min = float(os.environ.get("WORKER_IDLE_TIMEOUT_MIN", DEFAULT_IDLE_TIMEOUT_MIN))
        workflow = _load_json_file(os.environ.get("WORKER_WORKFLOW_PATH"), "workflow")
        bindings = _load_json_file(os.environ.get("WORKER_BINDINGS_PATH"), "привязки")
    except ValueError as exc:
        log.error("Некорректная настройка воркера: %s", exc)
        return 2
    # ComfyUI на порту 18188 (COMFYUI_ARGS в env карты, SPEC 8.5)
    comfy = ComfyClient(os.environ.get("COMFY_URL", "http://127.0.0.1:18188"))
    app = WorkerApp(token, comfy, port=port, idle_timeout_seconds=idle_min * 60.0,
                    workflow=workflow, bindings=bindings,
                    output_dir=os.environ.get("COMFY_OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
                    log_level=level, build_id=build,
                    # COMFY_LOG_PATH больше не читается: путь лога ComfyUI шаблона задаёт COMFY_TEMPLATE_LOG_PATH
                    template_log_path=os.environ.get(TEMPLATE_COMFY_LOG_ENV, "") or None,
                    # пустое значение не отключает проверку: иначе /health отдал бы ok=true до готовности
                    ready_flag=os.environ.get(READY_FLAG_ENV) or DEFAULT_READY_FLAG,
                    comfy_flag=os.environ.get(COMFY_FLAG_ENV) or DEFAULT_COMFY_FLAG,
                    comfy_dead_flag=os.environ.get(COMFY_DEAD_FLAG_ENV) or DEFAULT_COMFY_DEAD_FLAG,
                    bootstrap_log_path=os.environ.get(BOOTSTRAP_LOG_ENV) or DEFAULT_BOOTSTRAP_LOG,
                    log_dir=worker_log_dir())
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        log.info("Воркер остановлен вручную.")
    finally:
        comfy.close()
    log.info("Воркер завершил работу.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
