from __future__ import annotations

OUT_OF_MEMORY_TEXT = "out of memory"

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

log = logging.getLogger("Generate.orchestrator")

MAX_ATTEMPTS = 3          # попыток рендера одного клипа
# Пилот ComfyUI (pilot-comfyui.yml): проверка инфраструктуры Vast без воркера (Generate/PILOT_REPORT.md).
PILOT_HTTP_PORT = 18188   # порт ComfyUI внутри карты пилота; внешний порт выдаёт Vast
# команды старта по умолчанию нет. Стоковый путь образа на Vast не работает (SPEC 8.5). Пилот запускает ComfyUI через onstart: pilot_start.sh из коммита (cli.pilot_onstart_cmd); onstart уходит только при непустом --pilot-start-cmd
PILOT_PROBE_PATH = "/system_stats"   # эндпоинт ComfyUI для проверки готовности
PILOT_AUTH_CODES = frozenset({401, 403})  # ComfyUI отвечает, но просит токен: отдельный результат auth_required
PILOT_PROBE_TIMEOUT_SEC = 5.0
PILOT_TUNNEL_READY_SEC = 30.0  # ожидание локального порта SSH-туннеля к ComfyUI карты (пилот, SPEC 8.5)
PILOT_NOT_FOUND_LIMIT = 3  # подряд ответов «экземпляр не найден» (VastInstanceNotFound), после которых пилот завершается
MAX_NET_FAILS = 6         # подряд сбоев связи с воркером до снятия карты
EXIT_OK = 0
EXIT_PARTIAL = 3
LOGS_TIMEOUT_SEC = 10.0   # таймаут GET /logs (периодический и перед уничтожением карты), SPEC 8.4
# общий бюджет времени на логи перед уничтожением карты (fix 2): одна попытка и повторы в его пределах
LOG_BUDGET_BEFORE_DESTROY_SEC = 20.0
# пауза между повторами логов Vast в бюджете перед уничтожением: не длиннее остатка бюджета (fix 2)
LOG_RETRY_PAUSE_BEFORE_DESTROY_SEC = 5.0
LOG_PULL_INTERVAL_SEC = 60.0  # периодическая выгрузка логов готовой карты: не чаще раза в минуту
LOG_LEVELS = ("INFO", "DEBUG")
PROBE_TIMEOUT_SEC = 5.0      # таймаут проверки готовности и heartbeat (SPEC 8.2, 8.3 а)
# сколько ждать поток записи heartbeat при остановке запуска (исправление H1)
HEARTBEAT_JOIN_TIMEOUT_SEC = 5.0
WAIT_LOG_INTERVAL_SEC = 30.0  # строка состояния ожидания воркера на карту: не чаще раза в 30 с
VAST_SILENCE_INTERVAL_SEC = 10.0  # логи Vast у карты без ответа /health: одна попытка не чаще раза в 10 с
COMFY_ANSWER_LIMIT_SEC = 300.0  # Правило A: ComfyUI на карте не ответил за 5 мин от аренды → карта снимается
# буфер задач на карту: 1 выполняющаяся и до MAX_CARD_QUEUE_DEPTH-1 в очереди воркера (стриминговая очередь, Part 1A)
MAX_CARD_QUEUE_DEPTH = 4
# опрос статусов задач карты (GET /task/{id}); Vast и heartbeat идут по poll_interval (10 с), задачи — чаще
TASK_POLL_INTERVAL_SEC = 1.0
SSH_DIAG_INTERVAL_SEC = 30.0  # SSH-диагностика карт, не готовых к приёму задач: тик не чаще раза в 30 с
CARD_WARN_REPEAT_SEC = 30.0  # повтор одного предупреждения карты в консоли: не чаще раза в 30 с (_warn_card)
SSH_DIAG_TIMEOUT_SEC = 20  # таймаут одной SSH-проверки
SSH_DIAG_BASE_COMMANDS = ("ping", "worker_health", "bootstrap_tail")  # каждый тик
SSH_DIAG_EXTRA_COMMANDS = ("workspace_list", "processes", "listening", "gpu")  # каждый пятый тик
SSH_DIAG_EVERY_TICK_LAST = ("comfy_health",)  # каждый тик, последним в блоке (порядок блоков как раньше)
SSH_DIAG_EXTRA_EVERY = 5  # каждый пятый тик выполняются и дополнительные проверки
# Аргументы ComfyUI воркера (SPEC 8.5). Порт 18188 — порт ComfyUI в карте; наружу карта публикует только 8000.
COMFYUI_ARGS = "--disable-auto-launch --disable-xformers --port 18188 --enable-cors-header"
# PORTAL_CONFIG пилотного env (оставлено намеренно). Стоковый путь образа через /etc/portal.yaml на Vast не работает; label строго ComfyUI, его проверяет exit_portal.sh образа.
PILOT_PORTAL_CONFIG = "localhost:18188:18188:/:ComfyUI"
BID_MARGIN_DEFAULT = 0.03  # надбавка к ставке bid по умолчанию; то же значение, что bid_margin в config.default.yaml

# Фильтр стабильности предложений (этап 9е-2; как PARSE_RANK в vast_stable_run.sh).
STABLE_WINDOW = 15            # последние N проб min_bid на один ключ (offer_id, machine_id)
STABLE_MIN_SAMPLES = 5        # меньше проб: предложение не допускается
STABLE_MIN_PRICE_DEFAULT = 0.35
STABLE_MAX_SPREAD_DEFAULT = 0.05



def _is_out_of_memory(text: str) -> bool:
    return OUT_OF_MEMORY_TEXT in text.lower()


# Маркеры ошибки в тексте статуса Vast (SPEC 8.2, неудачный старт), одна константа.
# «failed to create», «OCI runtime», «CDI», «shim» основаны на наблюдаемой ошибке (карта 55771098,
# хост 362355, 13.10.2026): «failed to create task … failed to create shim task: OCI runtime create
# failed: … failed to inject CDI devices: unresolvable CDI devices … gpu=2: unknown».
# «failed to», «unresolvable», «error» — общие слова ошибки. Сравнение без учёта регистра и по подстроке.
# Текст «Preparing GPUs...» и подобный прогресс маркеров не содержит и карту не снимает.
START_FAILURE_MARKERS = ("failed to", "unresolvable", "error", "failed to create", "OCI runtime", "CDI", "shim")
# Статусы Vast, которые после начала старта (loading или created) означают неудачный старт (SPEC 8.2)
STOPPED_AFTER_START_STATUSES = ("offline", "exited")
START_FAILURE_REASON = "старт карты не удался"
# снятие карты при перебитии ставки (9е-3): Vast остановил прерываемую карту; машина и bad_hosts.txt не трогаются
OUTBID_REASON = "ставка bid перебита, Vast остановил карту"
# Сборка воркера (SPEC 8.4): номер коммита, 7-64 символа 0-9 и a-f
WORKER_BUILD_RE = re.compile(r"[0-9a-f]{7,64}")
WORKER_ARCHIVE_URL = "https://codeload.github.com/SOTONATORE/Download/tar.gz/{sha}"
WORKER_SRC_DIR = "/opt/worker/src"
WORKER_BOOTSTRAP_LOG = "/opt/worker/bootstrap.log"
# Логи контейнера карты через Vast (request_logs, SPEC 8.4): строк запрашивается, и сколько сохраняется
# из большого файла (первые HEAD и последние TAIL строк, между ними строка-пометка с числом пропущенных).
VAST_LOGS_TAIL_LINES = 2000
VAST_LOG_HEAD_LINES = 200
VAST_LOG_TAIL_LINES = 2000
VAST_LOGS_FILE = "vast_logs.txt"
# пауза между попытками логов Vast идёт кусками не длиннее этого; между кусками пишется heartbeat (F2)
VAST_LOGS_PAUSE_SLICE_SEC = 10.0
SSH_DIAG_FILE = "ssh_diag.log"  # SSH-диагностика карты, дописывается по тикам (в артефакте запуска)

# Сколько ответов опроса подряд с «экземпляр не найден» (VastInstanceNotFound) терпим, прежде чем снять
# карту (SPEC 8.3). Это число подряд идущих ответов опроса, не секунды; любой успешный ответ обнуляет счётчик.
NOT_FOUND_LIMIT = 10
SWITCH_TIMEOUT_SEC = 900.0  # переключение модели на карте: дольше — карта снимается (STEP 7, блок B2)
SWITCH_RETRY_DELAYS = (15.0, 30.0, 60.0)  # задержки повтора переключения при HTTP 409 (с)
NOT_FOUND_REASON = "экземпляр не найден в Vast"

# Шаблоны маскирования текста с карты живут в core/log_setup.py (mask_remote_text): один список на журнал и на _mask_remote.


class _WorkerNetError(Exception):
    """Сбой связи с воркером (без деталей: они могут содержать заголовки)."""


class _WorkerHttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


class _LogCursorError(Exception):
    """Ответ GET /logs без корректного заголовка X-Log-Next: курсор неизвестен, строки не печатаются."""


@dataclass
class RunSummary:
    total_needed: int = 0      # сколько клипов нужно было сделать в этом запуске
    completed: int = 0
    failed: int = 0
    pending: int = 0
    skipped_done: int = 0      # уже лежали в Release
    spent_usd: float = 0.0
    exit_code: int = EXIT_OK
    deadline_reached: bool = False
    budget_exceeded: bool = False
    cleanup_ok: bool = True
    cards_rented: int = 0
    destroyed_cards: int = 0   # карты, уничтоженные в этом запуске (по ходу и при уборке)
    avg_render_sec: float = 0.0  # среднее время клипа от отправки до выгрузки, с (не время рендера)
    fallback_photos: list = field(default_factory=list)  # клипы I2V, оставшиеся на фото (fallback_photo)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Task:
    num: int
    id: str
    started: float
    running_since: Optional[float] = None  # момент, когда воркер сообщил «running» (таймаут рендера)
    state: str = "queued"                  # queued: в очереди воркера; running: рендерится на карте


@dataclass
class _CardSlot:
    index: int
    generation: int
    instance_id: int
    machine_id: int
    price: float
    created: float
    state: str = "booting"     # booting -> ready
    url: str = ""
    contacted: bool = False    # воркер хотя бы раз ответил
    net_fail: int = 0
    vast_status: str = ""      # последнее состояние Vast, для строк о переходах (не на каждый опрос)
    tasks: list = field(default_factory=list)  # буфер задач карты: 1 выполняющаяся и до MAX_CARD_QUEUE_DEPTH-1 в очереди воркера
    task: InitVar[Optional[_Task]] = None      # совместимость: _CardSlot(..., task=...) кладёт задачу в буфер; свойство task — ниже
    last_vast_poll: float = -1e9               # время последнего запроса статуса Vast по карте (throttle, см. _step_slot)
    log_next: Optional[int] = None    # курсор логов: номер последней строки, полученной с карты
    log_pulled: Optional[float] = None  # время последней попытки периодической выгрузки
    offer_id: int = 0                 # предложение, по которому арендована карта (для исключения)
    saw_loading: bool = False         # Vast хотя бы раз показал «loading»: старт начался (SPEC 8.2)
    vram_free: int = 0                # свободная видеопамять (байты) из /health при готовности; для строки об out of memory
    saw_created: bool = False         # Vast показал «created»: старт начался (SPEC 8.2)
    bid_requested: bool = False       # карта арендована как прерываемая (ставка bid, SPEC 8.2)
    dph_search: float = 0.0           # dph_total из поиска: запасная цена, если bid не подтверждён
    mode_mismatch: bool = False       # Vast не подтвердил bid (is_bid не True): бюджет по dph_total
    not_found: int = 0                # подряд идущих ответов «экземпляр не найден» (NOT_FOUND_LIMIT, SPEC 8.3)
    cost_checked: bool = False        # цена по ответу Vast уже учтена или признана недоступной (SPEC 8.2)
    disk_checked: bool = False        # размер диска карты после аренды уже проверен (одна строка на карту)
    monitor: Optional[object] = None  # монитор загрузки весов (core/weights_log.py), создаётся по требованию
    ready_at: float = 0.0             # момент перехода в ready (срок принятия первой задачи, SPEC 8.2)
    accepted: bool = False            # воркер принял хотя бы одну задачу (POST /task)
    ready_wait_since: Optional[float] = None  # с какого момента ждём готовность воркера (SPEC 8.2)
    last_beat: float = -1e9           # время последнего heartbeat-запроса (SPEC 8.3 а)
    last_ok_utc: str = ""              # UTC последнего успешного heartbeat (файл heartbeat)
    weights_reason: Optional[str] = None  # причина из разбора логов весов, ждёт снятия карты
    probe_result: str = ""              # последний результат /health: HTTP-код или тип ошибки (для строки состояния)
    probe_answered: bool = False      # последний /health получил HTTP-ответ (не ошибку связи)
    health_reason: str = ""           # поле reason из последнего /health («weights_failed» или пусто)
    comfy_checked: bool = False       # /health ответил 200 с полем comfy_alive (Правило A)
    comfy_answered: bool = False      # comfy_alive был true: ComfyUI ответил на карте (Правило A); не сбрасывается
    comfy_missing_noted: bool = False  # строка «воркер не отдаёт comfy_alive» уже выведена для карты
    comfy_state: str = ""             # comfy_state из последнего /health: starting, alive или dead (Part 4)
    comfy_dead_noted: bool = False    # строка «ComfyUI процесс умер» уже выведена для карты (Part 4)
    vast_logs_refused: bool = False   # request_logs вернул 403: повторов логов Vast по карте нет (Правило B)
    weights_wait_since: Optional[float] = None  # воркер отвечает, строк весов нет: с какого момента ждём весы
    wait_log_at: float = -1e9         # время последней строки состояния ожидания (не чаще WAIT_LOG_INTERVAL_SEC)
    ready_announced: bool = False     # строка «карта N: воркер готов» уже выведена (одна на карту)
    vast_silence_at: Optional[float] = None  # время последней периодической попытки логов Vast (молчание)
    vast_silence_busy: bool = False   # попытка логов Vast идёт сейчас (повторный вход пропускается)
    vast_logs_url: Optional[str] = None  # result_url после PUT request_logs; только в памяти, не логируется и не пишется
    vast_logs_phase: str = "idle"     # "idle": нужен запрос; "pending": запрошено, загрузка на следующем тике
    ssh_host: Optional[str] = None    # адрес SSH из JSON экземпляра Vast; только в памяти, нигде не пишется и не логируется
    ssh_port: Optional[int] = None    # порт SSH; только в памяти, как ssh_host; сбрасывается при снятии карты
    ssh_diag_at: Optional[float] = None  # время последнего тика SSH-диагностики; None: тиков ещё не было
    ext_values: tuple = ()            # внешние адреса карты (публичный IP, HostPort); только в памяти, маска ssh_diag.log
    ssh_diag_tick: int = 0            # число выполненных тиков SSH-диагностики
    role: str = "video"               # роль карты: video или photo (STEP 7, блок B2)
    profile: str = ""                 # профиль, на котором карта работает сейчас
    switch_role: str = ""             # роль, в которую карта переключается (состояние switching)
    switch_since: float = 0.0         # момент отправки POST /profile
    pending_acks: int = 0             # число фоновых скачиваний/ack, ещё не завершённых для этой карты
    switch_retry_count: int = 0       # число выполненных повторов переключения после 409
    switch_retry_at: float = 0.0      # время следующей попытки переключения (0 — повтор не запланирован)
    switch_retry_target: str = ""     # целевая роль для отложенного повтора переключения

    @property
    def started(self) -> bool:
        """Старт карты начался: Vast показал «loading» или «created» (SPEC 8.2)."""
        return self.saw_loading or self.saw_created

    def __post_init__(self, task: Optional[_Task]) -> None:
        # совместимость: задача из аргумента конструктора попадает в буфер, если буфер пуст
        if task is not None and not self.tasks:
            self.tasks = [task]


def _slot_task_get(self) -> Optional[_Task]:
    """Текущая задача карты: выполняющаяся, иначе первая в буфере (прежнее поле task)."""
    return next((t for t in self.tasks if t.state == "running"), self.tasks[0] if self.tasks else None)


def _slot_task_set(self, value: Optional[_Task]) -> None:
    """Прямое присваивание slot.task: None очищает буфер, задача становится единственной в буфере."""
    if value is None:
        self.tasks.clear()
    else:
        self.tasks = [value]


# Свойство task добавляется после создания класса: объявленное в теле класса оно совпадало бы с InitVar,
# и dataclass взял бы объект свойства как значение по умолчанию аргумента task.
_CardSlot.task = property(_slot_task_get, _slot_task_set)


def _has_start_marker(text: str) -> bool:
    """Есть ли в тексте статуса маркер ошибки рантайма (без учёта регистра, по подстроке)."""
    low = text.lower()
    return any(marker.lower() in low for marker in START_FAILURE_MARKERS)


def _one_line(text: str) -> str:
    """Текст в одну строку: пробельные символы сворачиваются, длина не ограничивается."""
    return " ".join(text.split())


def limit_log_lines(text: str, head: int = VAST_LOG_HEAD_LINES, tail: int = VAST_LOG_TAIL_LINES) -> str:
    """Если строк больше head + tail: первые head строк, пометка с числом пропущенных и последние tail строк.

    Меньший или равный по объёму текст возвращается без изменений. Пометка не содержит данных с карты.
    """
    lines = text.splitlines()
    if len(lines) <= head + tail:
        return text
    dropped = len(lines) - head - tail
    marker = f"[пропущено строк в середине: {dropped}]"
    return "\n".join(lines[:head] + [marker] + lines[-tail:]) + "\n"



def _card_name(slot, *, cap: bool = False) -> str:
    """Имя карты в логах (SPEC 8.2): «карта <слот> поколение <поколение>», номер экземпляра Vast в скобках."""
    name = f"карта {slot.index} поколение {slot.generation} (экземпляр {slot.instance_id})"
    return name[:1].upper() + name[1:] if cap else name


def _utc_now() -> str:
    """Текущее время UTC, ISO 8601 с суффиксом Z (для файла heartbeat)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Артефакт запуска и выдача служебных файлов (SPEC 9.1, 9.4, 10.4, этап 6c)
ARTIFACT_SAVE_LIMIT_SEC = 60.0      # SPEC 8.3 (в), шаг 1: сохранение логов и JSON до уничтожения карт
REPORT_FILENAME = "summary.md"
FILES_LIST_NAME = "FILES.txt"
LOG_BUNDLE_NAME = "run-logs.zip"
MISSING_FILENAME = "missing.txt"
DISTRIBUTION_FILENAME = "distribution.json"  # STEP 3b: распределение видео/фото
OPTIMIZED_SRT_FILENAME = "final_optimized.srt"
SERVICE_DIR = "service"


# STEP 3b: схема ответа Gemini для оценки video_value (список объектов {"id", "video_value"}).
VALUE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "video_value": {"type": "integer"}},
        "required": ["id", "video_value"],
    },
}



class ReleaseStartError(gp.GeminiInputError):
    """Служебный релиз не открыт или файл запуска не загружен: остановка до трат, код 2 (SPEC 9.1, E1)."""


_SCAN_CHUNK = 1 << 20


def _file_has_any(path: Path, needles) -> bool:
    """Есть ли в файле хотя бы одна из строк needles. Файл читается кусками (SPEC 10.3), не целиком."""
    keep = max(len(n) for n in needles) - 1  # хвост предыдущего куска: строка могла разорваться на границе
    tail = ""
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        while True:
            chunk = fh.read(_SCAN_CHUNK)
            if not chunk:
                return False
            window = tail + chunk
            if any(n in window for n in needles):
                return True
            tail = window[-keep:] if keep > 0 else ""

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
