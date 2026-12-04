"""Оркестратор генерации клипов (этап 8, часть 2; SPEC 3, 4, 8.2, 8.3, 9, 0.1, 0.2, 0.5).

Конвейер: missing.txt -> проверка Release -> промпты Gemini -> аренда карт Vast.ai ->
рендер на воркерах -> немедленная выдача в Release -> уничтожение карт.

Только стандартная библиотека + httpx. Все сообщения на русском (SPEC 0.5).
Секреты (токен воркера, ключи API) не попадают в логи, repr и тексты ошибок (SPEC 0.1).
Время и пауза внедряются (clock/sleep), поэтому модуль детерминирован в тестах.

Протокол воркера (HTTP, порт 8000, заголовок X-Worker-Token):
  POST /task          {num, prompt, num_frames, seed} -> {"task_id": ...}  (допустим и {"id": ...})
  GET  /task/{id}     -> {"state"|"status": "queued|running|done|error|failed", "error": ...}
  GET  /file/{id}     -> байты mp4
  POST /ack/{id}      воркер удаляет клип со своего диска
"""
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

try:  # пакетный и «плоский» импорт (как в остальных модулях core)
    from . import gemini_orchestrator as go
    from . import gemini_prompts as gp
    from . import weights_log as wl
    from .budget import BudgetError, BudgetTracker
    from .log_setup import (_MASK, CONSOLE_SKIP_EXTRA, INTERNAL_PORTS, KEY_EVENT_EXTRA, mask_external,
                            mask_fetched_text, mask_remote_text, secret_mask_values, set_known_secrets)
    from .log_setup import WORKER_LOG_EXTRA, print_worker_group  # строки карты: файл с префиксом, консоль группой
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
    from log_setup import WORKER_LOG_EXTRA, print_worker_group  # type: ignore  # строки карты: файл с префиксом, консоль группой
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


def _mapped_port(info: InstanceInfo, port: int) -> Optional[int]:
    """Внешний порт Vast, проброшенный на внутренний port (поле ports экземпляра); None, если проброса нет."""
    ports = info.raw.get("ports")
    if isinstance(ports, str):
        try:
            ports = json.loads(ports)
        except ValueError:
            return None
    if not isinstance(ports, dict):
        return None
    mapped = ports.get(f"{port}/tcp")
    if isinstance(mapped, list) and mapped and isinstance(mapped[0], dict):
        try:
            return int(mapped[0].get("HostPort"))
        except (TypeError, ValueError):
            return None
    return None


def _pilot_verdict(code: Optional[int]) -> Optional[str]:
    """Вердикт пробы GET /system_stats: ok (200), auth_required (401/403), None — ждём дальше."""
    if code == 200:
        return "ok"
    if code in PILOT_AUTH_CODES:
        return "auth_required"
    return None


PILOT_CHAIN_MAX_LINKS = 10  # предел обхода цепочки исключений (включая сам exc)


def _pilot_chain(exc: BaseException) -> list[BaseException]:
    """Звенья цепочки исключения: сам exc, затем __cause__ и __context__ каждого звена (в ширину).

    Обход останавливается на None и уже посещённом звене (учёт по id, цикл не зациклится), не длиннее
    PILOT_CHAIN_MAX_LINKS звеньев. Оба вида связи нужны: при «raise X from Y» есть __cause__, при raise
    внутри except — только __context__.
    """
    links: list[BaseException] = []
    visited: set[int] = set()
    queue: deque[Optional[BaseException]] = deque([exc])
    while queue and len(links) < PILOT_CHAIN_MAX_LINKS:
        cur = queue.popleft()
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        links.append(cur)
        queue.append(cur.__cause__)
        queue.append(cur.__context__)
    return links


def _pilot_is_refused_link(link: BaseException) -> bool:
    """Звено означает отказ соединения: ConnectionRefusedError, OSError с ECONNREFUSED, либо обёртка
    ConnectError с фиксированной фразой «Connection refused» (без адреса: строка только сравнивается)."""
    if isinstance(link, ConnectionRefusedError):
        return True
    if isinstance(link, OSError) and link.errno == errno.ECONNREFUSED:
        return True
    return type(link).__name__ == "ConnectError" and "connection refused" in str(link).lower()


def _pilot_error_class(exc: BaseException) -> str:
    """Класс ошибки HTTP-пробы пилота: connect_timeout (любой таймаут httpx), connect_refused (отказ
    соединения в цепочке, см. _pilot_chain), иначе unknown. Текст исключения не логируется и не возвращается:
    он может содержать адрес."""
    if isinstance(exc, httpx.TimeoutException):
        return "connect_timeout"
    if any(_pilot_is_refused_link(link) for link in _pilot_chain(exc)):
        return "connect_refused"
    return "unknown"


def _valid_worker_build(value) -> bool:
    return isinstance(value, str) and WORKER_BUILD_RE.fullmatch(value) is not None


def _switch_target(role: str, video_len: int, photo_len: int, photo_on: bool):
    """Чистая функция: в какую роль переключить простаивающую карту, или None (STEP 7, блок B2, O5).

    Переключение только когда очередь своей роли пуста, а очередь другой роли не пуста и фото включено.
    """
    if not photo_on:
        return None
    own_len = photo_len if role == "photo" else video_len
    other_len = video_len if role == "photo" else photo_len
    if own_len == 0 and other_len > 0:
        return "video" if role == "photo" else "photo"
    return None


def _worker_onstart(worker_build: str) -> str:
    """Команда onstart карты воркера (SPEC 8.1, вариант A).

    Номер коммита проверяется до сборки текста. Архив коммита скачивается с codeload.github.com во временный
    файл и распаковывается в WORKER_SRC_DIR без верхней папки (Generate окажется в WORKER_SRC_DIR/Generate).
    bootstrap.sh запускается в фоне, вывод дописывается в WORKER_BOOTSTRAP_LOG. REPO_DIR передаётся явно,
    чтобы bootstrap не скачивал тот же архив второй раз. Папка /opt/worker создаётся первой командой (mkdir),
    затем лог создаётся в начале (touch), и каждый шаг
    (mkdir, curl, tar, запуск bootstrap) пишет в него свой код возврата. В лог попадает только номер
    коммита, URL архива не пишется. В тексте команды нет токенов и секретов: они приходят в окружении
    карты (WORKER_TOKEN, HF_TOKEN).
    """
    if not _valid_worker_build(worker_build):
        raise gp.GeminiInputError("Номер сборки воркера (--worker-build) должен быть из 7-64 символов 0-9 и a-f.")
    url = WORKER_ARCHIVE_URL.format(sha=worker_build)
    src = WORKER_SRC_DIR
    log = WORKER_BOOTSTRAP_LOG
    tgz = "/tmp/worker-src.tar.gz"
    # Шаги идут по порядку; при сбое rc не равен 0, следующие шаги пропускаются, а в лог пишется итог.
    # Строки шагов [onstart] идут и в файл лога, и в stdout карты (tee -a): если Vast сохраняет вывод контейнера,
    # они попадают в request_logs. Строки шагов не содержат URL архива и секретов; вывод bootstrap.sh идёт в файл.
    return (f"mkdir -p /opt/worker; touch {log}; rc=$?; "
            f"echo '[onstart] старт, сборка {worker_build}' | tee -a {log}; "
            f"if [ $rc -eq 0 ]; then mkdir -p {src}; rc=$?; echo \"[onstart] шаг mkdir: код $rc\" | tee -a {log}; fi; "
            f"if [ $rc -eq 0 ]; then curl -fsSL --retry 3 -o {tgz} {url} 2>> {log}; rc=$?; "
            f"echo \"[onstart] шаг curl: код $rc\" | tee -a {log}; fi; "
            f"if [ $rc -eq 0 ]; then tar -xzf {tgz} --strip-components=1 -C {src} 2>> {log}; rc=$?; "
            f"echo \"[onstart] шаг tar: код $rc\" | tee -a {log}; fi; "
            f"rm -f {tgz}; "
            f"if [ $rc -eq 0 ]; then (REPO_DIR={src}/Generate nohup bash {src}/Generate/worker/bootstrap.sh "
            f">> {log} 2>&1 &); rc=$?; echo \"[onstart] шаг запуск bootstrap (в фоне): код $rc\" | tee -a {log}; fi; "
            f"echo \"[onstart] итог: код $rc\" | tee -a {log}; exit $rc")


def _port_keys_text(info: InstanceInfo) -> str:
    """Имена ключей поля ports для лога. Значения (HostPort и пр.) не выводятся."""
    ports = info.raw.get("ports")
    if isinstance(ports, str):
        try:
            ports = json.loads(ports)
        except ValueError:
            return "поле ports не разобрано"
    if not isinstance(ports, dict):
        return "поля ports нет"
    keys = sorted(str(k) for k in ports)
    return ", ".join(keys) if keys else "пусто"


def _ports_mapping(raw: dict) -> Optional[dict]:
    """Поле ports экземпляра как словарь; None, если поля нет или оно не разобралось."""
    ports = raw.get("ports")
    if isinstance(ports, str):
        try:
            ports = json.loads(ports)
        except ValueError:
            return None
    return ports if isinstance(ports, dict) else None


def _internal_ports_view(raw: dict) -> Optional[dict]:
    """Поле ports для instance.json: только внутренние порты 8000 и 18188, значения заменены на «***».

    Ключи в виде Vast (8000/tcp, 18188/tcp); отсутствующие не добавляются. None, если поля ports нет.
    """
    ports = _ports_mapping(raw)
    if ports is None:
        return None
    return {f"{port}/tcp": _MASK for port in sorted(INTERNAL_PORTS) if f"{port}/tcp" in ports}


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


class RunArtifact:
    """Артефакт запуска (SPEC 10.4): run/, cards/, service/, FILES.txt.

    Строки пишутся на диск по мере поступления (без накопления в памяти); каждая строка
    маскируется до записи (SPEC 0.1). Файлы открываются на дозапись, поэтому данные не теряются
    при падении процесса.
    """

    def __init__(self, root, mask: Callable[[str], str]) -> None:
        self.root = Path(root)
        self._mask = mask
        # адреса карт (IP и IP:порт), известные оркестратору; файл, где адрес остался, в архив не идёт (этап 9а)
        self._addresses: set = set()
        for sub in ("run", "cards", SERVICE_DIR):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def add_address(self, value: str) -> None:
        """Запоминает адрес карты (этап 9а). Текст, который пишется после этого, маскируется оркестратором;
        файл, записанный раньше с адресом внутри, исключается из run-logs.zip (make_bundle)."""
        if value:
            self._addresses.add(str(value))

    def _append(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(self._mask(text) + "\n")

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self._mask(text), encoding="utf-8", newline="\n")

    def card_dir(self, slot) -> Path:
        return self.root / "cards" / f"slot{slot.index}_generation{slot.generation}"

    def card_line(self, slot, line: str) -> None:
        self._append(self.card_dir(slot) / "worker_log.txt", line)

    def card_status(self, slot, text: str) -> None:
        self._append(self.card_dir(slot) / "status.txt", f"{_utc_now()} {text}")

    def card_vast_logs(self, slot, text: str) -> None:
        """Логи контейнера карты, полученные через Vast (отдельный файл рядом с worker_log.txt)."""
        self._write(self.card_dir(slot) / VAST_LOGS_FILE, text)

    def card_onstart_log(self, slot, text: str) -> None:
        """onstart.log карты пилота (копия с карты через SSH) рядом с остальными файлами карты."""
        self._write(self.card_dir(slot) / "onstart.log", text)

    def card_ssh_diag(self, slot, text: str) -> None:
        """Блок SSH-диагностики одного тика; дописывается в конец файла (маска на каждой строке, как у журнала карты)."""
        self._append(self.card_dir(slot) / SSH_DIAG_FILE, text)

    def card_meta(self, slot, data: dict) -> None:
        self._write(self.card_dir(slot) / "meta.json", json.dumps(data, ensure_ascii=False, indent=2))

    def card_instance(self, slot, raw: dict) -> None:
        # единственный писатель instance.json: поля адреса, ssh и env удаляются до записи (этап 9а);
        # поле ports сохраняется только с внутренними портами 8000 и 18188, значения «***» (SPEC 0.1)
        data = remove_instance_fields(raw)
        view = _internal_ports_view(raw)
        if view is not None:
            data["ports"] = view
        self._write(self.card_dir(slot) / "instance.json",
                    json.dumps(data, ensure_ascii=False, indent=2, default=str))

    def service_copy(self, src: str, name: str) -> None:
        shutil.copyfile(src, self.root / SERVICE_DIR / name)

    def write_report(self, text: str) -> None:
        self._write(self.root / "run" / REPORT_FILENAME, text)

    def write_files_list(self) -> None:
        # Список строится обходом каталога. Единственный журнал запуска: run/debug.log (пишет cli через
        # core/log_setup.py, SPEC 10.4); run/run.log оркестратор больше не пишет (этап 7б).
        rows = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and p.name != FILES_LIST_NAME:
                rows.append(f"{p.relative_to(self.root).as_posix()}\t{p.stat().st_size}")
        self._write(self.root / FILES_LIST_NAME, "\n".join(rows) + "\n")

    def make_bundle(self, dest: str, *, for_release: bool = False) -> None:
        """Архив каталога. Файл, в котором остался адрес карты, в архив не попадает; одна строка в журнал на файл (этап 9а).

        for_release=True (SPEC 0.1, правило портов): архив для GitHub Release. Диагностика карт (ssh_diag.log,
        vast_logs.txt, worker_log.txt, instance.json) в него не входит; в каталоге артефакта она остаётся.
        """
        needles = sorted(self._addresses, key=len, reverse=True)
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.root.rglob("*")):
                if not p.is_file():
                    continue
                name = p.relative_to(self.root).as_posix()
                if for_release and _is_card_diagnostic(name):
                    continue
                if needles and _file_has_any(p, needles):
                    log.warning("Файл %s не включён в архив: в нём есть адрес карты.", name)
                    continue
                zf.write(p, name)


def _is_card_diagnostic(name: str) -> bool:
    """Файл диагностики карты по пути внутри артефакта: cards/<слот>/<имя из CARD_DIAGNOSTIC_FILES>."""
    parts = name.split("/")
    return len(parts) >= 3 and parts[0] == "cards" and parts[-1] in CARD_DIAGNOSTIC_FILES


def _read_json_dict(path) -> Optional[dict]:
    """Содержимое JSON-файла, если это словарь; при ошибке чтения или формата — None (ошибку даст load_state)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class RunPublisher:
    """Выдача служебных файлов запуска в релизы (SPEC 9.1, 9.4, 9.7; этап 6c, E1-E4).

    Общая логика для оркестратора и для `finalize-release` (F2, без дублирования).
    start(): missing.txt и prompts.json до трат; ошибка -> ReleaseStartError (код 2).
    finish(): отчёт и архив логов -> служебный релиз, prompts.json -> служебный,
    generated_links.txt -> итоговый. Ошибка одного файла: одна строка в лог с именем и причиной,
    файл попадает в failures, остальные файлы всё равно пробуются (E4).
    """

    def __init__(self, uploader, repo: str, tmp_dir: str, *, artifact: Optional[RunArtifact] = None,
                 mask: Optional[Callable[[str], str]] = None) -> None:
        self.up = uploader
        self.repo = repo
        self.tmp = tmp_dir
        self.artifact = artifact
        self._mask = mask or (lambda text: text)
        self.uploaded: list = []
        self.failures: list = []

    def _reason(self, exc: Exception) -> str:
        if isinstance(exc, (gp.GeminiInputError, gp.GeminiRuntimeError)):
            return self._mask(str(exc))
        return type(exc).__name__

    def _copy(self, src: str, name: str) -> str:
        dst = os.path.join(self.tmp, name)
        shutil.copyfile(src, dst)
        if self.artifact is not None:
            self.artifact.service_copy(dst, name)
        return dst

    def start(self, missing_path, prompts_path) -> None:
        """E1: файлы запуска в ФИНАЛ · ГЕНЕРАЦИЯ до любых трат. Первая ошибка останавливает запуск."""
        if os.path.isfile(str(missing_path)):
            dst = self._copy(str(missing_path), MISSING_FILENAME)
            self._required(lambda: self.up.upload_run_file(dst), MISSING_FILENAME)
        if os.path.isfile(str(prompts_path)):
            dst = self._copy(str(prompts_path), PROMPTS_FILENAME)
            self._required(lambda: self.up.upload_service_file(dst), PROMPTS_FILENAME)

    def _required(self, fn: Callable[[], None], name: str) -> None:
        try:
            fn()
        except Exception as exc:
            raise ReleaseStartError(
                f"Не удалось загрузить {name} в ФИНАЛ · ГЕНЕРАЦИЯ: {self._reason(exc)}. "
                "Запуск остановлен до трат.") from None
        self.uploaded.append(name)

    def _soft(self, fn: Callable[[], None], name: str) -> None:
        try:
            fn()
        except Exception as exc:
            self.failures.append(name)
            log.error("Не удалось загрузить %s: %s.", name, self._reason(exc))
            return
        self.uploaded.append(name)

    def finish(self, *, prompts_path=None, report_path=None, bundle_path=None,
               optimized_srt_path=None) -> None:
        """E2, E4: служебные файлы и отчёты в ФИНАЛ · ГЕНЕРАЦИЯ; generated_links.txt там же (стадия 6)."""
        if report_path:
            self._soft(lambda: self.up.upload_run_file(report_path), os.path.basename(report_path))
        if bundle_path:
            self._soft(lambda: self.up.upload_run_file(bundle_path), os.path.basename(bundle_path))
        if optimized_srt_path and os.path.isfile(str(optimized_srt_path)):
            dst = self._copy(str(optimized_srt_path), OPTIMIZED_SRT_FILENAME)
            self._soft(lambda: self.up.upload_run_file(dst), OPTIMIZED_SRT_FILENAME)
        if prompts_path and os.path.isfile(str(prompts_path)):
            dst = self._copy(str(prompts_path), PROMPTS_FILENAME)
            self._soft(lambda: self.up.upload_service_file(dst), PROMPTS_FILENAME)
        if not self.repo:
            log.warning("Репозиторий не задан: generated_links.txt не создан.")
        elif not (getattr(self.up, "done", None) or getattr(self.up, "asset_tags", None)):
            log.info("Нет готовых клипов: generated_links.txt не выкладывается.")  # SPEC 9.4
        else:
            dst = os.path.join(self.tmp, LINKS_FILENAME)
            Path(dst).write_text(self.up.links_text(self.repo), encoding="utf-8", newline="\n")
            self._soft(lambda: self.up.upload_service_file(dst), LINKS_FILENAME)


class Orchestrator:
    """Координатор: промпты, карты Vast, рендер, выдача в Release, уборка."""

    _upload_thread = None     # A2: фоновый поток выгрузки, существует только внутри _work
    _pending_uploads: int = 0  # A2: скачано, но ещё не выгружено в Release
    _uploaded_since_links: int = 0  # A2: выгружено с последнего обновления generated_links.txt
    _total_needed: int = 0  # клипов нужно в этом запуске: знаменатель строк «клип N из M» (задаёт run)
    # превью по умолчанию (без __init__, как в тестах): ничего не делается; только для чтения
    prompts_file = None
    prompts_count: str = "выкл"
    _previews = MappingProxyType({})
    _preview_order: tuple = ()
    i2v_mode: bool = False
    intro_seconds: float = 180.0
    intro_video_percent: float = 70.0
    after_intro_video_percent: float = 10.0
    total_video_percent: Optional[float] = None
    after_half_video_percent: Optional[float] = None
    min_anim_sec: float = 2.5
    i2v_video_cfg = None
    i2v_video_profile: Optional[str] = None
    i2v_timing = None
    srt_path = None
    clock = staticmethod(time.monotonic)  # часы по умолчанию; конструктор подменяет их своими

    def __init__(
        self,
        segments: list,
        missing_path,
        cfg,
        timing_params,
        release_store,
        vast_client,
        gemini_transport,
        prompts_path,
        *,
        max_cards: int = 4,
        budget_limit_usd: float = 2.0,
        job_deadline_min: int = 330,
        silent_host_timeout_min: int = 10,
        worker_idle_timeout_min: int = 2,
        offer_filter: Optional[OfferFilter] = None,
        bid_margin: float = BID_MARGIN_DEFAULT,
        excluded_machines: Optional[frozenset] = None,
        docker_image: str = "",
        disk_gb: int = 100,
        limit_clips: int = 0,
        repo: str = "",
        run_id: str = "",
        profile: str = "",
        filename_template: str = "{num}.mp4",
        clip_name_width: int = 0,
        release_tag: Optional[str] = None,
        release_asset_limit: int = 900,
        gemini_options: Optional[dict] = None,
        http_client: Optional[httpx.Client] = None,
        work_dir=None,
        worker_token: Optional[str] = None,
        seed_base: int = 0,
        poll_interval_sec: float = 10.0,
        max_card_queue_depth: int = MAX_CARD_QUEUE_DEPTH,      # задач на карту: активная и очередь воркера
        task_poll_interval_sec: Optional[float] = None,         # опрос задач карты, с; None = poll_interval_sec
        rent_retry_sec: float = 30.0,
        max_rent_tries: int = 5,
        scan_sec: float = 0.0,
        scan_step_sec: float = 20.0,
        stable_min_price: float = STABLE_MIN_PRICE_DEFAULT,
        stable_max_spread: float = STABLE_MAX_SPREAD_DEFAULT,
        drain_grace_sec: float = 900.0,
        task_timeout_sec: float = 1200.0,
        render_estimate_sec: float = 120.0,
        rent_estimate_sec: float = 1800.0,
        http_timeout_sec: float = 60.0,
        log_level: str = "INFO",
        photo_profile: Optional[str] = None,   # профиль фото (type: image); None: фото не делаются
        segments_all: bool = False,            # список клипов: все сегменты SRT (segments: all в profile.yaml); False — missing.txt
        photo_prompt_cfg=None,                 # настройки промптов для фото
        prompts_file: Optional[str] = None,    # файл промптов для превью (prompts.txt); None = превью не делаются
        prompts_count: str = "выкл",           # переключатель превью: выкл / 1..4 (вариантов на промпт)
        clock: Callable[[], float] = time.monotonic,
        sleep: Optional[Callable[[float], None]] = None,
        stop_event: Optional[threading.Event] = None,
        pilot: bool = False,
        pilot_start_cmd: str = "",
        worker_build: Optional[str] = None,
        speed_check_at_pct: int = 10,
        progress_step_pct: int = 10,
        stall_timeout_min: int = 3,
        stage_max_min: int = 20,
        worker_ready_timeout_min: int = 10,
        task_accept_timeout_min: int = 10,
        heartbeat_interval_sec: int = 10,
        monitor_interval_sec: int = 10,
        min_inet_mbps: float = 800.0,
        heartbeat_path=None,
        artifact_dir=None,
        vast_logs_attempts: int = 5,
        vast_logs_pause_sec: float = 30.0,
        i2v_mode: bool = False,
        intro_seconds: float = 180.0,
        intro_video_percent: float = 70.0,
        after_intro_video_percent: float = 10.0,
        total_video_percent: Optional[float] = None,
        after_half_video_percent: Optional[float] = None,
        min_anim_sec: float = 2.5,
        i2v_video_cfg=None,
        i2v_video_profile: Optional[str] = None,
        i2v_timing=None,
        srt_path=None,
    ) -> None:
        if max_cards <= 0:
            raise gp.GeminiInputError("max_cards должен быть больше нуля.")
        if job_deadline_min <= 0 or silent_host_timeout_min <= 0:
            raise gp.GeminiInputError("Сроки (дедлайн, молчание хоста) должны быть положительными.")
        # run_id обязателен (SPEC 9.1, 8.3 г): по нему карты помечаются меткой для уборки (kill-cards, cleanup_vast)
        if run_id is None or not str(run_id).strip():
            raise gp.GeminiInputError("Не задан номер запуска (run_id): без него карты нельзя пометить меткой для уборки.")
        # номер сборки воркера (SPEC 8.4): проверяется до любых трат; пилот его не использует
        if not pilot and not _valid_worker_build(worker_build):
            raise gp.GeminiInputError("Номер сборки воркера (--worker-build) должен быть из 7-64 символов 0-9 и a-f.")
        if log_level not in LOG_LEVELS:
            raise gp.GeminiInputError("Уровень логов должен быть INFO или DEBUG.")
        # пороги мониторинга (SPEC 8.2): значения приходят из конфига; здесь только проверка знаков
        sec_values = (stall_timeout_min, stage_max_min, worker_ready_timeout_min, task_accept_timeout_min,
                      heartbeat_interval_sec, monitor_interval_sec)
        if min(sec_values) < 1 or speed_check_at_pct < 1 or progress_step_pct < 1:
            raise gp.GeminiInputError("Пороги мониторинга весов и готовности должны быть положительными.")
        # порог скорости весов = половина входа min_inet_mbps, округлённая вниз; меньше 1 Мбит/с — ошибка входа
        if not math.isfinite(float(min_inet_mbps)) or wl.speed_threshold_mbps(min_inet_mbps) < 1:
            raise gp.GeminiInputError("Порог скорости весов (половина min_inet_mbps, округлённая вниз) "
                                      "должен быть не меньше 1 Мбит/с.")
        if scan_sec < 0 or scan_step_sec <= 0:
            raise gp.GeminiInputError("Окно сбора цен: scan_sec не может быть отрицательным, "
                                      "scan_step_sec должен быть больше нуля.")
        if int(max_rent_tries) < 1:
            raise gp.GeminiInputError("Лимит запросов аренды (max_rent_tries) должен быть не меньше 1.")
        if stage_max_min < stall_timeout_min:
            raise gp.GeminiInputError("«stage_max_min» не может быть меньше «stall_timeout_min».")
        self.log_level = log_level
        self.segments = segments
        self.missing_path = missing_path
        self.segments_all = bool(segments_all)  # True: клипы — все номера SRT, missing.txt не читается (только выбор номеров)
        self.cfg = cfg
        self.timing_params = timing_params
        self.release_store = release_store
        self.vast = vast_client
        self.gemini_transport = gemini_transport
        self.prompts_path = Path(prompts_path)
        # фото (STEP 7, блок B2): без photo_profile поведение прежнее, все номера — видео
        self.photo_profile = photo_profile or None
        self.photo_prompt_cfg = photo_prompt_cfg
        # I2V-режим (например ниша cartoon -> cartoon_i2v)
        self.i2v_mode = bool(i2v_mode)
        self.intro_seconds = float(intro_seconds)
        self.intro_video_percent = float(intro_video_percent)
        self.after_intro_video_percent = float(after_intro_video_percent)
        self.total_video_percent = float(total_video_percent) if total_video_percent is not None else None
        self.after_half_video_percent = float(after_half_video_percent) if after_half_video_percent is not None else None
        self.min_anim_sec = float(min_anim_sec)
        self.i2v_video_cfg = i2v_video_cfg
        self.i2v_video_profile = i2v_video_profile or None
        self.i2v_timing = i2v_timing
        self.srt_path = srt_path
        # превью (prompts.txt): задачи фото без Gemini, в конце очереди фото; при «выкл» не создаются
        self.prompts_file = prompts_file
        self.prompts_count = prompts_count
        self._previews: dict = {}            # синтетический номер -> PreviewItem
        self._preview_order: list = []       # порядок задач превью в очереди фото

        self.max_cards = int(max_cards)
        self.job_deadline_min = job_deadline_min
        self.worker_idle_timeout_min = worker_idle_timeout_min
        # пороги мониторинга (SPEC 8.2, 8.3 а); значения из конфига
        self.speed_check_at_pct = int(speed_check_at_pct)
        # порог правила скорости: половина min_inet_mbps входа запуска (не из конфига), см. weights_log
        self.speed_min_mbps = float(wl.speed_threshold_mbps(min_inet_mbps))
        self.progress_step_pct = int(progress_step_pct)
        self.min_inet_mbps = float(min_inet_mbps)   # ожидаемая скорость; порог правила скорости — её половина
        self.monitor_interval_sec = int(monitor_interval_sec)  # в 6б не используется: снимки делает воркер (SPEC 10)
        self._stall_sec = stall_timeout_min * 60.0
        self._stage_max_sec = stage_max_min * 60.0
        self._ready_sec = worker_ready_timeout_min * 60.0
        self._accept_sec = task_accept_timeout_min * 60.0
        self._heartbeat_sec = float(heartbeat_interval_sec)
        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path else None
        self._last_heartbeat_tick = -1e9
        # поток записи heartbeat (исправление H1): файл пишет отдельный демон-поток, а не основной цикл
        self._hb_stop = threading.Event()
        self._hb_thread = None
        self._hb_error_logged = False
        self._probe_notes_logged = False
        self._weights_source_noted = False
        self._deadline_sec = job_deadline_min * 60.0
        self._silent_sec = silent_host_timeout_min * 60.0
        # логи Vast при снятии карты без логов воркера (SPEC 8.4): число попыток и пауза из конфига
        if int(vast_logs_attempts) < 1 or float(vast_logs_pause_sec) < 0:
            raise gp.GeminiInputError("Попытки логов Vast должны быть не меньше 1, пауза не отрицательной.")
        self._vast_logs_attempts = int(vast_logs_attempts)
        self._vast_logs_pause = float(vast_logs_pause_sec)
        self.offer_filter = offer_filter or OfferFilter()
        self.bid_margin = float(bid_margin)  # надбавка к min_bid для ставки прерываемой аренды (SPEC 8.2)
        self.docker_image = docker_image
        self.disk_gb = disk_gb
        self.limit_clips = limit_clips
        self.repo = repo
        self.pilot = bool(pilot)
        # пустая команда не передаётся дальше: onstart в payload не попадает
        self.pilot_start_cmd = (pilot_start_cmd or "").strip() or None
        # метка должна совпадать с той, что ищет kill-cards: номер запуска без пробелов по краям (cli.cmd_kill_cards)
        self.label = f"{'pilot' if self.pilot else 'gen'}-{str(run_id).strip()}"
        self.worker_build = "" if self.pilot else worker_build
        self._onstart = None if self.pilot else _worker_onstart(worker_build)
        self.profile = profile
        self.template = filename_template
        self.width = clip_name_width
        self.release_tag = release_tag
        self.release_asset_limit = release_asset_limit
        self.gemini_options = dict(gemini_options or {})
        self.work_dir = work_dir
        self.seed_base = seed_base
        self.poll_interval = poll_interval_sec
        # буфер задач на карту: не меньше одной задачи на карту (проверка значения до любых трат)
        if int(max_card_queue_depth) < 1:
            raise ValueError("max_card_queue_depth должен быть не меньше 1")
        self.max_card_queue_depth = int(max_card_queue_depth)
        # быстрый опрос задач отделён от опроса Vast и heartbeat: задачи — task_poll, Vast — poll_interval
        if task_poll_interval_sec is None:
            self._task_poll = self.poll_interval
        else:
            if float(task_poll_interval_sec) <= 0:
                raise ValueError("task_poll_interval_sec должен быть больше 0")
            self._task_poll = float(task_poll_interval_sec)
        self._vast_poll = self.poll_interval  # статус Vast карты запрашивается с прежним интервалом (10 с в проде)
        self._tick_429: set = set()           # карты, получившие 429 на этом обходе: до следующего обхода им не назначаем
        self.rent_retry = rent_retry_sec
        # лимит запросов аренды за запуск (9е-3): считается каждый запрос, успешный и неудачный
        self.max_rent_tries = int(max_rent_tries)
        # окно сбора цен перед первой арендой запуска (SPEC 8.2): 0 = окно выключено
        self.scan_sec = float(scan_sec)
        self.scan_step = float(scan_step_sec)
        # фильтр стабильности (этап 9е-2): порог последней пробы и допустимый разброс, из конфига
        self.stable_min_price = float(stable_min_price)
        self.stable_max_spread = float(stable_max_spread)
        self.drain_grace = drain_grace_sec
        self.task_timeout = task_timeout_sec
        self.render_estimate = render_estimate_sec
        self.rent_estimate = rent_estimate_sec
        self.http_timeout = http_timeout_sec
        self.clock = clock
        # сигнал остановки (SPEC 8.3 (в)): cli выставляет флаг; ожидания между шагами прерываются им
        self._stop = stop_event if stop_event is not None else threading.Event()
        # пауза по умолчанию прерываемая: Event.wait возвращается сразу при установленном флаге
        self._sleep = sleep if sleep is not None else self._stop.wait

        self._token = worker_token or secrets.token_urlsafe(24)
        self._headers = {"X-Worker-Token": self._token}
        # значения секретов известны: маска журнала и текста с карты получает их явно, из окружения модуль не читает
        # (решение владельца 18.10.2026, риск F11; этап 9а). Вызов один раз на запуск.
        # F4: многострочный ключ VAST_SSH_KEY — всё значение и его длинные строки (пустое значение не передаётся)
        set_known_secrets([self._token, os.environ.get("HF_TOKEN", "")]
                          + secret_mask_values(os.environ.get("VAST_SSH_KEY", "")))
        # адреса карт (IP и IP:порт), которые маскируются в тексте с карты и не попадают в архив (этап 9а)
        self._card_addresses: set = set()
        self._owns_http = http_client is None
        self._http = http_client if http_client is not None else httpx.Client(timeout=http_timeout_sec)
        self.budget = BudgetTracker(budget_limit_usd, clock=clock)

        # состояние запуска
        self._t0 = 0.0
        self._tmp = ""
        self._uploader: Optional[ReleaseUploader] = None
        self._state: dict = {"prompts": {}}
        self._prompts: dict = self._state["prompts"]
        self._run_seed: Optional[int] = None  # Блок 3: seed прогона для ниш с seed_mode: run; иначе None
        self._video_queue: deque = deque()
        self._photo_queue: deque = deque()   # очередь фото (пуста без photo_profile)
        self._photo_nums: set = set()        # номера фото из распределения (STEP 3b)
        self._i2v_phase2_nums: set = set()   # клипы I2V, перешедшие в фазу 2 (видео)
        self._pending_i2v_uploads: set = set()  # фото I2V, скачанные с карты и ждущие выгрузки в Release
        self._i2v_fallback_photos: set = set()  # клипы I2V, для которых оставлено фото после исчерпания попыток
        self._photos_cache: Optional[Path] = None
        self._prompt_abort: Optional[str] = None  # жёсткая ошибка промптов («волна, сегмент N»): аренды не будет
        self._role_plan = None               # роли первых карт запуска (plan_card_roles), один раз
        self._plan_idx = 0
        self._split = None  # результат распределения видео/фото (STEP 7, блок A): только журнал и состояние запуска
        self._slots: dict = {}
        self._gens: dict = {}
        self._attempts: dict = {}
        self._done: set = set()
        self._failed: set = set()
        self._durations: list = []
        self._photo_durations: list = []
        self._video_durations: list = []
        self._asset_downloads: set = set()
        # A2: общая блокировка состояния (главный поток и фоновая выгрузка); RLock: вложенные вызовы безопасны
        self._state_lock = threading.RLock()
        self._upload_queue: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._upload_thread: Optional[threading.Thread] = None
        self._clip_download_threads: list[threading.Thread] = []
        self._pending_uploads: int = 0
        self._uploaded_since_links: int = 0
        self._bad_machines: set = set()
        self._bad_offers: set = set()
        # предложения, по которым отправлен запрос аренды (успешный или нет): в этом запуске не выбираются снова (9е-3)
        self._used_offers: set = set()
        self._rent_requests = 0          # запросов аренды отправлено за запуск
        self._rent_exhausted = False     # лимит max_rent_tries исчерпан: новых аренд нет, запуск завершается
        self._next_wait = 0.0            # пауза до следующего поиска, сек; выставляет _rent_one перед возвратом retry
        # постоянный список плохих машин (bad_hosts.txt, SPEC 8.2): живёт между запусками,
        # в отличие от _bad_machines; в лог пишется одна строка на запуск
        self._excluded_machines: frozenset = frozenset(int(m) for m in (excluded_machines or ()))
        self._excluded_logged = False
        self._next_rent = 0.0
        # окно сбора цен: только до первой аренды запуска; предложения копятся по ID
        self._scan_started: Optional[float] = None
        self._scan_end = 0.0
        self._scan_next = 0.0
        self._scan_steps = 0
        self._scan_failed = 0
        self._scan_hist: dict = {}  # пробы min_bid по ключу (offer_id, machine_id), до STABLE_WINDOW на ключ
        self._scan_waiting = False  # окно закрыто, стабильных предложений пока нет: ждём и опрашиваем снова
        self._scan_done = False
        self._budget_blocked = False
        self._cards_rented = 0
        self._destroyed = 0
        self.deadline_reached = False
        self.budget_exceeded = False
        self._oom_stopped = False         # нехватка видеопамяти на клипе: запуск останавливается (P1)
        self._consecutive_clip_failures = 0
        self._fail_fast_stopped = False
        self._run_pos: dict = {}          # номер клипа из missing.txt -> место в списке этого запуска (P2)
        self.cleanup_ok = True
        self.run_id = str(run_id).strip()
        self._publisher: Optional[RunPublisher] = None
        # артефакт запуска и пилота (SPEC 10.4, этап 7в); без --artifact-dir артефакта нет
        self._artifact = RunArtifact(artifact_dir, self._mask_remote) if artifact_dir else None

    def __repr__(self) -> str:
        return f"Orchestrator(метка={self.label}, карт<={self.max_cards})"

    __str__ = __repr__

    # --- служебное ---------------------------------------------------------
    def _redact(self, text: str) -> str:
        return text.replace(self._token, "***") if self._token else text

    def _remember_card_address(self, ip, port) -> None:
        """Запоминает адрес карты (IP и IP:порт) для маски и для архива (SPEC 0.1, 10.4; этап 9а)."""
        if not ip:
            return
        found = {str(ip)}
        if port:
            found.add(f"{ip}:{port}")
        self._card_addresses |= found
        if self._artifact is not None:
            for value in found:
                self._artifact.add_address(value)

    def _mask_remote(self, text: str) -> str:
        """Маскирует текст, пришедший с карты (SPEC 0.1, п. 14).

        Здесь литеральные значения, известные оркестратору: адреса карт (этап 9а), токен воркера,
        HF_TOKEN, ключ Vast. Шаблоны и правила пар берутся из core/log_setup.py (mask_remote_text), как у журнала.
        """
        for addr in sorted(self._card_addresses, key=len, reverse=True):
            text = text.replace(addr, _MASK)
        text = self._redact(text)
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if len(hf_token) >= 8:
            text = text.replace(hf_token, _MASK)
        vast_redact = getattr(self.vast, "_redact", None)  # метод клиента Vast маскирует свой ключ
        if callable(vast_redact):
            text = vast_redact(text)
        return mask_remote_text(text)

    def _monitor(self, slot: _CardSlot):
        """Монитор загрузки весов карты (SPEC 8.2): создаётся по требованию, у каждой карты свой.

        Имя модели в строках — профиль текущей роли карты (_profile_for_role), а не профиль запуска.
        Подробные строки идут в журнал без метки консоли (только файл run/debug.log). В консоль попадают
        три вида строк (console): начало этапа (раз за запуск), шаг процентов «карта N: Веса <модель> X%»
        и «Веса <модель> загружены». Шаги и проценты считает монитор (core/weights_log.py), здесь только вывод.
        """
        if slot.monitor is None:
            slot.monitor = self._make_monitor(slot, self._profile_for_role(slot.role))
        return slot.monitor

    def _make_monitor(self, slot: _CardSlot, model_name: str):
        """Монитор этапа загрузки весов с именем модели model_name; этап начинается сейчас (start_stage)."""

        def emit(text: str, warn: bool = False, _slot=slot) -> None:
            msg = f"{_card_name(_slot, cap=True)}: {text}"
            if warn:
                log.warning("%s", msg)
            else:
                log.info("%s", msg)

        def console(kind: str, pct: int = 0, _slot=slot) -> None:
            if kind == "start":
                # раз за монитор, то есть раз за карту и этап: флаг start_noted уже стоит в WeightsMonitor
                log.info("карта %d: Веса %s начало загрузки", _slot.instance_id, model_name,
                         extra=KEY_EVENT_EXTRA)
            elif kind == "progress":
                # время строки берёт монитор: «время карты» (сводка aria2) или «время получения»
                log.info("карта %d: Веса %s %d%% (%s)", _slot.instance_id, model_name, pct,
                         mon.progress_time_text, extra=KEY_EVENT_EXTRA)
            elif kind == "loaded":
                log.info("карта %d: Веса %s загружены", _slot.instance_id, model_name, extra=KEY_EVENT_EXTRA)

        mon = wl.WeightsMonitor(
            clock=self.clock, log=emit, speed_check_pct=self.speed_check_at_pct,
            speed_min_mbps=self.speed_min_mbps, progress_step_pct=self.progress_step_pct,
            stall_sec=self._stall_sec, stage_max_sec=self._stage_max_sec,
            console=console, model_name=model_name)
        mon.start_stage(model_name, self.clock())
        return mon

    def _pull_card_logs(self, slot: _CardSlot, *, final: bool, timeout: float = LOGS_TIMEOUT_SEC) -> bool:
        """GET /logs карты с курсора предыдущего успешного ответа (SPEC 8.4).

        Печатаются только строки после курсора, после маскирования. Каждая пишется в журнал файла с префиксом
        «[карта N]»; в консоль строки одной группой на пачку (print_worker_group), без префикса.
        Курсор двигается только при успехе, поэтому при сбое строки запрашиваются снова и дублей нет.
        Сбой даёт одно предупреждение с именем типа исключения; текст исключения не печатается:
        в нём может быть адрес с заголовками.
        """
        params = {} if slot.log_next is None else {"since": slot.log_next}
        try:
            resp = self._http.get(slot.url + "/logs", headers=self._headers, params=params,
                                  timeout=timeout)
            if resp.status_code != 200:
                raise _WorkerHttpError(resp.status_code)
            cursor = resp.headers.get("X-Log-Next", "")
            if not cursor.isdigit():
                raise _LogCursorError()
            text = resp.text
        except (httpx.HTTPError, _WorkerHttpError, _LogCursorError) as exc:
            self._warn_card(slot, f"logs:{type(exc).__name__}", "Не удалось получить логи карты %d: %s.",
                            slot.instance_id, type(exc).__name__)
            return False
        lines = self._mask_remote(text).splitlines()
        slot.log_next = int(cursor)
        if self._artifact is not None:  # строки уже замаскированы; пишутся по мере получения (SPEC 10.3)
            for line in lines:
                self._artifact.card_line(slot, line)
        if not final and lines:
            reason = self._monitor(slot).feed(lines)
            if reason:
                slot.weights_reason = reason  # снятие карты делает _pull_due_logs, не здесь (нет рекурсии)
        if final:
            log.info("Логи карты %d перед уничтожением: новых строк %d.", slot.instance_id, len(lines))
        # журнал файла получает каждую строку с префиксом; консоль не печатает группы воркера (только артефакты)
        for line in lines:
            if line.lstrip().startswith("[file="):
                continue
            log.info("[карта %d] %s", slot.instance_id, line, extra=WORKER_LOG_EXTRA)
        return True

    def _pull_due_logs(self, now: float) -> None:
        """Периодическая выгрузка: готовые карты, не чаще LOG_PULL_INTERVAL_SEC на карту.

        Уничтоженная карта исчезает из _slots и больше не опрашивается. Любой сбой не выходит
        из цикла: цикл продолжается, уничтожение не задерживается.
        """
        for slot in list(self._slots.values()):
            if slot.state not in ("booting", "switching", "ready") or not slot.url:  # C1: booting с адресом тоже; switching — строки переключения
                continue
            if slot.log_pulled is not None and now - slot.log_pulled < LOG_PULL_INTERVAL_SEC:
                continue
            slot.log_pulled = now  # время фиксируется и при сбое: повтор не раньше чем через минуту
            try:
                self._pull_card_logs(slot, final=False)
                if slot.weights_reason and self._slots.get(slot.index) is slot:
                    reason, slot.weights_reason = slot.weights_reason, None
                    if slot.state != "switching":  # при переключении стоп по весам не ставится: решает таймаут переключения
                        self._retire_bad(slot, reason)
            except Exception as exc:  # выгрузка логов не должна ронять конвейер
                self._warn_card(slot, f"logs:{type(exc).__name__}", "Не удалось получить логи карты %d: %s.",
                                slot.instance_id, type(exc).__name__, now=now)

    def _pull_silent_vast_logs(self, now: float) -> None:
        """Логи Vast у карты, пока /health не ответил ok (этапы booting и «без ответа»): не чаще раза в 10 с.

        Два шага в разных тиках: тик с фазой idle делает PUT request_logs и запоминает result_url (фаза pending),
        следующий тик (не раньше чем через 10 с) загружает этот URL. Сразу после PUT файл на сервере может быть
        ещё не готов (403), поэтому загрузка не выполняется в том же тике. Успешная загрузка (200) перезаписывает
        vast_logs.txt свежим снимком. Любой код ответа загрузки сбрасывает URL и возвращает фазу idle; следующий PUT
        будет на более позднем тике. Сбой PUT остаётся в idle. Повторов и пауз внутри тика нет.
        Остановка: карта перешла из booting (ответ ok) или снята (пропала из _slots); URL сбрасывается.
        Повторный вход, пока предыдущий тик не закончился, пропускается. Сбой не выходит из цикла.
        """
        if self._artifact is None:
            return
        for slot in list(self._slots.values()):
            if slot.state != "booting":
                self._clear_silent_vast_logs(slot)  # остановка: URL из памяти не держится дольше нужного
                continue
            if slot.vast_silence_busy:
                continue
            if slot.vast_silence_at is not None and now - slot.vast_silence_at < VAST_SILENCE_INTERVAL_SEC:
                continue
            slot.vast_silence_at = now  # время фиксируется и при сбое: следующий шаг не раньше чем через 10 с
            slot.vast_silence_busy = True
            try:
                if slot.vast_logs_phase == "pending" and slot.vast_logs_url:
                    self._silent_vast_download(slot)
                else:
                    self._silent_vast_request(slot)
            except Exception as exc:  # логи не должны ронять конвейер
                self._clear_silent_vast_logs(slot)
                self._warn_card(slot, f"vast_logs_exc:{type(exc).__name__}",
                                "Не удалось получить логи Vast карты %d: %s.",
                                slot.instance_id, type(exc).__name__, now=now)
            finally:
                slot.vast_silence_busy = False

    @staticmethod
    def _clear_silent_vast_logs(slot: _CardSlot) -> None:
        """Сброс периодической выгрузки: URL забывается, фаза возвращается в idle."""
        slot.vast_logs_url = None
        slot.vast_logs_phase = "idle"

    def _silent_vast_request(self, slot: _CardSlot) -> None:
        """Тик фазы idle: PUT request_logs. При успехе URL запоминается, фаза становится pending. Загрузки нет."""
        try:
            url = self.vast.request_logs(slot.instance_id, tail=VAST_LOGS_TAIL_LINES, daemon_logs=False)
        except VastRuntimeError as exc:
            code = getattr(exc, "status", None) or "нет"
            self._warn_card(slot, f"vast_request:{code}",
                            "%s: запрос логов Vast не принят, код %s, повтор на следующем тике.",
                            _card_name(slot, cap=True), code)
            return
        slot.vast_logs_url = url
        slot.vast_logs_phase = "pending"

    def _silent_vast_download(self, slot: _CardSlot) -> None:
        """Тик фазы pending: загрузка запомненного URL. Любой исход возвращает фазу idle и сбрасывает URL."""
        url = slot.vast_logs_url
        self._clear_silent_vast_logs(slot)  # сброс до загрузки: исход любой, в том числе сбой
        raw_path = None
        try:
            fd, raw_path = tempfile.mkstemp(prefix="vast-logs-")
            os.close(fd)
            try:
                code = self.vast.download_logs(url, raw_path)
            except VastRuntimeError:
                code = None
            url = None
            size = os.path.getsize(raw_path)
            if code == 200:
                log.info("%s: логи Vast получены, %d байт, код %s.", _card_name(slot, cap=True), size, code)
                with open(raw_path, "rb") as fh:
                    raw = fh.read()
                text = mask_fetched_text(self._mask_remote(raw.decode("utf-8", errors="replace")))
                self._artifact.card_vast_logs(slot, limit_log_lines(text))
            elif code == 403:
                self._warn_card(slot, "vast_logs_403",
                                "%s: логи Vast ещё не готовы, код 403, %d байт; повтор на более позднем тике.",
                                _card_name(slot, cap=True), size)
            else:
                shown = code if code is not None else "нет"
                self._warn_card(slot, f"vast_logs_code:{shown}",
                                "%s: логи Vast, код %s, %d байт; повтор на более позднем тике.",
                                _card_name(slot, cap=True), shown, size)
        finally:
            url = None
            if raw_path:
                try:
                    os.unlink(raw_path)  # сырой ответ с логами удаляется сразу после разбора
                except OSError:
                    pass

    def _pull_ssh_diag(self, now: float) -> None:
        """SSH-диагностика карт, не готовых к приёму задач: тик не чаще раза в SSH_DIAG_INTERVAL_SEC.

        Тик выполняет проверки модуля ssh_probe по одной команде: ping, worker_health, bootstrap_tail, comfy_health;
        каждый пятый тик ещё четыре (workspace_list, processes, listening, gpu). Вывод каждой проверки дописывается
        в cards/<слот>/ssh_diag.log целиком, после маски.
        Адрес и порт передаются только аргументами run_probe и нигде не пишутся (SPEC 0.1, F01). Ключ берётся из
        VAST_SSH_KEY один раз на вызов. Сбой проверки не останавливает цикл шагов. Готовая карта пропускается;
        снятая карта уже без адреса (сброшен в _retire) и из _slots удалена.
        """
        if self._artifact is None:
            return
        # интервал проверяется раньше ключа (A2b): без due-карт ни строки, ни чтения окружения
        due = [slot for slot in list(self._slots.values())
               if slot.state != "ready" and slot.ssh_host and slot.ssh_port and self._ssh_diag_due(slot, now)]
        if not due:
            return
        key = os.environ.get("VAST_SSH_KEY", "")
        if not key:
            for slot in due:  # строка на карту; сам ключ и его длина не выводятся
                self._warn_card(slot, "ssh_key", "%s: SSH-диагностика пропущена: ключ не задан",
                                _card_name(slot, cap=True), now=now)
                slot.ssh_diag_at = now  # карта не попадает в due до следующего интервала
            return
        for slot in due:
            try:
                self._ssh_diag_tick(slot, now, key)
            except Exception as exc:  # сбой записи или разбора не останавливает шаги карт
                self._warn_card(slot, f"ssh_diag_abort:{type(exc).__name__}",
                                "%s: SSH-диагностика прервана, исключение %s.",
                                _card_name(slot, cap=True), type(exc).__name__, now=now)

    @staticmethod
    def _ssh_diag_due(slot: _CardSlot, now: float) -> bool:
        """Первый тик выполняется сразу; дальше не раньше чем через SSH_DIAG_INTERVAL_SEC.

        None — тиков не было (A2b: раньше 0.0 использовался и как «не было», и как время, поэтому при now=0.0
        первая карта считалась незапущенной и на каждом опросе).
        """
        if slot.ssh_diag_at is None:
            return True
        return now - slot.ssh_diag_at >= SSH_DIAG_INTERVAL_SEC

    def _ssh_diag_tick(self, slot: _CardSlot, now: float, key: str) -> None:
        """Один тик: проверки по очереди, блок в ssh_diag.log, одна строка в основной журнал."""
        tick = slot.ssh_diag_tick + 1
        # счётчик и время фиксируются до проверок: сбой на середине не даёт повторного захода в том же интервале
        slot.ssh_diag_tick = tick
        slot.ssh_diag_at = now
        names = list(SSH_DIAG_BASE_COMMANDS)
        if tick % SSH_DIAG_EXTRA_EVERY == 0:
            names += list(SSH_DIAG_EXTRA_COMMANDS)
        names += list(SSH_DIAG_EVERY_TICK_LAST)
        blocks = [f"=== {_utc_now()} tick {tick} ==="]
        ping_class = "exception"
        for name in names:
            try:
                result = ssh_probe.run_probe(slot.ssh_host, slot.ssh_port, key, name,
                                             timeout_sec=SSH_DIAG_TIMEOUT_SEC)
                failure = result.failure_class
                # внешние адреса карты (IP, HostPort, ssh-адрес и порт) маскируются литерально, даже если попали в вывод
                output = mask_external(self._mask_remote(result.output),
                                       (*slot.ext_values, slot.ssh_host, slot.ssh_port))
            except Exception as exc:  # только имя типа исключения: текст может содержать адрес или ключ
                failure = "exception"
                output = ""
                self._warn_card(slot, f"ssh_check:{name}:{type(exc).__name__}",
                                "%s: SSH-проверка %s прервана, исключение %s.",
                                _card_name(slot, cap=True), name, type(exc).__name__)
            if name == "ping":
                ping_class = failure
            blocks.append(f"--- {name} ({failure}) ---")
            if output:
                blocks.append(output)
        self._artifact.card_ssh_diag(slot, "\n".join(blocks))
        log.info("%s: SSH-диагностика, тик %d, ping=%s", _card_name(slot), tick, ping_class)

    def _info(self, msg: str) -> None:
        log.info("%s", msg)

    def _split_for_run(self, missing: list) -> dict:
        """STEP 3b: VIDEO_MODEL, VIDEO_PERCENT, INTRO_SECONDS из окружения; Gemini через тот же обёрточный транспорт."""
        video_model = os.environ.get("VIDEO_MODEL", "") or DEFAULT_MODEL_PROFILE
        try:
            video_percent = float(os.environ.get("VIDEO_PERCENT", "") or "100")
            intro_seconds = float(os.environ.get("INTRO_SECONDS", "") or "1200")
        except ValueError:
            raise gp.GeminiInputError("VIDEO_PERCENT и INTRO_SECONDS должны быть числами.") from None
        dist_path = Path(self._artifact.root) / DISTRIBUTION_FILENAME if self._artifact else None
        return plan_split(self.segments, missing, video_model=video_model, video_percent=video_percent,
                          intro_seconds=intro_seconds, transport=self.gemini_transport,
                          gemini_options=self.gemini_options, photo_on=bool(self.photo_profile),
                          distribution_path=dist_path)

    # --- запуск -------------------------------------------------------------
    def run(self) -> RunSummary:
        self._t0 = self.clock()
        self._start_heartbeat_thread()  # исправление H1: запись heartbeat идёт в потоке на время запуска
        try:
            return self._run_body()
        finally:
            self._stop_heartbeat_thread()

    def _run_body(self) -> RunSummary:
        try:
            if self.pilot:
                return self._run_pilot()
            self._prepare_previews()  # превью из prompts.txt: до аренды; без файла/фото-модели — ошибка входа
            missing = wanted_segment_numbers(self.segments, self.missing_path, getattr(self, "segments_all", False))
            if not missing and not self._previews:
                log.info("Пропущенных сегментов нет: генерировать нечего.")
                return RunSummary()
            # исправление P1: распределение считается в _run_inner, после uploader.prepare(), только по клипам, которых
            # ещё нет в релизе; до этого шага номера фото неизвестны, поэтому здесь они пустые
            self._split = None
            self._photo_nums = set()
            if not getattr(self, "_video_queue", None):
                self._video_queue = deque()  # очередь видео: пустая до _work
            if not getattr(self, "_photo_queue", None):
                self._photo_queue = deque()  # очередь фото: пустая до _work
            if self.limit_clips > 0:
                missing = missing[: self.limit_clips]
                log.info("Пробный прогон: берём первые %d номеров.", len(missing))
            if self.work_dir:
                Path(self.work_dir).mkdir(parents=True, exist_ok=True)
            self._tmp = tempfile.mkdtemp(prefix="gen-", dir=str(self.work_dir) if self.work_dir else None)
            return self._run_inner(missing)
        finally:
            if self._tmp:
                shutil.rmtree(self._tmp, ignore_errors=True)
            if self._owns_http:
                self._http.close()

    def _run_inner(self, missing: list) -> RunSummary:
        uploader = ReleaseUploader(
            self.release_store, self.segments, self.profile, release_tag=self.release_tag,
            release_asset_limit=self.release_asset_limit, filename_template=self.template,
            log=self._info, repo=self.repo)
        try:
            done = uploader.prepare()  # открывает ФИНАЛ · ГЕНЕРАЦИЯ (final-gen-<hash16>) в начале запуска (стадия 6)
        except gp.GeminiRuntimeError as exc:
            raise ReleaseStartError(
                f"Не удалось открыть релиз запуска: {self._mask_remote(str(exc))}. "
                "Запуск остановлен до трат.") from None
        self._restore_prompts_from_release(uploader)  # Блок 2: при перезапуске промпты берутся из релиза, а не генерируются заново
        self._uploader = uploader
        self._publisher = RunPublisher(uploader, self.repo, self._tmp, artifact=self._artifact,
                                       mask=self._mask_remote)
        if getattr(self, "i2v_mode", False):
            needed = self._i2v_needed(missing, uploader)
            self._split = None
            self._photo_nums = set()
        else:
            needed = [n for n in missing if n not in done]
            self._apply_run_split(needed)  # исправление P1: распределение только по нужным клипам; P2: фото-профиль без фото снимается
        summary = RunSummary(total_needed=len(needed), skipped_done=len(missing) - len(needed))
        self._total_needed = len(needed)  # тот же счётчик, что у итоговой строки (summary.total_needed)
        self._run_pos = {n: i for i, n in enumerate(needed, 1)}  # P2: место клипа в списке этого запуска
        # E1: missing.txt и prompts.json до любых трат; ошибка загрузки останавливает запуск (код 2)
        self._publisher.start(self.missing_path, self.prompts_path)
        if not needed and not self._previews:
            log.info("Все запрошенные клипы уже в Release (%d): аренда карт не требуется.", len(missing))
            self._fill_summary(summary, needed)
            self._finish(summary)
            return summary
        # SPEC 8.3 а: первый heartbeat пишется до фазы Gemini (исправление H1: при старте потока, в run)
        try:
            try:
                ready = self._generate(needed) if needed else []
                # жёсткая ошибка любой волны промптов: решение после обеих волн, до _work; аренды и рендера нет
                if self._prompt_abort is not None:
                    log.error("Прогон остановлен до аренды карт: ошибка генерации промптов (%s). "
                              "Готовые промпты сохранены, карты не арендованы.", self._prompt_abort)
                else:
                    if needed:
                        self._ensure_run_seed()  # Блок 3: run_seed после промптов и до аренды карт
                    self._work(ready)
            finally:
                self._cleanup()  # F1 (1)-(2): логи и JSON с лимитом времени, затем уничтожение по метке
        finally:
            self._fill_summary(summary, needed)
            self._finish(summary)  # F1 (3)-(4): отчёт и архив, итоговый релиз, итоговая строка
        return summary

    def _i2v_photo_profile(self) -> str:
        return getattr(self, "photo_profile", None) or getattr(self, "profile", None) or DEFAULT_MODEL_PROFILE

    def _i2v_photo_cfg(self):
        cfg = getattr(self, "photo_prompt_cfg", None)
        return cfg if cfg is not None else self.cfg

    def _i2v_video_profile(self) -> str:
        return getattr(self, "i2v_video_profile", None) or getattr(self, "profile", None) or DEFAULT_MODEL_PROFILE

    def _i2v_video_cfg(self):
        cfg = getattr(self, "i2v_video_cfg", None)
        return cfg if cfg is not None else self.cfg

    def _i2v_timing(self):
        t = getattr(self, "i2v_timing", None)
        return t if t is not None else self.timing_params

    def _photos_cache_dir(self) -> Path:
        cache = getattr(self, "_photos_cache", None)
        if cache is not None:
            p = Path(cache)
            p.mkdir(parents=True, exist_ok=True)
            return p
        base = getattr(self, "_tmp", "") or getattr(self, "work_dir", None)
        if base:
            p = Path(base) / "photos_cache"
        else:
            p = Path(tempfile.mkdtemp(prefix="photos-cache-"))
        p.mkdir(parents=True, exist_ok=True)
        self._photos_cache = p
        return p

    def _i2v_needed(self, missing: list, uploader) -> list:
        """Отбор сегментов для I2V: .mp4 или статичный (i2v=False) с .png в Release уже готовы."""
        done_videos = getattr(uploader, "done_videos", set())
        done_photos = getattr(uploader, "done_photos", set())
        raw = _read_json_dict(self.prompts_path) if self.prompts_path.exists() else None
        prompts = raw.get("prompts") if isinstance(raw, dict) and isinstance(raw.get("prompts"), dict) else {}
        needed = []
        for n in missing:
            if n in done_videos:
                continue
            entry = prompts.get(str(n))
            if n in done_photos and isinstance(entry, dict) and (
                entry.get("i2v") is False or entry.get("video_render_status") == "fallback_photo"
            ):
                continue
            needed.append(n)
        return needed

    def _active_profile_names(self) -> list:
        """Имена профилей прогона (видео и фото) без пустых значений."""
        if getattr(self, "i2v_mode", False):
            names = [self._i2v_photo_profile(), self._i2v_video_profile()]
        else:
            names = [getattr(self, "profile", None), getattr(self, "photo_profile", None)]
        return [n for n in dict.fromkeys(names) if n]

    def _run_seed_active(self) -> bool:
        """Хотя бы один активный профиль имеет seed_mode: run. Значения читаются только через config_loader."""
        return any(load_profile_seed_mode(n) == "run" for n in self._active_profile_names())

    def _seed_mode_run_for_role(self, role: str) -> bool:
        """Профиль роли карты имеет seed_mode: run."""
        return load_profile_seed_mode(self._profile_for_role(role)) == "run"

    def _run_seed_meta(self) -> dict:
        """Поле run_seed для meta.json карты: только когда seed прогона задан."""
        run_seed = getattr(self, "_run_seed", None)
        return {} if run_seed is None else {"run_seed": run_seed}

    def _profile_differs(self, data: dict) -> bool:
        """Поле profile файла не совпадает с профилями прогона. Без поля проверки нет."""
        if "profile" not in data:
            return False
        return data["profile"] not in self._active_profile_names()

    def _ensure_run_seed(self) -> None:
        """Блок 3: один run_seed на прогон для ниш с seed_mode: run.

        Если в состоянии уже есть целое run_seed >= 0, он используется; иначе создаётся один раз,
        записывается в состояние вместе с srt_hash и сохраняется в prompts.json до старта карт.
        """
        if not self._run_seed_active():
            return
        with self._lock_state():
            value = self._state.get("run_seed")
            source = "из prompts.json"
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                value = secrets.randbelow(2 ** 32 - 1) + 1
                source = "создан"
                self._state["run_seed"] = value
                # srt_hash обязателен: без него load_state следующего запуска отвергнет файл
                self._state.setdefault("srt_hash", go.srt_hash(self.segments))
                self._save_state()
            self._run_seed = value
        log.info("Seed прогона (run_seed) %s: %d.", source, value, extra=KEY_EVENT_EXTRA)

    def _restore_prompts_from_release(self, uploader) -> None:
        """Блок 2: при перезапуске под тем же final.srt промпты берутся из ФИНАЛ · ГЕНЕРАЦИЯ, а не генерируются заново.

        Случай A: локального prompts.json нет, в релизе есть prompts.json -> скачать и проверить тем же load_state.
        Случай B: локальный файл есть, но без run_seed, а в релизе есть run_seed -> скопировать только run_seed.
        Иначе ничего не делается. Путь не удаляет и не перезаписывает локальный prompts.json при отмене или ошибке.
        Вызывается до publisher.start: служебный файл уходит в релиз уже восстановленным.
        """
        if not self._run_seed_active() and not getattr(self, "i2v_mode", False):
            return  # Блок 3: восстановление из релиза только для ниш с seed_mode: run (или I2V)
        path = Path(self.prompts_path)
        if not path.exists():
            self._restore_prompts_file(uploader, path)
        else:
            self._restore_run_seed(uploader, path)

    def _restore_prompts_file(self, uploader, path: Path) -> None:
        """Случай A: скачивание во временный каталог, проверка через go.load_state, затем атомарная запись."""
        tmpdir = tempfile.mkdtemp(prefix="prompts-restore-")
        try:
            tmp = os.path.join(tmpdir, PROMPTS_FILENAME)
            if not uploader.download_service_file(PROMPTS_FILENAME, tmp) or not os.path.isfile(tmp):
                return
            # поле profile читаем до load_state: он перезаписывает его текущим профилем
            raw = _read_json_dict(tmp)
            # проверка та же, что у load_state: повреждённый JSON или чужой srt_hash -> GeminiInputError, без записи
            state = go.load_state(tmp, self.segments, self.profile)
            if raw is not None and self._profile_differs(raw):
                log.warning("Промпты в релизе %s созданы для другого профиля: файл не используется, "
                            "промпты генерируются заново.", PROMPTS_FILENAME, extra=KEY_EVENT_EXTRA)
                return
            try:
                go.atomic_write_json(path, state)
            except OSError as exc:
                log.warning("Не удалось записать восстановленный %s: %s: %s.", path.name, type(exc).__name__, exc)
                return
            log.info("Промпты восстановлены из релиза %s: повторная генерация не нужна.", uploader.final_tag)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def _restore_run_seed(self, uploader, path: Path) -> None:
        """Случай B: в локальном файле нет run_seed, в релизе есть — копируется только это поле."""
        try:
            local = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("Файл %s не читается: run_seed из релиза не восстановлен.", path.name)
            return
        if not isinstance(local, dict) or "run_seed" in local or local.get("srt_hash") != uploader.full_hash:
            return
        tmpdir = tempfile.mkdtemp(prefix="prompts-seed-")
        try:
            tmp = os.path.join(tmpdir, PROMPTS_FILENAME)
            if not uploader.download_service_file(PROMPTS_FILENAME, tmp):
                return
            try:
                remote = json.loads(Path(tmp).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.warning("Копия %s в релизе не читается: run_seed не восстановлен.", PROMPTS_FILENAME)
                return
            if not isinstance(remote, dict) or "run_seed" not in remote or remote.get("srt_hash") != uploader.full_hash:
                return
            if self._profile_differs(remote):
                log.warning("Копия %s в релизе создана для другого профиля: run_seed не восстановлен.",
                            PROMPTS_FILENAME, extra=KEY_EVENT_EXTRA)
                return
            # в локальный файл добавляется только run_seed; содержимое промптов не меняется
            local["run_seed"] = remote["run_seed"]
            try:
                go.atomic_write_json(path, local)
            except OSError as exc:
                log.warning("Не удалось записать run_seed в %s: %s: %s.", path.name, type(exc).__name__, exc)
                return
            log.info("Из релиза %s восстановлен run_seed; локальные промпты не изменены.", uploader.final_tag)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def _apply_run_split(self, needed: list) -> None:
        """Исправления P1, P2: распределение видео и фото строится только по нужным клипам запуска.

        Если среди нужных клипов нет фото и нет превью, фото-профиль снимается: роль фото не назначается,
        веса фото-модели не грузятся. Распределение по фото в этом случае пустое, поэтому distribution.json
        и фактическое распределение совпадают. Превью всегда идут в очередь фото, поэтому профиль остаётся.
        """
        if needed:
            self._split = self._split_for_run(needed)  # STEP 3b: distribution.json по нужным клипам
        else:
            self._split = {"video": [], "photo": []}  # только превью или нечего делать: распределение пустое
        photo_nums = set((self._split or {}).get("photo", []))
        if self.photo_profile and not photo_nums and not getattr(self, "_previews", None):
            log.info("Фото-клипов в этом запуске нет: фото-профиль не используется, веса фото не загружаются.")
            self.photo_profile = None  # исправление P2
        # STEP 7, блок B2: номера фото берём из распределения до _generate (build_prompts читает их там)
        self._photo_nums = photo_nums if self.photo_profile else set()

    def _fill_summary(self, summary: RunSummary, needed: list) -> None:
        summary.completed = len(self._done)
        summary.failed = len(self._failed)
        summary.pending = len(needed) - summary.completed - summary.failed
        summary.spent_usd = self.budget.current_spent(self.clock())
        summary.deadline_reached = self.deadline_reached
        summary.budget_exceeded = self.budget_exceeded
        summary.cleanup_ok = self.cleanup_ok
        summary.cards_rented = self._cards_rented
        summary.destroyed_cards = self._destroyed
        summary.avg_render_sec = (sum(self._durations) / len(self._durations)
                                  if self._durations else 0.0)
        summary.fallback_photos = sorted(getattr(self, "_i2v_fallback_photos", ()))
        full = summary.completed == len(needed) and self.cleanup_ok
        summary.exit_code = EXIT_OK if full else EXIT_PARTIAL
        if self._fail_fast_stopped:
            summary.exit_code = 1

    def _report_text(self, summary: RunSummary) -> str:
        """Отчёт запуска (run/summary.md): только числа и итоговые признаки, без адресов и токенов."""
        lines = [
            f"# Итог запуска {self.run_id}",
            "",
            f"- нужно сделать клипов: {summary.total_needed}",
            f"- готово: {summary.completed}",
            f"- с ошибкой: {summary.failed}",
            f"- не обработано: {summary.pending}",
            f"- уже было в Release: {summary.skipped_done}",
            f"- арендовано карт: {summary.cards_rented}",
            f"- уничтожено карт: {summary.destroyed_cards}",
            f"- среднее время клипа от отправки до выгрузки, с: {summary.avg_render_sec:.1f}",
            f"- потрачено, USD: {summary.spent_usd:.4f}",
            f"- код завершения (до загрузки отчёта): {summary.exit_code}",
        ]
        fallback = getattr(summary, "fallback_photos", None) or sorted(getattr(self, "_i2v_fallback_photos", ()))
        if fallback:
            lines.append(f"- I2V fallback на фото ({len(fallback)}): клипы {', '.join(str(n) for n in fallback)}")
        run_seed = getattr(self, "_run_seed", None)
        if run_seed is not None:  # Блок 3: seed прогона попадает в отчёт только для ниш с seed_mode: run
            lines.append(f"- run_seed прогона: {run_seed}")
        if not summary.cleanup_ok:
            lines.append("- ВНИМАНИЕ: уничтожение карт не подтверждено, проверьте Vast.ai")
        return "\n".join(lines) + "\n"

    def _finish(self, summary: RunSummary) -> None:
        """F1 (3)-(4) и E2: отчёт, архив логов и служебные файлы; итоговая строка последней."""
        self._log_budget()  # A2: к этому моменту фоновая выгрузка уже дозалита (см. _work)
        pub = self._publisher
        if pub is not None and self._tmp:
            report_path = os.path.join(self._tmp, REPORT_FILENAME)
            text = self._report_text(summary)
            Path(report_path).write_text(self._mask_remote(text), encoding="utf-8", newline="\n")
            self._publish_previews_index()  # до списка файлов артефакта и до pub.finish
            bundle_path = None
            if self._artifact is not None:
                self._artifact.write_report(text)
                if os.path.isfile(str(self.prompts_path)):
                    self._artifact.service_copy(str(self.prompts_path), PROMPTS_FILENAME)
                self._artifact.write_files_list()
                bundle_path = os.path.join(self._tmp, LOG_BUNDLE_NAME)
                self._artifact.make_bundle(bundle_path, for_release=True)
            srt_path = getattr(self, "srt_path", None)
            optimized_srt_path = (
                srt_path
                if srt_path and os.path.basename(str(srt_path)) == OPTIMIZED_SRT_FILENAME
                else None
            )
            pub.finish(prompts_path=str(self.prompts_path), report_path=report_path,
                       bundle_path=bundle_path, optimized_srt_path=optimized_srt_path)
            if pub.failures:  # E4: частичный итог, каждая ошибка уже записана одной строкой
                summary.exit_code = EXIT_PARTIAL
        log.info("Итог: готово %d из %d, ошибок %d, не начато %d, арендовано карт %d, "
                 "уничтожено карт %d, среднее время клипа от отправки до выгрузки %.1f с, потрачено %.4f USD, код %d.",
                 summary.completed, summary.total_needed, summary.failed, summary.pending,
                 summary.cards_rented, summary.destroyed_cards, summary.avg_render_sec,
                 summary.spent_usd, summary.exit_code, extra=KEY_EVENT_EXTRA)

    # --- пилот ComfyUI (pilot-comfyui.yml) -----------------------------------
    def _run_pilot(self) -> RunSummary:
        """Пилот: одна карта, ожидание статуса running и ответа ComfyUI на порту 18188, замер времени, уборка.

        Итог: ok (HTTP 200), auth_required (HTTP 401/403: ComfyUI отвечает, нужен токен), not_ready (иначе).
        Без missing.txt, Gemini, Release и воркера; весов не загружает. Уборка (destroy_by_label)
        и учёт бюджета — те же методы, что в основном пути. Все строки начинаются с «PILOT».
        """
        summary = RunSummary(total_needed=1)
        t_start = self.clock()
        result = "timeout"
        rent_at: Optional[float] = None
        running_at: Optional[float] = None
        port_at: Optional[float] = None
        slot: Optional[_CardSlot] = None
        last_code: Optional[int] = None
        not_found_streak = 0          # подряд идущие VastInstanceNotFound при обновлении статуса
        dumped_first = False          # instance.json пилота: первый успешный ответ Vast
        dumped_running = False        # instance.json пилота: первый ответ со статусом running
        try:
            # аренда: повторы как в основном пути, пока не истёк срок молчания
            while slot is None:
                if self._stop.is_set():
                    result = "stop"
                    break
                state = self._rent_one(self.clock())
                if state == "ok":
                    slot = next(iter(self._slots.values()))
                    rent_at = slot.created
                elif state in ("budget", "stop", "exhausted"):
                    result = state
                    break
                elif self.clock() - t_start >= self._silent_sec:
                    log.error("PILOT: карту не удалось арендовать за %d мин.", int(self._silent_sec // 60))
                    break
                else:
                    self._sleep(self.rent_retry)

            while slot is not None and rent_at is not None:
                now = self.clock()
                if self._stop.is_set():
                    result = "stop"
                    break
                if now - rent_at >= self._silent_sec and port_at is None:
                    result = "timeout"
                    log.error("PILOT: порт %d не ответил за %d мин после аренды.",
                              PILOT_HTTP_PORT, int(self._silent_sec // 60))
                    log.info("PILOT-МАРКЕР порт %d: HTTP %s через %.0f с после аренды.", PILOT_HTTP_PORT,
                             "нет ответа" if last_code is None else last_code, now - rent_at)
                    break
                try:
                    info = self.vast.get_instance(slot.instance_id)
                    not_found_streak = 0  # успешный ответ обнуляет счётчик «не найдена»
                except VastError as exc:  # VastInstanceNotFound тоже сюда: опрос повторяется, пока не 3 подряд
                    not_found_streak = not_found_streak + 1 if isinstance(exc, VastInstanceNotFound) else 0
                    log.warning("PILOT: не удалось получить статус карты %d: %s",
                                slot.instance_id, type(exc).__name__)
                    if not_found_streak >= PILOT_NOT_FOUND_LIMIT:
                        result = "instance_gone"
                        log.error("PILOT: карта не найдена в Vast (%d раза подряд), пилот завершается.",
                                  PILOT_NOT_FOUND_LIMIT)
                        break
                    info = None
                if info is not None:
                    running_now = info.actual_status == "running"
                    if not dumped_first or (running_now and not dumped_running):
                        dumped_first = True
                        dumped_running = dumped_running or running_now
                        self._pilot_dump_instance(slot, info)
                    if info.ssh_host and info.ssh_port:  # адрес SSH для диагностики: только в памяти (SPEC 0.1)
                        slot.ssh_host = info.ssh_host
                        slot.ssh_port = info.ssh_port
                    if info.actual_status != slot.vast_status:
                        slot.vast_status = info.actual_status
                        log.info("Карта %d: состояние Vast «%s».", slot.instance_id,
                                 info.actual_status or "неизвестно")
                    if info.actual_status in STOPPED_AFTER_START_STATUSES or info.intended_status == "stopped":
                        result = "card_stopped"
                        break
                    # SSH-диагностика после обновления статуса: только когда карта running (до этого адрес может быть
                    # неверным), до проверки порта. Один вызов на итерацию, сбой не должен останавливать пилот
                    if info.actual_status == "running":
                        try:
                            self._pull_ssh_diag(now)
                        except Exception as exc:  # только имя типа исключения: текст может содержать адрес или ключ
                            log.warning("PILOT: SSH-диагностика прервана, исключение %s.", type(exc).__name__)
                    if running_at is None and info.actual_status == "running":
                        running_at = self.clock()
                        log.info("PILOT-МАРКЕР running: карта %d через %.0f с после аренды.",
                                 slot.instance_id, running_at - rent_at)
                    # проба только через SSH-туннель: нужен адрес SSH карты; внешний порт Vast не используется (SPEC 8.5)
                    if running_at is not None and slot.ssh_host and slot.ssh_port:
                        self._remember_card_address(info.public_ip, None)
                        code, probe_err = self._probe_pilot_tunnel(slot)
                        last_code = code
                        verdict = _pilot_verdict(code)
                        if verdict is not None:
                            port_at = self.clock()
                            result = verdict
                            log.info("PILOT-МАРКЕР порт %d: HTTP %s через %.0f с после аренды.",
                                     PILOT_HTTP_PORT, code, port_at - rent_at)
                            break
                        detail = f"код {code}" if code is not None else f"ошибка {probe_err}"
                        log.debug("PILOT: порт %d пока не отвечает (%s).", PILOT_HTTP_PORT, detail)
                self._sleep(self.poll_interval)
        finally:
            # onstart.log копируется до уборки: адрес SSH карты известен только пока карта жива
            if slot is not None:
                self._pull_pilot_onstart(slot)
            # уборка по метке pilot-<run_id>: та же функция, что у основного пути; карты гасятся всегда
            self._cleanup()

        # замер: интервалы от аренды; None, если этап не наступил
        to_running = (running_at - rent_at) if (running_at is not None and rent_at is not None) else None
        to_port = (port_at - rent_at) if (port_at is not None and rent_at is not None) else None
        answered = result in ("ok", "auth_required")
        verdict = result if answered else "not_ready"
        reason = "" if answered else f"; причина={result}"
        log.info("PILOT-ИТОГ: результат=%s%s; аренда→running=%s с; аренда→ответ=%s с; "
                 "карт арендовано %d, уничтожено %d; уборка %s.", verdict, reason,
                 "нет" if to_running is None else f"{to_running:.0f}",
                 "нет" if to_port is None else f"{to_port:.0f}",
                 self._cards_rented, self._destroyed,
                 "выполнена" if self.cleanup_ok else "НЕ ПОДТВЕРЖДЕНА")
        # ok — успех; auth_required — не провал и не успех (ComfyUI отвечает, нужен токен), код 0
        summary.completed = 1 if result == "ok" else 0
        summary.failed = 0 if answered else 1
        summary.cards_rented = self._cards_rented
        summary.destroyed_cards = self._destroyed
        summary.cleanup_ok = self.cleanup_ok
        summary.spent_usd = self.budget.current_spent(self.clock())
        summary.budget_exceeded = self.budget_exceeded
        summary.exit_code = EXIT_OK if (answered and self.cleanup_ok) else EXIT_PARTIAL
        self._log_budget()
        self._finish_pilot_artifact(summary, verdict, result)
        return summary

    def _pilot_dump_instance(self, slot: _CardSlot, info: InstanceInfo) -> None:
        """instance.json карты пилота через тот же маскирующий писатель card_instance, что и основной путь;
        в run/debug.log одна строка: есть ли в ответе Vast поля SSH. Значения адреса и порта не выводятся (SPEC 0.1)."""
        if self._artifact is None:
            return
        raw = dict(getattr(info, "raw", None) or {})
        try:
            self._artifact.card_instance(slot, raw)
        except Exception as exc:  # запись артефакта не должна останавливать пилот
            log.warning("PILOT: instance.json карты не записан: %s.", type(exc).__name__)

        def present(key: str) -> str:
            return "есть" if raw.get(key) not in (None, "") else "нет"

        log.info("PILOT: поля SSH в ответе Vast: ssh_host=%s, ssh_port=%s", present("ssh_host"), present("ssh_port"))

    def _finish_pilot_artifact(self, summary: RunSummary, verdict: str, result: str) -> None:
        """Артефакт пилота (SPEC 10.4, этап 7в): run/summary.md и FILES.txt тем же путём, что у основного запуска.
        Файлов, которых пилот не формирует (prompts.json, missing.txt), в service/ нет: пропуск одного файла
        записывается в журнал, артефакт в целом не пропускается. Ошибка записи не меняет итог пилота."""
        if self._artifact is None:
            return
        skipped = []
        try:
            for path, name in ((self.prompts_path, PROMPTS_FILENAME), (self.missing_path, MISSING_FILENAME)):
                if os.path.isfile(str(path)):
                    self._artifact.service_copy(str(path), name)
                else:
                    skipped.append(name)
            if skipped:
                log.info("PILOT: в service/ не попали: %s (пилот эти файлы не формирует).", ", ".join(skipped))
            self._artifact.write_report(self._pilot_report_text(summary, verdict, result))
            self._artifact.write_files_list()
        except OSError as exc:
            log.warning("PILOT: артефакт пилота записан не полностью: %s.", type(exc).__name__)

    def _pilot_report_text(self, summary: RunSummary, verdict: str, result: str) -> str:
        """Итог пилота для run/summary.md: вердикт, счётчики карт, уборка. Адресов и токенов нет."""
        lines = [
            f"# Итог пилота {self.run_id}",
            "",
            f"- результат: {verdict}",
        ]
        if verdict == "not_ready":
            lines.append(f"- причина: {result}")
        lines += [
            f"- карт арендовано: {summary.cards_rented}",
            f"- уничтожено карт: {summary.destroyed_cards}",
            f"- потрачено, USD: {summary.spent_usd:.4f}",
            f"- уборка: {'выполнена' if self.cleanup_ok else 'НЕ ПОДТВЕРЖДЕНА, проверьте Vast.ai'}",
            f"- код завершения: {summary.exit_code}",
        ]
        return "\n".join(lines) + "\n"

    def _probe_pilot(self, base: str) -> tuple[Optional[int], Optional[str]]:
        """GET PILOT_PROBE_PATH на порту ComfyUI. Возвращает (код HTTP, None) или (None, класс ошибки).

        Класс ошибки — из словаря ssh_probe (connect_refused, connect_timeout, unknown). Текст исключения
        не возвращается: в нём может быть адрес. Тело ответа не читается и не логируется.
        """
        try:
            resp = self._http.get(base + PILOT_PROBE_PATH, timeout=PILOT_PROBE_TIMEOUT_SEC)
        except httpx.HTTPError as exc:
            return None, _pilot_error_class(exc)
        return resp.status_code, None

    def _probe_pilot_tunnel(self, slot) -> tuple[Optional[int], Optional[str]]:
        """Проба /system_stats через SSH-туннель к 127.0.0.1 карты: ComfyUI слушает только loopback (SPEC 8.5).

        Ключ и адрес SSH берутся так же, как у SSH-диагностики (VAST_SSH_KEY, адрес и порт слота). Туннель живёт
        только на время одной пробы и закрывается при любом исходе. Внешний порт Vast сюда не передаётся.
        Возвращает то же, что _probe_pilot; локальный порт туннеля и адрес карты в результат и в журнал не попадают.
        """
        key = os.environ.get("VAST_SSH_KEY", "")
        try:
            with ssh_probe.open_tunnel(slot.ssh_host, slot.ssh_port, key, PILOT_HTTP_PORT,
                                       ready_timeout_sec=PILOT_TUNNEL_READY_SEC) as local_port:
                return self._probe_pilot(f"http://127.0.0.1:{local_port}")
        except ssh_probe.TunnelError as exc:
            return None, exc.failure_class

    def _pull_pilot_onstart(self, slot) -> None:
        """Копия /opt/pilot/onstart.log карты пилота в папку карты артефакта (cards/slot<N>_generation<M>/onstart.log).

        Команда фиксированная (ssh_probe.COMMANDS, onstart_log) и идёт тем же SSH-путём, что диагностика.
        Сбой не блокирует запуск: одна строка WARNING с классом ошибки, без адреса и текста ssh.
        """
        if self._artifact is None:
            return
        if not (slot.ssh_host and slot.ssh_port):
            log.warning("PILOT: onstart.log не скопирован: адрес SSH карты неизвестен.")
            return
        try:
            res = ssh_probe.run_probe(slot.ssh_host, slot.ssh_port, os.environ.get("VAST_SSH_KEY", ""), "onstart_log")
            if not res.ok:
                log.warning("PILOT: onstart.log не скопирован: %s.", res.failure_class)
                return
            self._artifact.card_onstart_log(slot, res.output)
            log.info("PILOT: onstart.log скопирован в артефакт, %d символов.", res.output_length)
        except Exception as exc:  # копия лога не должна мешать уборке
            log.warning("PILOT: onstart.log не скопирован: %s.", type(exc).__name__)

    # --- промпты -------------------------------------------------------------
    def _generate(self, needed: list) -> list:
        if getattr(self, "i2v_mode", False):
            dist_path = Path(self._artifact.root) / DISTRIBUTION_FILENAME if getattr(self, "_artifact", None) else None
            run = build_i2v_prompts(
                needed,
                segments=self.segments,
                photo_cfg=self._i2v_photo_cfg(),
                photo_profile=self._i2v_photo_profile(),
                video_cfg=self._i2v_video_cfg(),
                video_profile=self._i2v_video_profile(),
                timing=self._i2v_timing(),
                transport=self.gemini_transport,
                gemini_options=self.gemini_options,
                prompts_path=self.prompts_path,
                distribution_path=dist_path,
                intro_seconds=getattr(self, "intro_seconds", 180.0),
                intro_video_percent=getattr(self, "intro_video_percent", 70.0),
                after_intro_video_percent=getattr(self, "after_intro_video_percent", 10.0),
                total_video_percent=getattr(self, "total_video_percent", None),
                after_half_video_percent=getattr(self, "after_half_video_percent", None),
                min_anim_sec=getattr(self, "min_anim_sec", 2.5),
                score_workers=_value_workers(self.gemini_transport, self.gemini_options),
            )
        else:
            # один конвейер для видео и фото (prompt_pipeline.build_prompts); проверку вызывает тот же путь
            run = build_prompts(
                needed, segments=self.segments, photo_nums=self._photo_nums, cfg=self.cfg, profile=self.profile,
                timing=self.timing_params, photo_profile=self.photo_profile, photo_cfg=self.photo_prompt_cfg,
                transport=self.gemini_transport, gemini_options=self.gemini_options, prompts_path=self.prompts_path)
        self._state = run.state
        self._prompts = self._state.setdefault("prompts", {})
        ready = run.ready
        self._prompt_abort = run.abort
        for n in needed:
            if n not in ready:
                self._failed.add(n)
                self._mark(n, "failed")
        # предупреждение только для нехватки без жёсткой ошибки; при жёсткой ошибке итог — строка об остановке
        if run.abort is None and len(ready) < len(needed):
            log.warning("Без готового промпта осталось клипов: %d.", len(needed) - len(ready))
        return ready

    def _lock_state(self) -> threading.RLock:
        """Блокировка общего состояния. Создаётся лениво: объекты без __init__ (тесты) тоже получают её."""
        lock = self.__dict__.get("_state_lock")
        if lock is None:
            lock = threading.RLock()
            self._state_lock = lock
        return lock

    def _upload_q(self) -> "queue.Queue":
        """Очередь фоновой выгрузки; создаётся лениво по тем же причинам, что и блокировка."""
        q = self.__dict__.get("_upload_queue")
        if q is None:
            q = queue.Queue()
            self._upload_queue = q
        return q

    def _save_state(self) -> None:
        with self._lock_state():
            try:
                go.atomic_write_json(self.prompts_path, self._state)
            except OSError as exc:
                log.warning("Не удалось сохранить файл промптов %s: %s: %s.",
                            self.prompts_path, type(exc).__name__, exc)

    def _mark(self, num: int, status: str) -> None:
        with self._lock_state():
            entry = self._prompts.get(str(num))
            if isinstance(entry, dict):
                entry["render_status"] = status
                self._save_state()

    # --- основной цикл -------------------------------------------------------
    def _render_inflight(self) -> int:
        # незавершённые клипы на картах, включая задачи в буфере (не только выполняющиеся); без выгрузки
        return sum(len(s.tasks) for s in list(self._slots.values()))

    def _pending_uploads_count(self) -> int:
        with self._lock_state():
            return getattr(self, "_pending_uploads", 0)

    def _active_download_count(self) -> int:
        with self._lock_state():
            threads = getattr(self, "_clip_download_threads", None)
            if not threads:
                return 0
            alive = [t for t in threads if t.is_alive()]
            self._clip_download_threads = alive
            return len(alive)

    def _inflight(self) -> int:
        # A2: клипы, скачиваемые/ожидающие GitHub Release, тоже незавершённая работа: цикл не выходит раньше
        return self._render_inflight() + self._pending_uploads_count() + self._active_download_count()

    @property
    def _queue(self) -> deque:
        """Видеоочередь под прежним именем: тесты и прежний код читают и задают её без изменений."""
        return self._video_queue

    @_queue.setter
    def _queue(self, value) -> None:
        self._video_queue = value

    def _queue_for_role(self, role: str) -> deque:
        # объект может быть построен без __init__ (тесты): читаем очереди с запасным значением;
        # если очереди фото нет, клип идёт в видеоочередь, как при отсутствии photo_profile
        photo = getattr(self, "_photo_queue", None)
        video = getattr(self, "_video_queue", None)
        return photo if role == "photo" and photo is not None else video

    def _queue_of(self, num: int) -> deque:
        # номера фото читаются с запасным значением: без них все номера идут в видеоочередь (как при __init__)
        photo_nums = getattr(self, "_photo_nums", frozenset())
        photo = getattr(self, "_photo_queue", None)
        video = getattr(self, "_video_queue", None)
        if previews.is_preview_num(num):
            return photo if photo is not None else video  # превью всегда в очереди фото (повтор тоже)
        if getattr(self, "i2v_mode", False):
            phase2 = getattr(self, "_i2v_phase2_nums", frozenset())
            if num in phase2:
                return video if video is not None else photo
            return photo if photo is not None else video
        return photo if num in photo_nums and photo is not None else video

    def _profile_for_role(self, role: str) -> str:
        # профили читаются с запасным значением: без __init__ фото-профиля нет, видеопрофиль — по умолчанию
        if getattr(self, "i2v_mode", False):
            if role == "photo":
                return self._i2v_photo_profile()
            return self._i2v_video_profile()
        photo_profile = getattr(self, "photo_profile", None)
        if role == "photo" and photo_profile:
            return photo_profile
        return getattr(self, "profile", None) or DEFAULT_MODEL_PROFILE

    def _next_role(self, now: float) -> str:
        """Роль новой карты: первые карты по плану plan_card_roles, дальше по длине очередей."""
        if getattr(self, "i2v_mode", False):
            return "photo" if self._photo_queue else "video"
        if self.photo_profile is None:
            return "video"
        if self._role_plan is None:
            if self._split is None:
                # распределение ещё не известно: план не фиксируем, иначе он построится по пустым очередям;
                # возвращаем запасное значение по длине очередей, план будет построен при следующем вызове
                return "photo" if len(self._photo_queue) >= len(self._video_queue) else "video"
            n = self._desired(now)
            # роли плана берём из распределения (self._split), а не из очередей: фото может быть ещё не в очереди
            photo_on = bool(self._photo_nums) if self.photo_profile else False
            video_on = bool((self._split or {}).get("video", []))
            self._role_plan = ([t[0] for t in plan_card_roles(n, photo_on, video_on)]
                               if n >= 1 and (photo_on or video_on) else [])
        if self._plan_idx < len(self._role_plan):
            return self._role_plan[self._plan_idx]
        if not self._photo_queue and not self._video_queue and not (self._split or {}).get("photo"):
            return "video"  # исправление P2: обе очереди пусты и фото в распределении нет: карта берёт видео, не фото
        return "photo" if len(self._photo_queue) >= len(self._video_queue) else "video"

    def _stack_of(self, num: int) -> tuple:
        """Ключ стека клипа: отсортированный кортеж refs из prompts.json; () без поля или при некорректном поле."""
        refs = _entry_refs(self._prompts.get(str(num)))
        return tuple(sorted(refs)) if _valid_refs(refs) else ()

    def _refs_enabled_for_role(self, role: str) -> bool:
        """Профиль роли карты принимает референсы (refs_enabled в profile.yaml, без имён ниш)."""
        return profile_refs_enabled(self._profile_for_role(role))

    def _work(self, ready: list) -> None:
        # A2: фоновый поток выгрузки живёт на время цикла; при любом выходе дозаливаются все скачанные клипы
        self._start_upload_thread()
        try:
            self._work_loop(ready)
        finally:
            self._stop_upload_thread()

    def _is_i2v_clip(self, num: int) -> bool:
        entry = self._prompts.get(str(num))
        return isinstance(entry, dict) and entry.get("i2v") is True

    def _has_pending_phase1_i2v(self) -> bool:
        if not getattr(self, "i2v_mode", False):
            return False
        with self._lock_state():
            if getattr(self, "_pending_i2v_uploads", None):
                return True
            for num in self._photo_queue:
                if self._is_i2v_clip(num):
                    return True
            for s in list(self._slots.values()):
                if s.role == "photo" and any(self._is_i2v_clip(t.num) for t in s.tasks):
                    return True
        return False

    def _record_i2v_fallback(self, num: int, reason: str) -> None:
        """Фиксирует откат клипа на уже выгруженное фото N.png после провала I2V."""
        with self._lock_state():
            if not hasattr(self, "_i2v_fallback_photos") or not isinstance(self._i2v_fallback_photos, set):
                self._i2v_fallback_photos = set()
            self._i2v_fallback_photos.add(num)
            self._done.add(num)
            entry = self._prompts.get(str(num))
            if isinstance(entry, dict):
                entry["video_render_status"] = "fallback_photo"
                entry["render_status"] = "done"
                self._save_state()
        log.warning("%s: I2V не удался (%s); оставлено фото %d.png (fallback_photo).",
                    self._clip_label(num), reason, num, extra=KEY_EVENT_EXTRA)

    def _init_i2v_queues(self, ready: list) -> None:
        """Распределяет готовые промпты I2V по очередям фазы 1 (фото) и фазы 2 (видео, при resume)."""
        uploader = getattr(self, "_uploader", None)
        done_photos = getattr(uploader, "done_photos", set()) if uploader is not None else set()
        done_videos = getattr(uploader, "done_videos", set()) if uploader is not None else set()
        photo_ready = []
        video_ready = []
        if not hasattr(self, "_i2v_phase2_nums") or not isinstance(self._i2v_phase2_nums, set):
            self._i2v_phase2_nums = set()
        for n in ready:
            if n in done_videos:
                self._done.add(n)
                continue
            entry = self._prompts.get(str(n))
            is_i2v = isinstance(entry, dict) and entry.get("i2v") is True
            if n in done_photos:
                if not is_i2v:
                    self._done.add(n)
                    continue
                if _video_prompt_ready(entry):
                    cache_dest = self._photos_cache_dir() / f"{n}.png"
                    ok = cache_dest.is_file()
                    if not ok and uploader is not None and hasattr(uploader, "download_clip_asset"):
                        try:
                            uploader.download_clip_asset(f"{n}.png", cache_dest)
                            ok = cache_dest.is_file()
                        except Exception as exc:
                            log.warning("Не удалось скачать %d.png из Release при resume (%s): повторим рендер фото.",
                                        n, exc)
                    if ok:
                        self._i2v_phase2_nums.add(n)
                        video_ready.append(n)
                        continue
                    photo_ready.append(n)
                else:
                    self._record_i2v_fallback(n, "видео-промпт не готов")
            else:
                photo_ready.append(n)
        self._photo_nums = set(photo_ready)
        self._video_queue = deque(group_by_stack(video_ready, self._stack_of))
        self._photo_queue = deque(group_by_stack(photo_ready, self._stack_of))
        self._photo_queue.extend(self._preview_order)

    def _work_loop(self, ready: list) -> None:
        if getattr(self, "i2v_mode", False):
            self._init_i2v_queues(ready)
        else:
            # очереди по ролям клипов (STEP 7, блок B2): фото — только при photo_profile, иначе всё видео
            self._photo_nums = set((self._split or {}).get("photo", [])) if self.photo_profile else set()
            # задачи одного стека (refs из prompts.json) идут подряд; номера клипов не меняются
            self._video_queue = deque(group_by_stack([n for n in ready if n not in self._photo_nums], self._stack_of))
            self._photo_queue = deque(group_by_stack([n for n in ready if n in self._photo_nums], self._stack_of))
            # превью идут в самый конец очереди фото, после всех обычных фото; видеоочередь не меняется
            self._photo_queue.extend(self._preview_order)
        drain_since: Optional[float] = None
        while True:
            self._tick_429 = set()  # новый обход: карты с 429 на прошлом обходе снова доступны
            if self._stop.is_set():
                # сигнал остановки: новых поисков и аренд нет, дозаливки нет; карты уничтожает _cleanup
                # по метке запуска (как kill-cards) и закрывает их записи бюджета
                log.error("Получен сигнал остановки: новые поиски и аренды не запускаются, "
                          "арендованные карты уничтожаются.")
                self._scan_abort("сигнал остановки")
                break
            now = self.clock()
            deadline_hit = (now - self._t0) >= self._deadline_sec
            if deadline_hit and drain_since is None:
                drain_since = now
                self.deadline_reached = True
                log.warning("Достигнут срок job (%d мин): новые клипы не берём, дозаливаем начатое.",
                            self.job_deadline_min)
                self._scan_abort("срок job")
            if not self.budget_exceeded and self.budget.is_exceeded(now):
                self.budget_exceeded = True
                log.error("Бюджет исчерпан: снимаем все карты, новые не арендуем.")
                for slot in list(self._slots.values()):
                    self._retire(slot, "бюджет исчерпан")
            if (self._oom_stopped or self._fail_fast_stopped) and drain_since is None:
                drain_since = now  # нехватка видеопамяти или fail-fast: начатое дозаливаем, новых клипов нет
            stopping = deadline_hit or self.budget_exceeded or self._oom_stopped or self._fail_fast_stopped

            for slot in list(self._slots.values()):
                self._step_slot(slot, now, stopping)
            # нехватка видеопамяти или fail-fast на этом обходе: аренды и новые клипы в этом же обходе не нужны
            stopping = stopping or self._oom_stopped or self._fail_fast_stopped
            # уровни 2..MAX буфера: после того как каждая готовая карта получила первую задачу
            self._dispatch_levels(now, stopping)
            self._pull_due_logs(now)
            self._pull_silent_vast_logs(now)
            self._heartbeat(now)

            inflight = self._inflight()
            if stopping:
                if inflight == 0:
                    break
                if drain_since is not None and now - drain_since >= self.drain_grace:
                    log.error("Время дозаливки вышло: незавершённых клипов %d.", inflight)
                    break
            else:
                if not self._video_queue and not self._photo_queue and inflight == 0:
                    break
                self._maybe_rent(now)
                if self._rent_exhausted and not self._slots:
                    break  # лимит запросов аренды исчерпан, активных карт нет: завершаем (rent_error)
                if self._budget_blocked and not self._slots:
                    log.error("Бюджет не позволяет арендовать карту, активных карт нет: завершаем.")
                    break
            self._sleep(self._loop_sleep())

    def _loop_sleep(self) -> float:
        """Пауза обхода: task_poll, пока у готовой карты есть задачи; иначе poll_interval (Vast, аренда, heartbeat)."""
        task_poll = getattr(self, "_task_poll", self.poll_interval)
        if any(s.tasks for s in self._slots.values() if s.state == "ready"):
            return min(self.poll_interval, task_poll)
        return self.poll_interval

    def _dispatch_levels(self, now: float, stopping: bool) -> None:
        """Уровни буфера 2..MAX по всем готовым картам: сначала каждая карта получает k-ю задачу, потом (k+1)-ю.

        Уровень 1 (первая задача пустой карты) выполняет _step_slot. Карта с 429 на этом обходе пропускается.
        """
        if stopping:
            return
        blocked = getattr(self, "_tick_429", set())
        base_depth = getattr(self, "max_card_queue_depth", MAX_CARD_QUEUE_DEPTH)
        max_depth = max(base_depth, 12) if (getattr(self, "photo_profile", None) or getattr(self, "i2v_mode", False)) else base_depth
        for depth in range(2, max_depth + 1):
            if not self._video_queue and not self._photo_queue:
                return
            for slot in list(self._slots.values()):
                if self._slots.get(slot.index) is not slot or slot.state != "ready":
                    continue
                slot_depth = max(base_depth, 12) if slot.role == "photo" else base_depth
                if depth > slot_depth:
                    continue
                if slot.index in blocked or len(slot.tasks) != depth - 1:
                    continue
                if not self._queue_for_role(slot.role):
                    continue
                self._dispatch(slot, now)

    # --- аренда --------------------------------------------------------------
    def _desired(self, now: float) -> int:
        remaining = len(self._video_queue) + len(self._photo_queue) + self._render_inflight()
        if remaining <= 0:
            return 0
        with self._lock_state():
            if self._video_queue and getattr(self, "_video_durations", None):
                durs = list(self._video_durations)
            elif self._photo_queue and getattr(self, "_photo_durations", None):
                durs = list(self._photo_durations)
            else:
                durs = list(self._durations)
        avg = sum(durs) / len(durs) if durs else self.render_estimate
        time_left = max(1.0, self._deadline_sec - (now - self._t0))
        need = math.ceil(remaining * avg / (time_left * 0.8))
        return max(1, min(self.max_cards, need, remaining))

    # --- окно сбора цен (SPEC 8.2, v0.6) ---------------------------------------
    def _scan_wanted(self) -> bool:
        # окно только для прерываемой аренды (ставка bid меняется); при on-demand цена фиксирована
        return (not self.pilot and self.offer_filter.interruptible and not self._scan_done
                and self._cards_rented == 0 and self.scan_sec > 0)

    def _scan_open(self, now: float) -> None:
        self._scan_started = now
        self._scan_next = now
        self._scan_end = now + self.scan_sec
        log.info("Окно сбора цен открыто: %d с, шаг опроса %d с, до первой аренды.",
                 int(self.scan_sec), int(self.scan_step), extra=KEY_EVENT_EXTRA)

    def _scan_step_if_due(self, now: float) -> bool:
        """True — если шаг опроса выполнен и пробы записаны."""
        if now < self._scan_next:
            return False
        self._scan_steps += 1
        step_no = self._scan_steps
        # график без накопления дрейфа: следующий шаг через scan_step от запланированного времени
        self._scan_next = max(self._scan_next + self.scan_step, now)
        try:
            offers = self.vast.search_offers(self.offer_filter)
        except VastError as exc:
            self._scan_failed += 1
            log.warning("Окно сбора цен, шаг %d: поиск не удался: %s", step_no, exc)
            return False
        record_scan_samples(self._scan_hist, offers)
        cheapest = min((o.price_per_hr for o in offers), default=None)
        log.info("Окно сбора цен, шаг %d (через %.0f с): найдено %d, минимальная цена %s, "
                 "накоплено уникальных %d.",
                 step_no, now - self._scan_started, len(offers),
                 f"{cheapest:.4f} USD/ч" if cheapest is not None else "нет",
                 len(self._scan_hist), extra=KEY_EVENT_EXTRA)
        return True

    def _stable_ranking(self) -> list:
        return rank_stable_offers(self._scan_hist, self.stable_min_price, self.stable_max_spread)

    def _scan_close(self, now: float) -> list:
        self._scan_done = True
        pool = self._stable_ranking()
        self._scan_hist = {}
        cheapest = pool[0].price_per_hr if pool else None
        log.info("Окно сбора цен закрыто: %.0f с, шагов %d (неуспешных %d), стабильных предложений %d, "
                 "минимальная цена %s.",
                 now - self._scan_started, self._scan_steps, self._scan_failed, len(pool),
                 f"{cheapest:.4f} USD/ч" if cheapest is not None else "нет", extra=KEY_EVENT_EXTRA)
        return pool

    def _scan_abort(self, reason: str) -> None:
        if self._scan_started is None or self._scan_done:
            return
        self._scan_done = True
        self._scan_hist = {}
        log.error("Окно сбора цен прервано (%s): до первой аренды не дошло, карта в этом окне не арендуется.",
                  reason)

    def _maybe_rent(self, now: float) -> None:
        if self._budget_blocked or self._rent_exhausted or now < self._next_rent:
            return
        offers = None  # список окна передаётся только первой аренде запуска
        if self._scan_wanted():
            if self._scan_started is None:
                self._scan_open(now)
            if now < self._scan_end:
                self._scan_step_if_due(now)
                return
            # окно закрыто: если стабильных предложений нет, ждём scan_step_sec и проверяем снова, не останавливаясь
            if self._scan_waiting and not self._scan_step_if_due(now):
                return
            if not self._stable_ranking():
                self._scan_waiting = True
                log.warning("Стабильных предложений нет (проб по %d предложениям), жду %d с и проверю снова.",
                            len(self._scan_hist), int(self.scan_step))
                return
            offers = self._scan_close(now)
        while len(self._slots) < self._desired(now):
            # очередей клипов нет: карта не арендуется (буферные клипы уже у карт); окно цен выше не меняется
            if len(self._video_queue) + len(self._photo_queue) == 0:
                break
            role = self._next_role(now)
            vq_len, pq_len = len(self._video_queue), len(self._photo_queue)  # очереди на момент выбора роли
            res = self._rent_one(now, offers, role=role)
            if res == "ok":
                # одна строка журнала на созданную карту; при повторе аренды карты нет и строки нет
                log.info("роль карты %d: %s; очередь видео %d, фото %d; план роли по распределению: photo_on=%s, video_on=%s",
                         self._plan_idx + 1, role, vq_len, pq_len,
                         bool(self._photo_nums) if self.photo_profile else False,
                         bool((self._split or {}).get("video", [])))
                self._plan_idx += 1
            offers = None  # остальные аренды этого же прохода идут обычным поиском (без паузы)
            if res in ("stop", "exhausted"):
                return
            if res == "retry":
                self._next_rent = now + self._next_wait
                return
            if res == "budget":
                self._budget_blocked = True
                return

    def _note_excluded(self, listed: list) -> None:
        """Одна строка в лог на запуск о предложениях, отброшенных по постоянному списку."""
        if self._excluded_logged:
            return
        self._excluded_logged = True
        ids = sorted({o.machine_id for o in listed})
        log.warning("Предложения отброшены по постоянному списку плохих машин (bad_hosts.txt): "
                    "машины %s, предложений в этом поиске %d.",
                    ", ".join(str(i) for i in ids), len(listed))

    def _rent_one(self, now: float, offers: Optional[list] = None, role: str = "video") -> str:
        if self._stop.is_set():
            return "stop"
        if self._rent_requests >= self.max_rent_tries:
            if not self._rent_exhausted:
                log.error("Исчерпан лимит запросов аренды max_rent_tries (%d): новые запросы не отправляются, "
                          "запуск завершается ошибкой аренды (rent_error).", self.max_rent_tries)
            self._rent_exhausted = True
            return "exhausted"
        from_scan = offers is not None  # список окна сбора цен уже получен, поиска не делаем
        if offers is None:
            try:
                offers = self.vast.search_offers(self.offer_filter)
            except VastError as exc:
                log.warning("Поиск предложений Vast не удался: %s", exc)
                self._next_wait = self.rent_retry
                return "retry"
        # постоянный список плохих машин (SPEC 8.2): отсеивается до аренды, по ID машины
        listed = [o for o in offers if o.machine_id in self._excluded_machines]
        if listed:
            self._note_excluded(listed)
            offers = [o for o in offers if o.machine_id not in self._excluded_machines]
        offers = [o for o in offers if o.offer_id not in self._bad_offers and o.offer_id not in self._used_offers
                  and not (o.machine_id and o.machine_id in self._bad_machines)]
        if not offers:
            # нет подходящего непробованного предложения: ждём scan_step_sec и ищем снова (9е-3)
            self._next_wait = self.scan_step
            log.warning("Подходящих предложений Vast нет, повтор позже.")
            return "retry"
        est = self.rent_estimate
        # цена по режиму аренды: бюджет и запрос аренды считаются по одной и той же цене (SPEC 8.2)
        priced = [(o, self._rental_price(o)) for o in offers]
        affordable = [(o, p) for o, p in priced if self.budget.can_afford(p, est, now)]
        if not affordable:
            log.warning("Бюджета не хватает ни на одно предложение (остаток %.4f USD).",
                        self.budget.remaining_budget(now))
            return "budget"
        # лимит max_price_per_hour проверяется до запроса аренды: ставка bid выше лимита — предложение пропускается
        limit = self.offer_filter.max_price
        within = []
        for o, p in affordable:
            if o.is_interruptible and p > limit:
                log.warning("Предложение %d пропущено: ставка bid %.3f USD/ч выше лимита "
                            "max_price_per_hour %.2f USD/ч; аренда не отправлена.", o.offer_id, p, limit)
                continue
            within.append((o, p))
        if not within:
            self._next_wait = self.scan_step  # ни одно предложение не в лимите цены: ждём scan_step_sec (9е-3)
            log.warning("Ни одно подходящее предложение не укладывается в лимит max_price_per_hour "
                        "%.2f USD/ч, повтор позже.", limit)
            return "retry"
        offer, price = within[0]
        if self._stop.is_set():  # сигнал пришёл во время поиска: новая аренда не начинается
            return "stop"
        if self.pilot:
            # пилот: ни токена воркера, ни HF_TOKEN (загрузка весов отключена); порт наружу не публикуется,
            # проба ComfyUI идёт через SSH-туннель к 127.0.0.1 карты (SPEC 8.5)
            env = {
                "GEN_LOG_LEVEL": self.log_level,
                # стоковый путь образа vastai/comfy на Vast не поднимает ComfyUI на 18188 (SPEC 8.5): те же аргументы, что у воркера
                "COMFYUI_ARGS": COMFYUI_ARGS,
                "PORTAL_CONFIG": PILOT_PORTAL_CONFIG,
            }
        else:
            env = {
                "WORKER_TOKEN": self._token,
                "WORKER_BUILD": self.worker_build,  # номер коммита: первая строка логов воркера (SPEC 8.4)
                "WORKER_IDLE_TIMEOUT_MIN": str(self.worker_idle_timeout_min),
                "GEN_LOG_LEVEL": self.log_level,  # тот же уровень, что у запуска (SPEC 10)
                # профиль модели: карта берёт его из окружения, новая модель не требует правок кода
                "MODEL_PROFILE": self._profile_for_role(role),
                # аргументы ComfyUI образа vastai/comfy (SPEC 8.5): порт 18188, без автозапуска браузера
                "COMFYUI_ARGS": COMFYUI_ARGS,
                f"-p {WORKER_HTTP_PORT}:{WORKER_HTTP_PORT}": "1",
            }
            # HF_TOKEN пробрасывается в контейнер для скачивания закрытых моделей LTX-2.5
            # (значение токена не логируется и не печатается).
            hf_token = os.environ.get("HF_TOKEN", "").strip()
            if hf_token:
                env["HF_TOKEN"] = hf_token
        # поле «price» уходит только при прерываемой аренде: ставка bid (та же цена, что в бюджете)
        bid_price = price if offer.is_interruptible else None
        if self._stop.is_set():  # сигнал пришёл после выбора предложения и сборки окружения: аренда не отправляется
            log.info("Аренда не отправлена: получен сигнал остановки.")
            return "stop"
        # запрос аренды считается до отправки; предложение больше не выбирается в этом запуске (9е-3)
        self._rent_requests += 1
        self._used_offers.add(offer.offer_id)
        try:
            inst_id = self.vast.create_instance(
                offer.offer_id, self.docker_image, self.disk_gb, env_vars=env, label=self.label,
                bid_price=bid_price, onstart=self.pilot_start_cmd if self.pilot else self._onstart)
        except VastError as exc:
            # ошибка API при аренде: повтор, как и раньше, через rent_retry_sec и со следующим предложением
            self._bad_offers.add(offer.offer_id)
            self._next_wait = self.rent_retry
            log.warning("Не удалось создать карту по предложению %d: %s", offer.offer_id, exc)
            return "retry"
        self.budget.track_instance_start(inst_id, price, now)
        # слоты нумеруются с 1 (карта 1, карта 2, …) до max_cards; поколение слота растёт с 1
        index = next(i for i in range(1, self.max_cards + 1) if i not in self._slots)
        gen = self._gens.get(index, 0) + 1
        self._gens[index] = gen
        slot = _CardSlot(index, gen, inst_id, offer.machine_id,
                         price, now, offer_id=offer.offer_id,
                         bid_requested=offer.is_interruptible,
                         dph_search=offer.dph_total,
                         role=role, profile=self._profile_for_role(role))
        self._slots[index] = slot
        self._cards_rented += 1
        mode = "прерываемая, ставка bid" if offer.is_interruptible else "обычная"
        log.info("Арендована %s по предложению %d (%s): %.4f USD/ч.",
                 _card_name(slot), offer.offer_id, mode, price, extra=KEY_EVENT_EXTRA)
        if from_scan and self._scan_started is not None:
            log.info("Окно сбора цен: выбрано предложение %d, dph_total %.4f USD/ч, "
                     "загрузка интернета %.1f Мбит/с; от старта окна до аренды %.0f с.",
                     offer.offer_id, offer.dph_total, offer.inet_down_mbps,
                     self.clock() - self._scan_started, extra=KEY_EVENT_EXTRA)
        log.info("%s создана, ждём загрузку образа.", _card_name(slot, cap=True))
        if self._artifact is not None:  # meta.json без ключей и токенов (SPEC 10.4)
            self._artifact.card_meta(slot, {
                "slot": slot.index, "generation": slot.generation, "instance_id": inst_id,
                "machine_id": offer.machine_id, "offer_id": offer.offer_id,
                "price_per_hr": price, "mode": mode, "created_utc": _utc_now(), **self._run_seed_meta()})
        return "ok"

    def _rental_price(self, offer) -> float:
        """Цена карты для бюджета и запроса аренды (SPEC 8.2).

        Прерываемая аренда: ставка bid = min_bid предложения + bid_margin, округлённая до 3 знаков,
        как PRICE в vast_stable_run.sh (round(BID + MARGIN, 3)). Обычная аренда: dph_total предложения.
        """
        if not offer.is_interruptible:
            return offer.price_per_hr
        return round(float(offer.price_per_hr) + self.bid_margin, 3)

    def _retire(self, slot: _CardSlot, reason: str, *, bad: bool = False) -> None:
        log.warning("%s снимается: %s.", _card_name(slot, cap=True), reason)
        self._card_status(slot, f"снята: {reason}")
        self._budget_blocked = False
        tasks = list(slot.tasks)
        # все задачи буфера больше не назначены карте до возврата в очередь (SPEC 8.2): буфер очищается до возврата
        slot.tasks.clear()
        # откат всего буфера без попытки (MAX_ATTEMPTS), и при аварии, и при обычном снятии: вина не в клипе.
        # Обратный порядок сохраняет очерёдность клипов: самый ранний оказывается впереди очереди
        for t in reversed(tasks):
            self._requeue_free(t.num)
        if tasks:
            log.info("Задачи карты возвращены в очередь без попытки: клипы %s.",
                     ", ".join(str(t.num) for t in tasks))
        if bad and slot.machine_id:
            self._bad_machines.add(slot.machine_id)
        try:
            self._dump_before_destroy(slot, budget=LOG_BUDGET_BEFORE_DESTROY_SEC)
        finally:
            # DELETE уходит и тогда, когда логи упали или прерваны (fix 2): уничтожение не ждёт логов
            # стоимость карты фиксируется в момент снятия, независимо от исхода уничтожения (SPEC 8.3).
            # Повторное закрытие невозможно: финальная уборка закрывает только открытые записи.
            try:
                self.budget.track_instance_stop(slot.instance_id, self.clock())
            except BudgetError:
                pass
            try:
                self.vast.destroy_instance(slot.instance_id)
            except VastError as exc:
                log.warning("Не удалось уничтожить %s (машина %s): %s. Стоимость зафиксирована "
                            "на этот момент; уничтожение не подтверждено, карта будет проверена при "
                            "финальной уборке.", _card_name(slot), slot.machine_id, exc)
            else:
                self._destroyed += 1
        self._clear_silent_vast_logs(slot)  # снятая карта больше не опрашивается периодикой: URL сбрасывается
        slot.ssh_host = None  # снятая карта не опрашивается SSH-диагностикой: адрес и порт забываются
        slot.ssh_port = None
        self._slots.pop(slot.index, None)

    def _dump_before_destroy(self, slot: _CardSlot, timeout: float = LOGS_TIMEOUT_SEC,
                             budget: Optional[float] = None) -> None:
        """Логи карты запрашиваются до уничтожения: логи воркера (при известном адресе) и логи Vast.

        Логи Vast берутся, если логов воркера нет (адреса нет, либо GET /logs не удался). Оба пути пробуются
        независимо: сбой одного не пропускает другой. Любая ошибка гасится: уничтожение карты от логов не зависит.
        """
        # budget (сек) — общий предел времени на весь сбор логов перед уничтожением; None = без предела (fix 2, 4a)
        started = self.clock()
        worker_timeout = timeout if budget is None else min(timeout, budget)
        worker_logs = False
        if slot.url:
            try:
                worker_logs = self._pull_card_logs(slot, final=True, timeout=worker_timeout)
            except Exception as exc:  # уничтожение не должно ждать и падать из-за логов
                log.warning("Не удалось получить логи карты %d: %s.", slot.instance_id, type(exc).__name__)
        elif self.pilot:
            # пилот: логов нет ни у воркера, ни через Vast; request_logs не отправляется
            log.info("%s: логи не запрошены (пилот).", _card_name(slot, cap=True))
            return
        else:
            log.info("%s: адрес воркера неизвестен, логи воркера не запрошены; берутся логи Vast.",
                     _card_name(slot, cap=True))
        if not worker_logs:
            # воркер не отдал логи: логи контейнера берутся через Vast (SPEC 8.4)
            # остаток общего бюджета после попытки воркера; без бюджета — как раньше
            left = None if budget is None else max(0.0, budget - (self.clock() - started))
            try:
                self._fetch_vast_logs(slot, budget=left)
            except Exception as exc:  # уничтожение не должно ждать и падать из-за логов
                log.warning("Не удалось получить логи Vast карты %d: %s.", slot.instance_id, type(exc).__name__)

    @staticmethod
    def _vast_logs_retryable(code: Optional[int]) -> bool:
        """Повтор логов Vast в бюджете перед уничтожением: сетевой сбой (код None), 429 и 5xx.

        403 и прочие 4xx повтору не подлежат: ссылка или доступ не изменятся от повтора.
        """
        if code is None:
            return True
        return code == 429 or 500 <= int(code) <= 599

    def _fetch_vast_logs(self, slot: _CardSlot, *, attempts: Optional[int] = None,
                         budget: Optional[float] = None) -> bool:
        """Логи контейнера карты через Vast: PUT request_logs, затем загрузка result_url (SPEC 8.4).

        Вызывается только на путях снятия, где логов воркера нет: нет адреса, молчание хоста, таймаут готовности.
        Повтор при HTTP 4xx/5xx, кроме 403 от request_logs (Правило B: повтора нет): пауза
        _vast_logs_pause, затем новый запрос. Число попыток задаёт конфиг. Адрес result_url не пишется ни в журнал,
        ни в файл; в журнал идут код ответа и размер. Файл пишется замаскированным и с ограничением строк.
        Любая ошибка гасится: снятие карты от логов не зависит.
        """
        if self.pilot:  # пилот не запрашивает логи Vast (request_logs не отправляется)
            return False
        if self._artifact is None:
            log.info("%s: каталог артефакта не задан, логи Vast не запрашиваются.", _card_name(slot, cap=True))
            return False
        if slot.vast_logs_refused:  # Правило B: 403 от request_logs уже получен по этой карте, повторов нет
            return False
        attempts = self._vast_logs_attempts if attempts is None else attempts  # периодический путь: 1 попытка
        raw_path = None
        try:
            fd, raw_path = tempfile.mkstemp(prefix="vast-logs-")
            os.close(fd)
            # budget (сек): предел времени на все попытки и паузы; None — прежнее поведение периодики (fix 4b)
            deadline = None if budget is None else self.clock() + float(budget)
            for attempt in range(1, attempts + 1):
                if deadline is not None and self.clock() >= deadline:
                    break  # бюджет исчерпан: новая попытка не начинается
                code, size, stage = self._vast_logs_attempt(slot, raw_path)
                if code == 200:
                    log.info("%s: логи Vast получены, %d байт, код %s.", _card_name(slot, cap=True), size, code)
                    with open(raw_path, "rb") as fh:
                        raw = fh.read()
                    text = mask_fetched_text(self._mask_remote(raw.decode("utf-8", errors="replace")))
                    self._artifact.card_vast_logs(slot, limit_log_lines(text))
                    return True
                if code == 403 and stage == "request":  # Правило B: 403 на запрос логов — без повтора, карта снимается
                    slot.vast_logs_refused = True
                    log.warning("%s: логи Vast не запрошены, код 403 на запрос логов; повтора нет.",
                                _card_name(slot, cap=True))
                    return False
                log.warning("%s: логи Vast, попытка %d из %d, код %s.",
                            _card_name(slot, cap=True), attempt, attempts, code if code is not None else "нет")
                if deadline is None:
                    if attempt < attempts and self._vast_logs_pause > 0:
                        self._pause_with_heartbeat(self._vast_logs_pause)
                    continue
                # с бюджетом повтор только при сетевом сбое, 429 и 5xx (fix 2, 3b)
                if not self._vast_logs_retryable(code) or attempt >= attempts:
                    break
                left = deadline - self.clock()
                if left <= 0:
                    break
                # пауза не длиннее остатка бюджета (fix 2, 3c; fix 4a)
                self._pause_with_heartbeat(min(LOG_RETRY_PAUSE_BEFORE_DESTROY_SEC, left))
            log.warning("%s: логи Vast не получены после %d попыток.", _card_name(slot, cap=True), attempts)
            return False
        except Exception as exc:  # логи не должны мешать снятию карты
            log.warning("Не удалось получить логи Vast карты %d: %s.", slot.instance_id, type(exc).__name__)
            return False
        finally:
            if raw_path:
                try:
                    os.unlink(raw_path)  # сырой ответ с логами удаляется сразу после разбора
                except OSError:
                    pass

    def _pause_with_heartbeat(self, total: float) -> None:
        """Пауза между попытками логов Vast (F2): та же общая длина, кусками не длиннее VAST_LOGS_PAUSE_SLICE_SEC.

        Файл heartbeat пишет отдельный поток (см. _heartbeat_loop), поэтому пауза его не пишет: тишина файла
        при паузе не возникает, даже если основной цикл занят.
        """
        remaining = float(total)
        while remaining > 0:
            step = min(VAST_LOGS_PAUSE_SLICE_SEC, remaining)
            self._sleep(step)
            remaining -= step

    def _vast_logs_attempt(self, slot: _CardSlot, raw_path: str) -> tuple:
        """Одна попытка: запрос result_url и загрузка в raw_path. Возвращает (код HTTP или None, размер байт, этап).

        Этап: "request" — ошибка на PUT request_logs (код из ответа Vast), "download" — загрузка result_url.
        Сетевой сбой и ошибка разбора ответа дают None. Исключения, не из VastRuntimeError, уходят наружу.
        """
        try:
            url = self.vast.request_logs(slot.instance_id, tail=VAST_LOGS_TAIL_LINES, daemon_logs=False)
        except VastRuntimeError as exc:
            return getattr(exc, "status", None), 0, "request"
        try:
            code = self.vast.download_logs(url, raw_path)
        except VastRuntimeError:
            return None, 0, "download"
        finally:
            url = None  # адрес не держится дольше нужного
        return code, (os.path.getsize(raw_path) if code == 200 else 0), "download"

    def _check_start_failure(self, slot: _CardSlot, prev_status: str, info: InstanceInfo) -> bool:
        """Неудачный старт карты (SPEC 8.2). Возвращает True, если карта снята.

        Судится только после начала старта (вызывающий код проверяет slot.started: «loading» или «created»).
        Признаки, любой из двух:
          - текст статуса (status_msg, строка) содержит маркер START_FAILURE_MARKERS (без учёта регистра,
            по подстроке);
          - статус Vast стал «offline» или «exited».
        Статус «created» сам по себе признаком не является: прогресс («Preparing GPUs...») карту не снимает,
        она ждёт до silent_host_timeout_min. Пустой статус, отсутствующий или нестроковый текст
        признака не дают (fail-closed).
        Снятие идёт через _retire(bad=True): хост и предложение исключаются на весь запуск, отдельного пути нет.
        """
        new_status = info.actual_status
        raw_msg = info.status_msg.strip() if isinstance(info.status_msg, str) else ""
        by_message = bool(raw_msg) and _has_start_marker(raw_msg)
        by_status = new_status in STOPPED_AFTER_START_STATUSES
        if not (by_message or by_status):
            return False
        # маскирование всего текста и сворачивание пробелов (SPEC 0.1)
        text = _one_line(self._mask_remote(raw_msg)) if raw_msg else ""
        detail = f"статус «{prev_status or 'неизвестно'}» → «{new_status or 'неизвестно'}»"
        if text:
            detail += f"; текст: {text}"
        if slot.machine_id:
            host = f"хост {slot.machine_id} исключён из этого запуска"
        else:
            host = "номер хоста неизвестен, исключено только предложение"
        log.error("%s: старт не удался (%s). Карта снимается, %s.",
                  _card_name(slot, cap=True), detail, host)
        if slot.offer_id:
            self._bad_offers.add(slot.offer_id)
        self._retire(slot, START_FAILURE_REASON, bad=True)
        return True

    def _retire_not_found(self, slot: _CardSlot) -> None:
        """Vast не находит карту NOT_FOUND_LIMIT раз подряд (SPEC 8.2, 8.3): снятие как при неудачном старте.

        Хост исключается только на этот запуск (_bad_machines, _bad_offers). bad_hosts.txt не меняется:
        он постоянный и правится вручную.
        """
        log.warning("%s на хосте %s: не найдена в Vast в %d ответах подряд; "
                    "карта снимается, хост исключён из этого запуска.",
                    _card_name(slot, cap=True), slot.machine_id, slot.not_found)
        if slot.offer_id:
            self._bad_offers.add(slot.offer_id)
        self._retire(slot, NOT_FOUND_REASON, bad=True)

    def _check_disk(self, slot: _CardSlot, info: InstanceInfo) -> bool:
        """Размер диска карты после аренды (C2): одна строка в файл на карту; меньше запрошенного — снятие.

        True, если карта снята. Поле размера в ответе не прочитано: строка в файл, карта не снимается.
        Пилот не проверяется (его путь не меняется).
        """
        slot.disk_checked = True
        if self.pilot:
            return False
        actual = info.disk_gb
        if actual is None:
            log.info("%s: размер диска в ответе Vast не прочитан (запрошено %s ГБ).",
                     _card_name(slot, cap=True), self.disk_gb)
            return False
        log.info("%s: диск карты %g ГБ (запрошено %s ГБ).", _card_name(slot, cap=True), actual, self.disk_gb)
        if actual >= self.disk_gb:
            return False
        self._retire(slot, f"диск карты меньше запрошенного: {actual:g} ГБ из {self.disk_gb}", bad=True)
        return True

    def _check_rental_mode(self, slot: _CardSlot, info: InstanceInfo) -> None:
        """Проверка режима после аренды (SPEC 8.2): карта арендована как bid, но Vast не подтвердил is_bid.

        Это ошибка нашего кода или ответа API. Запуск не прерывается; бюджет считается по dph_total,
        min_bid не используется (см. _adopt_vast_price).
        """
        if not slot.bid_requested or info.is_bid is True:
            return
        slot.mode_mismatch = True
        log.error("%s: запрошен bid, Vast вернул is_bid=%s; бюджет считается по dph_total.",
                  _card_name(slot), info.is_bid)

    def _adopt_vast_price(self, slot: _CardSlot, info: InstanceInfo) -> None:
        """Цена карты по ответу Vast (dph_total) вместо цены поиска (SPEC 8.2, бюджет).

        Вызывается один раз на карту, на первом успешном ответе get_instance. Если dph нулевой или
        отсутствует, остаётся цена поиска и пишется одно предупреждение. При несовпадении режима
        (mode_mismatch) запасная цена — dph_total из поиска, но не min_bid. Иначе ставка открытой записи
        бюджета меняется через set_dph: запись одна, стоимость до этого момента сохраняется.
        Лимит бюджета и расчёт резерва не меняются.
        """
        slot.cost_checked = True
        price = info.dph
        if not price > 0 and slot.mode_mismatch and slot.dph_search > 0:
            price = slot.dph_search
        if not price > 0:
            # текст зависит от режима: предупреждение про bid пишется только для прерываемой аренды
            if slot.bid_requested:
                log.warning("%s: Vast не вернул цену (dph_total) ни в ответе, ни в поиске; "
                            "бюджет считается по ставке bid из поиска, проверьте Billing.",
                            _card_name(slot, cap=True))
            else:
                log.warning("%s: Vast не вернул цену (dph_total) ни в ответе, ни в поиске; "
                            "бюджет обычной аренды считается по dph_total из поиска, проверьте Billing.",
                            _card_name(slot, cap=True))
            return
        if not self.budget.set_dph(slot.instance_id, price, self.clock()):
            log.warning("%s: нет записи учёта бюджета, учитывается цена поиска %.4f USD/ч.",
                        _card_name(slot, cap=True), slot.price)
            return
        slot.price = price

    # --- шаг по карте ---------------------------------------------------------
    def _step_slot(self, slot: _CardSlot, now: float, stopping: bool) -> None:
        age = now - slot.created
        # статус у Vast запрашивается один раз на опрос в любом состоянии карты (9е-3). Перебитие ставки
        # проверяется раньше любой логики состояний: перебитая карта не принимается за плохой хост.
        # Запрос Vast идёт не чаще _vast_poll (10 с в проде), хотя обход задач может быть 1 с
        if now - slot.last_vast_poll >= getattr(self, "_vast_poll", 0.0):
            slot.last_vast_poll = now
            info, lookup_exc = self._lookup_status(slot)
        else:
            info, lookup_exc = None, None
        if info is not None and self._is_outbid(info):
            self._retire_outbid(slot)
            return
        if slot.state == "booting":
            # правила (б) зависания и (в) лимита этапа весов (SPEC 8.2)
            reason = self._monitor(slot).check()
            if reason:
                self._retire_bad(slot, reason)
                return
            # Part 4: процесс ComfyUI на карте умер до ответа (comfy_state dead): снимаем сразу, без ожидания 5 мин
            if slot.comfy_state == "dead":
                self._retire(slot, "ComfyUI процесс умер", bad=True)
                return
            # Правило A: воркер отвечает, но ComfyUI на карте не ответил (comfy_alive не стал true) за 5 мин от аренды
            # состояние starting (или без поля) — прежнее правило 5 мин без изменений
            if slot.comfy_checked and not slot.comfy_answered and age >= COMFY_ANSWER_LIMIT_SEC:
                self._retire(slot, "ComfyUI не ответил за 5 мин", bad=True)
                return
            if isinstance(lookup_exc, VastInstanceNotFound):
                # подряд идущие «не найдена» считаются отдельно (SPEC 8.3); остальные ошибки ниже, как раньше
                slot.not_found += 1
                self._warn_card(slot, f"status:{lookup_exc}", "Не удалось получить статус %s: %s",
                                _card_name(slot), lookup_exc, now=now)
                if slot.not_found >= NOT_FOUND_LIMIT:
                    self._retire_not_found(slot)
                    return
            elif lookup_exc is not None:
                self._warn_card(slot, f"status:{lookup_exc}", "Не удалось получить статус %s: %s",
                                _card_name(slot), lookup_exc, now=now)
            if info is not None:
                slot.not_found = 0
                if not slot.cost_checked:
                    self._check_rental_mode(slot, info)
                    self._adopt_vast_price(slot, info)
                if not slot.disk_checked and self._check_disk(slot, info):
                    return
                prev_status = slot.vast_status
                # строка только при смене состояния Vast (загрузка, запуск), не на каждый опрос
                if info.actual_status != slot.vast_status:
                    slot.vast_status = info.actual_status
                    log.info("%s: состояние Vast «%s».", _card_name(slot, cap=True),
                             info.actual_status or "неизвестно", extra=KEY_EVENT_EXTRA)
                    self._card_status(slot, f"состояние Vast «{info.actual_status or 'неизвестно'}»")
                if info.actual_status == "loading":
                    slot.saw_loading = True
                if info.actual_status == "created":
                    slot.saw_created = True
                # признаки неудачного старта судятся только после начала старта (loading или created)
                if slot.started and self._check_start_failure(slot, prev_status, info):
                    return
                if info.actual_status == "exited" or info.intended_status == "stopped":
                    self._retire(slot, "карта остановлена хостом", bad=True)
                    return
                if info.actual_status == "running" and info.public_ip and info.direct_port:
                    slot.url = f"http://{info.public_ip}:{info.direct_port}"
                    self._remember_card_address(info.public_ip, info.direct_port)
                    # готовность только после ответа воркера (не по статусу Vast), SPEC 8.2
                    if self._probe_ready(slot):
                        slot.state = "ready"
                        slot.ready_at = now
                        slot.contacted = True
                        slot.net_fail = 0
                        log.info("%s: healthcheck OK через %.0f с после создания.",
                                 _card_name(slot, cap=True), age)  # подробности в файл
                        self._announce_ready(slot)
                    elif self._track_ready_wait(slot, now):
                        return
            if slot.state == "booting":
                self._log_wait_state(slot, now)
        if not slot.contacted and age >= self._silent_sec:
            log.error("%s: healthcheck не прошёл за %d мин (таймаут).",
                      _card_name(slot, cap=True), int(self._silent_sec // 60))
            self._fetch_vast_logs(slot)  # воркер молчит: логи контейнера через Vast (SPEC 8.4)
            self._retire(slot, f"хост не вышел на связь за {int(self._silent_sec // 60)} мин", bad=True)
            return
        if slot.net_fail >= MAX_NET_FAILS:
            self._retire(slot, "воркер недоступен", bad=True)
            return
        if slot.state == "switching":
            # карта переключается: задач нет, опрос только /health
            self._poll_switch(slot, now)
            return
        if slot.state != "ready":
            return
        if slot.tasks:
            self._poll_task(slot, now)  # опрос каждой задачи буфера
        # карта с задачами в буфере не принимает первую задачу здесь и не переключается, не снимается
        if self._slots.get(slot.index) is not slot or slot.tasks:
            return
        stopping = stopping or self._oom_stopped or self._fail_fast_stopped  # остановка уже на этом шаге: новые клипы не берутся
        if not stopping and self._queue_for_role(slot.role):
            if not slot.accepted and self._accept_timed_out(slot, now):
                return
            self._dispatch(slot, now)  # уровень 1 буфера; уровни 2..MAX — в _dispatch_levels
            return
        # очередь своей роли пуста и задач у карты нет: карта простаивает и переключается на работу другой роли
        if len(slot.tasks) == 0:
            if slot.pending_acks > 0:
                return
            if slot.switch_retry_at > 0:
                if now < slot.switch_retry_at:
                    return
                slot.switch_retry_at = 0.0
                self._start_switch(slot, slot.switch_retry_target, now)
                return
            if getattr(self, "i2v_mode", False):
                if not stopping and slot.role == "photo" and len(self._video_queue) > 0:
                    self._start_switch(slot, "video", now)
                    return
                if not stopping and self._has_pending_phase1_i2v():
                    return
                self._retire(slot, "работы для карты больше нет")
                return
            target = None if stopping else _switch_target(
                slot.role, len(self._video_queue), len(self._photo_queue), self.photo_profile is not None)
            if target is not None:
                self._start_switch(slot, target, now)
                return
            self._retire(slot, "работы для карты больше нет")

    # --- воркер ----------------------------------------------------------------
    def _call(self, slot: _CardSlot, method: str, path: str, payload: Optional[dict] = None):
        try:
            resp = self._http.request(method, slot.url + path, json=payload,
                                      headers=self._headers, timeout=self.http_timeout)
        except httpx.HTTPError as exc:
            raise _WorkerNetError(type(exc).__name__) from None
        if resp.status_code >= 400:
            raise _WorkerHttpError(resp.status_code)
        return resp

    def _note_unimplemented(self) -> None:
        """Портал не проверяется в 6б (SPEC 8.2, 13.1): одна строка на запуск."""
        if self._probe_notes_logged:
            return
        self._probe_notes_logged = True
        log.info("%s.", PORTAL_NOT_IMPLEMENTED)

    def _probe_ready(self, slot: _CardSlot) -> bool:
        """Проверка готовности воркера (SPEC 8.2): только GET /health самого воркера.

        Готовность: /health отвечает JSON с ok == true (воркер выставляет его, когда setup.sh создал файл
        готовности, SPEC 8.1). Порт ComfyUI снаружи оркестратор не проверяет (SPEC 8.5).
        Голый код 200 без ok == true не засчитывается. Сбой связи пишется как «запрос не дошёл».
        """
        self._note_unimplemented()
        return self._probe_health(slot)

    def _probe_health(self, slot: _CardSlot) -> bool:
        name = _card_name(slot, cap=True)
        start = self.clock()
        try:
            resp = self._http.get(slot.url + "/health", headers=self._headers, timeout=PROBE_TIMEOUT_SEC)
        except httpx.HTTPError as exc:
            slot.probe_result = type(exc).__name__
            slot.probe_answered = False
            slot.health_reason = ""
            log.warning("%s: проверка /health: запрос не дошёл (%s).", name, type(exc).__name__)
            return False
        data = self._json(resp)
        slot.probe_result = f"код {resp.status_code}"
        slot.probe_answered = True
        vram = data.get("vram_free")  # видеопамять карты при готовности (worker/server.py, GET /health)
        slot.vram_free = vram if (resp.status_code == 200 and isinstance(vram, int)
                                  and not isinstance(vram, bool)) else 0
        ok = resp.status_code == 200 and data.get("ok") is True
        reason = data.get("reason")
        slot.health_reason = reason if (resp.status_code == 200 and isinstance(reason, str)) else ""
        self._note_comfy_alive(slot, resp.status_code, data)
        body = _one_line(self._mask_remote(resp.text))  # /health короткий: пишется целиком
        log.info("%s: проверка /health: код %d, ответ %s, за %.1f с, %s.", name, resp.status_code,
                 body or "пусто", self.clock() - start, "готов" if ok else "не готов")
        return ok

    def _note_comfy_alive(self, slot: _CardSlot, status_code: int, data: dict) -> None:
        """Правило A: поле comfy_alive из ответа /health. Учитывается только 200; без поля — одна строка на карту."""
        if status_code != 200:
            return
        # comfy_state (Part 4): dead = процесс ComfyUI умер до ответа; строка в лог один раз на карту
        state = data.get("comfy_state")
        if isinstance(state, str):
            slot.comfy_state = state
            if state == "dead" and not slot.comfy_dead_noted:
                slot.comfy_dead_noted = True
                log.warning("Rule A: ComfyUI процесс умер на карте %d (comfy_state dead), карта снимается",
                            slot.instance_id)
        if "comfy_alive" not in data:
            if not slot.comfy_missing_noted:
                slot.comfy_missing_noted = True
                log.warning("Rule A: воркер не отдаёт comfy_alive, карта %d", slot.instance_id)
            return
        slot.comfy_checked = True
        if data.get("comfy_alive") is True:
            slot.comfy_answered = True

    def _log_wait_state(self, slot: _CardSlot, now: float) -> None:
        """Одна строка состояния ожидания воркера на карту не чаще WAIT_LOG_INTERVAL_SEC; после готовности молчит.

        Этапы: booting (адреса ещё нет или воркер отвечает, но готовности нет), без ответа (адрес есть,
        связь с /health не удалась). Без адреса, порта и значений; номер экземпляра Vast не пишется.
        """
        if slot.state != "booting" or now - slot.wait_log_at < WAIT_LOG_INTERVAL_SEC:
            return
        slot.wait_log_at = now
        if slot.url and slot.probe_result and not slot.probe_answered:
            stage = "без ответа"
        else:
            stage = "booting"
        log.info("карта %d поколение %d: ожидание воркера, этап «%s», ждём %d с, последний результат: %s.",
                 slot.index, slot.generation, stage, int(now - slot.created),
                 slot.probe_result or "проверки ещё не было", extra=KEY_EVENT_EXTRA)

    def _announce_ready(self, slot: _CardSlot) -> None:
        """Строка «карта N: воркер готов»: одна на карту, в момент первой готовности (P2)."""
        if slot.ready_announced:
            return
        slot.ready_announced = True
        log.info("карта %d: воркер готов", slot.index, extra=KEY_EVENT_EXTRA)

    def _warn_card(self, slot: _CardSlot, key: str, text: str, *args, now: Optional[float] = None) -> None:
        """Предупреждение по карте (P4): в консоль при первом появлении, дальше не чаще CARD_WARN_REPEAT_SEC.

        key — идентификатор предупреждения без измеряемых значений (байты, секунды), но с identity ошибки
        (тип исключения, код ответа, номер клипа). Другой текст для той же карты — другое предупреждение и
        выводится сразу. Таблица «карта, ключ -> время последней строки в консоли» живёт в памяти запуска.
        Каждый вызов пишется в файл журнала без ограничений: повтор помечен CONSOLE_SKIP_EXTRA.
        """
        when = self.clock() if now is None else now
        table = self.__dict__.setdefault("_card_warn_at", {})
        ident = (slot.index, slot.generation, key)
        last = table.get(ident)
        if last is None or when - last >= CARD_WARN_REPEAT_SEC:
            table[ident] = when
            log.warning(text, *args)
        else:
            log.warning(text, *args, extra=CONSOLE_SKIP_EXTRA)

    def _track_ready_wait(self, slot: _CardSlot, now: float) -> bool:
        """Правило (г), SPEC 8.2: готовность не подтверждена за worker_ready_timeout_min.

        Таймер запускается, когда загрузка весов завершена, или когда строк загрузки нет вовсе
        (тогда таймер идёт от первого адреса карты с public IP). True: карта снята.
        fix 3: при отказе весов (reason weights_failed) карта снимается сразу. Пока воркер отвечает
        без отказа и строк загрузки нет, ожидание весов не идёт по таймеру готовности, а ограничено
        лимитом этапа весов (stage_max_min). Нет ответа (ConnectError) — прежние правила без изменений.
        """
        mon = self._monitor(slot)
        if slot.health_reason == WEIGHTS_FAILED_REASON:
            log.error("%s: загрузка весов не удалась (воркер сообщил причину). Карта снимается, "
                      "хост исключён из этого запуска.", _card_name(slot, cap=True))
            self._retire_bad(slot, WEIGHTS_FAILED_RETIRE)
            return True
        if slot.probe_answered and not mon.seen_start and not mon.stage_done:
            if slot.weights_wait_since is None:
                slot.weights_wait_since = now
            if now - slot.weights_wait_since < self._stage_max_sec:
                return False
            log.error("%s: загрузка весов без строк в GET /logs дольше %d мин. Карта снимается, хост "
                      "исключён из этого запуска.", _card_name(slot, cap=True), int(self._stage_max_sec // 60))
            self._retire_bad(slot, READY_REASON)
            return True
        if slot.ready_wait_since is None and (mon.stage_done or not mon.seen_start):
            slot.ready_wait_since = now
            if not mon.seen_start:
                self._note_weights_source()
        if slot.ready_wait_since is None or now - slot.ready_wait_since < self._ready_sec:
            return False
        # пока строк загрузки весов нет, отсчёт идёт от первого адреса карты, а загрузка может быть дольше
        # (SPEC 8.2, риск). Карта не снимается раньше silent_host_timeout_min от создания
        if not mon.seen_start and now - slot.created < self._silent_sec:
            return False
        log.error("%s: воркер не готов за %d мин: /health не ответил ok=true. Карта снимается, "
                  "хост исключён из этого запуска.", _card_name(slot, cap=True), int(self._ready_sec // 60))
        self._fetch_vast_logs(slot)  # воркер не отдал готовность: логи контейнера через Vast (SPEC 8.4)
        self._retire_bad(slot, READY_REASON)
        return True

    def _note_weights_source(self) -> None:
        """Строки загрузки весов не пришли по GET /logs: один раз на запуск (SPEC 8.2, 13.1 п. 5)."""
        if self._weights_source_noted:
            return
        self._weights_source_noted = True
        log.warning("Строки загрузки весов не получены по GET /logs: правила загрузки весов (SPEC 8.2) "
                    "в этом запуске могут не действовать; см. раздел 13.1.")

    def _accept_timed_out(self, slot: _CardSlot, now: float) -> bool:
        """Правило (д), SPEC 8.2: первая задача не принята за task_accept_timeout_min после готовности."""
        if now - slot.ready_at < self._accept_sec:
            return False
        log.error("%s: задача не принята за %d мин после готовности. Карта снимается, хост исключён "
                  "из этого запуска.", _card_name(slot, cap=True), int(self._accept_sec // 60))
        self._retire_bad(slot, ACCEPT_REASON)
        return True

    # --- heartbeat (SPEC 8.3 а) -----------------------------------------------
    def _heartbeat(self, now: float) -> None:
        """Каждые heartbeat_interval_sec: запрос с токеном к каждой карте с адресом. Файл пишет поток _heartbeat_loop.

        Любой запрос с верным токеном сбрасывает дед-свитч воркера, так что это и есть heartbeat карты.
        Сбой связи пишется в отладочный журнал и на карту не влияет (решают net_fail и таймауты).
        """
        if now - self._last_heartbeat_tick < self._heartbeat_sec:
            return
        self._last_heartbeat_tick = now
        for slot in list(self._slots.values()):
            if not slot.url:
                continue
            slot.last_beat = now
            try:
                resp = self._http.get(slot.url + "/health", headers=self._headers, timeout=PROBE_TIMEOUT_SEC)
            except httpx.HTTPError:
                log.debug("%s: heartbeat: запрос не дошёл.", _card_name(slot, cap=True))
                continue
            if resp.status_code == 200:
                slot.last_ok_utc = _utc_now()

    def _write_heartbeat(self) -> None:
        """Файл heartbeat для наблюдателя (этап 7). Без токенов и без адресов карт (SPEC 0.1)."""
        if getattr(self, "heartbeat_path", None) is None:
            return
        slots = self._card_snapshot()
        if slots is None:
            return  # список карт не удалось скопировать: пропускаем одну запись, следующая идёт по интервалу
        record = {
            "utc": _utc_now(),
            "label": self.label,
            "cards": [
                {"slot": s.index, "generation": s.generation, "instance_id": s.instance_id,
                 "state": s.state, "last_ok_utc": s.last_ok_utc}
                for s in slots
            ],
        }
        try:
            go.atomic_write_json(self.heartbeat_path, record)
        except OSError as exc:
            log.warning("Не удалось записать файл heartbeat: %s.", type(exc).__name__)

    def _card_snapshot(self) -> Optional[list]:
        """Копия списка карт для потока heartbeat (исправление H1).

        Блокировки на состояние карт нет: основной цикл меняет _slots и slot.state без неё, поэтому поток
        берёт копию одним вызовом list(). В CPython он выполняется под GIL без передачи управления, так что
        изменение словаря во время копирования маловероятно; при RuntimeError — ещё одна попытка, затем None.
        Атрибуты карт читаются как есть: состояние — одно строковое поле, его присвоение атомарно.
        """
        for _ in range(2):
            try:
                return list(self._slots.values())
            except RuntimeError:  # словарь изменился во время копирования
                continue
        return None

    def _start_heartbeat_thread(self) -> None:
        """Запуск демон-потока записи heartbeat на время запуска (исправление H1). Без пути файла ничего не делает."""
        if getattr(self, "heartbeat_path", None) is None:
            return
        self._hb_stop.clear()
        self._write_heartbeat()  # первая запись синхронно: файл есть до фазы Gemini (SPEC 8.3 а)
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="heartbeat-writer", daemon=True)
        self._hb_thread.start()
        log.info("Поток heartbeat запущен: запись каждые %d с.", int(self._heartbeat_sec))

    def _heartbeat_loop(self) -> None:
        """Тело потока: записать файл heartbeat, затем ждать интервал; выход по сигналу остановки."""
        while not self._hb_stop.is_set():
            try:
                self._write_heartbeat()
            except Exception as exc:  # поток не должен падать молча: одно предупреждение на запуск
                if not self._hb_error_logged:
                    self._hb_error_logged = True
                    log.warning("Поток heartbeat: запись не удалась: %s.", type(exc).__name__)
            self._hb_stop.wait(self._heartbeat_sec)

    def _stop_heartbeat_thread(self) -> None:
        """Остановка потока heartbeat в конце запуска и итоговая запись файла (исправление H1)."""
        thread = getattr(self, "_hb_thread", None)
        if thread is None:
            return
        self._hb_stop.set()
        thread.join(timeout=HEARTBEAT_JOIN_TIMEOUT_SEC)
        self._hb_thread = None
        self._write_heartbeat()  # итоговая запись в конце запуска
        log.info("Поток heartbeat остановлен.")

    def _lookup_status(self, slot: _CardSlot) -> tuple:
        """Статус карты у Vast: (info, None) или (None, ошибка API). Ошибку разбирает вызывающий."""
        try:
            return self.vast.get_instance(slot.instance_id), None
        except VastError as exc:
            return None, exc

    @staticmethod
    def _is_outbid(info) -> bool:
        """Перебитие ставки (9е-3): is_bid true и карта остановлена (cur_state или intended_status), как в vast_stable_run.sh."""
        raw = info.raw if isinstance(info.raw, dict) else {}
        return info.is_bid is True and (raw.get("cur_state") == "stopped" or info.intended_status == "stopped")

    def _retire_outbid(self, slot: _CardSlot) -> None:
        """Снятие карты при перебитии ставки (9е-3): предложение исключается на этот запуск; хост не исключается,
        bad_hosts.txt не пишется. Клип возвращается в очередь без записи попытки (bad=False): вина не в клипе."""
        if slot.offer_id:
            self._bad_offers.add(slot.offer_id)
        log.warning("%s: ставка bid перебита, предложение %s исключено на этот запуск; bad_hosts.txt не меняется.",
                    _card_name(slot, cap=True), slot.offer_id)
        self._retire(slot, OUTBID_REASON)

    def _retire_bad(self, slot: _CardSlot, reason: str) -> None:
        """Снятие карты по правилам 8.2 (мониторинг, готовность, принятие задачи): хост и предложение
        исключаются только на этот запуск (bad_hosts.txt не пишется)."""
        if slot.offer_id:
            self._bad_offers.add(slot.offer_id)
        self._retire(slot, reason, bad=True)


    @staticmethod
    def _json(resp) -> dict:
        try:
            data = resp.json()
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def _assigned_slot(self, num: int) -> Optional[_CardSlot]:
        """Слот, на котором сейчас назначен клип (состояние assigned, SPEC 8.2); None, если клип free."""
        for slot in list(self._slots.values()):
            if any(t.num == num for t in slot.tasks):
                return slot
        return None

    def _start_switch(self, slot: _CardSlot, target: str, now: float) -> None:
        """Переключение простаивающей карты на профиль другой роли (STEP 7, блок B2, O5). Задач у карты нет."""
        profile = self._profile_for_role(target)
        try:
            self._call(slot, "POST", "/profile", {"profile": profile})
        except _WorkerNetError:
            slot.state = "failed"  # сбой связи при отправке — неудачная попытка переключения
            self._retire(slot, "переключение модели не удалось")
            return
        except _WorkerHttpError as exc:
            if exc.status == 409:
                if slot.switch_retry_count < len(SWITCH_RETRY_DELAYS):
                    delay = SWITCH_RETRY_DELAYS[slot.switch_retry_count]
                    slot.switch_retry_count += 1
                    slot.switch_retry_at = now + delay
                    slot.switch_retry_target = target
                    log.warning(
                        "%s: переключение на роль «%s» отклонено (%s), повтор %d/%d через %.0f с.",
                        _card_name(slot, cap=True), target, exc,
                        slot.switch_retry_count, len(SWITCH_RETRY_DELAYS), delay,
                    )
                    return
                slot.state = "failed"
                log.warning(
                    "%s: переключение на роль «%s» отклонено (%s) после %d попыток.",
                    _card_name(slot, cap=True), target, exc, len(SWITCH_RETRY_DELAYS),
                )
                self._retire(slot, "переключение отклонено")
                return
            slot.state = "failed"
            self._retire(slot, "переключение модели не удалось")
            return
        slot.switch_retry_count = 0
        slot.switch_retry_at = 0.0
        slot.switch_retry_target = ""
        slot.state = "switching"
        slot.switch_role = target
        slot.switch_since = now
        slot.monitor = self._make_monitor(slot, profile)  # монитор переключения: модель целевой роли; закрывается на «переключение завершено»
        log.info("%s: переключение на роль «%s» (профиль «%s») запрошено.",
                 _card_name(slot, cap=True), target, profile, extra=KEY_EVENT_EXTRA)

    def _poll_switch(self, slot: _CardSlot, now: float) -> None:
        """Опрос GET /health во время переключения: ready — роль сменена; refused/failed/таймаут — карта снимается."""
        if now - slot.switch_since >= SWITCH_TIMEOUT_SEC:
            slot.state = "failed"
            self._retire(slot, "переключение модели не удалось")
            return
        try:
            resp = self._http.request("GET", f"{slot.url}/health", headers=self._headers,
                                      timeout=self.http_timeout)
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            slot.net_fail += 1
            return
        slot.net_fail = 0
        switch = data.get("switch") if isinstance(data, dict) else None
        if switch == "ready":
            slot.role = slot.switch_role
            slot.profile = self._profile_for_role(slot.role)
            slot.state = "ready"
            slot.monitor = None  # монитор переключения закрыт
            slot.ready_at = now  # срок принятия первой задачи считается от переключения, а не от первой готовности
            log.info("%s: переключение завершено, роль «%s».", _card_name(slot, cap=True), slot.role,
                     extra=KEY_EVENT_EXTRA)
        elif switch == "refused":
            reason = data.get("switch_reason", "")
            log.warning("%s: переключение отклонено (%s).", _card_name(slot, cap=True), reason or "без причины")
            slot.state = "failed"
            self._retire(slot, "переключение отклонено")
        elif switch == "failed":
            reason = data.get("switch_reason", "")
            log.warning("%s: переключение модели не удалось (%s).", _card_name(slot, cap=True), reason or "без причины")
            slot.state = "failed"
            self._retire(slot, "переключение модели не удалось")
        # idle и switching: ждём следующего опроса

    def _requeue_free(self, num: int) -> None:
        """Клип возвращается в состояние free: в очередь, если он не done, не назначен и уже не в очереди."""
        if num in self._done or num in self._failed or num in self._queue_of(num) or self._assigned_slot(num):
            return
        with self._lock_state():
            if self._attempts.get(num, 0) > 0:
                self._attempts[num] -= 1
            self._queue_of(num).appendleft(num)

    def _fail_clip(self, num: int, reason: str) -> None:
        # A2: состояние общее с фоновой выгрузкой: вся запись под блокировкой (RLock допускает вложенный вызов)
        with self._lock_state():
            self._fail_clip_body(num, reason)

    def _fail_clip_body(self, num: int, reason: str) -> None:
        preview = self._previews.get(num)
        if preview is not None:
            self._fail_preview(preview, reason)
            return
        if num in self._done or self._assigned_slot(num) is not None:
            return  # готовый или назначенный клип не возвращается в очередь
        self._consecutive_clip_failures = getattr(self, "_consecutive_clip_failures", 0) + 1
        if self._consecutive_clip_failures >= 5 and not self._fail_fast_stopped:
            self._fail_fast_stopped = True
            log.error("5 клипов подряд завершились ошибкой, остановка генерации", extra=KEY_EVENT_EXTRA)
        used = self._attempts.get(num, 0)
        if used >= MAX_ATTEMPTS:
            if getattr(self, "i2v_mode", False) and num in getattr(self, "_i2v_phase2_nums", ()):
                self._record_i2v_fallback(num, reason)
                return
            log.error("%s: ошибка: %s", self._clip_label(num), reason, extra=KEY_EVENT_EXTRA)
            self._failed.add(num)
            self._mark(num, "failed")
        else:
            log.warning("Клип %d: неудачная попытка %d из %d (%s), возвращён в очередь.",
                        num, used, MAX_ATTEMPTS, reason)
            if num not in self._queue_of(num):
                self._queue_of(num).append(num)

    def _fail_preview(self, preview, reason: str) -> None:
        """Превью не в счётчиках клипов: повтор в конце очереди фото до MAX_ATTEMPTS, затем статус «ошибка»."""
        used = self._attempts.get(preview.num, 0)
        if used >= MAX_ATTEMPTS:
            preview.status = previews.STATUS_FAILED
            log.error("генерация превью: промпт %d, сид %d: ошибка (%s)", preview.x, preview.y, reason,
                      extra=KEY_EVENT_EXTRA)
            return
        preview.status = previews.STATUS_QUEUED
        log.warning("генерация превью: промпт %d, сид %d: неудачная попытка %d из %d (%s), возвращена в очередь.",
                    preview.x, preview.y, used, MAX_ATTEMPTS, reason)
        if preview.num not in self._photo_queue:
            self._photo_queue.append(preview.num)

    def _prepare_previews(self) -> None:
        """Превью из prompts.txt: проверяются до аренды карт. «выкл» — ничего не делается."""
        count = previews.count_value(self.prompts_count)
        if count == 0:
            return
        if not self.photo_profile:
            raise previews.PreviewInputError("Превью не запускаются: фото-модель выключена (photo_model=none).")
        if not self.prompts_file:
            raise previews.PreviewInputError("Превью запрошены, но файл промптов не задан (prompts_path пуст).")
        specs = previews.load_prompt_specs(self.prompts_file)
        items = previews.build_previews(specs, count)
        self._previews = {item.num: item for item in items}
        self._preview_order = [item.num for item in items]
        log.info("Превью: промптов %d, вариантов на промпт %d, всего генераций %d (фото-модель, "
                 "в конце очереди фото, не входят в покрытие SRT).",
                 len(specs), count, len(items), extra=KEY_EVENT_EXTRA)
        with_refs = [x for x, (_text, refs) in enumerate(specs, 1) if refs is not None]
        if with_refs:
            log.info("Превью с референсами: промпты %s (refs передаются на воркер).",
                     ", ".join(str(x) for x in with_refs), extra=KEY_EVENT_EXTRA)

    def _publish_previews_index(self) -> None:
        """previews_index.txt: в служебный релиз и в артефакт; со всеми деталями по каждому превью."""
        if not self._previews or not self._tmp:
            return
        path = os.path.join(self._tmp, previews.PREVIEW_INDEX_FILENAME)
        items = [self._previews[n] for n in self._preview_order]
        Path(path).write_text(self._mask_remote(previews.index_text(items)), encoding="utf-8", newline="\n")
        if self._artifact is not None:
            self._artifact.service_copy(path, previews.PREVIEW_INDEX_FILENAME)
        try:
            self._uploader.upload_run_file(path)
        except (gp.GeminiRuntimeError, gp.GeminiInputError) as exc:
            log.error("previews_index.txt не выгружен в ФИНАЛ · ГЕНЕРАЦИЯ: %s", self._mask_remote(str(exc)))

    def _clip_label(self, num: int) -> str:
        """Метка клипа в строках начала, готовности и ошибки (P2): номер из missing.txt и место в этом запуске."""
        pos = self.__dict__.get("_run_pos", {}).get(num)
        if pos is None:
            return f"клип {num}"
        return f"клип {num} (в запуске {pos} из {self._total_needed})"

    def _stop_on_out_of_memory(self, slot: _CardSlot, num: int, err: str) -> None:
        """Нехватка видеопамяти при рендере (решение владельца): не повтор и не новая карта, а остановка запуска.

        Клип сразу окончательно неудачен, без повтора на любой карте. Дальше тот же путь, что у срока job:
        новые клипы не берутся и карты не арендуются, начатые дозаливаются, затем уборка по метке,
        закрытие бюджета, отчёт и выгрузка. Строка ERROR одна на запуск; повторные случаи идут только в файл.
        """
        self._failed.add(num)
        self._mark(num, "failed")
        if self._oom_stopped:
            log.info("%s: нехватка видеопамяти (out of memory), запуск уже остановлен.", self._clip_label(num),
                     extra=CONSOLE_SKIP_EXTRA)
            return
        self._oom_stopped = True
        log.error("%s: нехватка видеопамяти на карте (out of memory) при рендере; запуск остановлен, "
                  "новые карты не арендуются. Причина: %s", self._clip_label(num), _one_line(err),
                  extra=KEY_EVENT_EXTRA)
        vram = slot.vram_free
        vram_text = f"{vram / 1024 ** 3:.2f} ГиБ свободно" if vram > 0 else "в /health не сообщалась"
        log.info("%s: видеопамять по /health при готовности карты: %s.", _card_name(slot, cap=True), vram_text,
                 extra=CONSOLE_SKIP_EXTRA)

    def _upload_input_image(self, slot: _CardSlot, num: int, image_path: Path) -> str:
        """Загружает входное изображение N.png на воркер перед POST /task (I2V)."""
        image_name = f"clip_{num}.png"
        data = image_path.read_bytes()
        headers = {
            **self._headers,
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "image/png",
        }
        try:
            resp = self._http.request(
                "POST",
                f"{slot.url}/input_image",
                params={"name": image_name},
                content=data,
                headers=headers,
                timeout=self.http_timeout,
            )
        except httpx.HTTPError as exc:
            raise _WorkerNetError(type(exc).__name__) from None
        if resp.status_code >= 400:
            raise _WorkerHttpError(resp.status_code)
        return image_name

    def _needs_input_image(self, slot: _CardSlot) -> bool:
        if getattr(self, "i2v_mode", False) and slot.role == "video":
            return True
        return load_profile_requires_input_image(self._profile_for_role(slot.role))

    def _dispatch(self, slot: _CardSlot, now: float) -> None:
        with self._lock_state():
            num = self._queue_for_role(slot.role).popleft()
        owner = self._assigned_slot(num)
        if owner is not None or num in self._done:
            # повторный POST /task для назначенного клипа создал бы дубль на воркере (SPEC 8.2, 13.1 п. 3)
            log.warning("Клип %d уже назначен или готов (%s): повторной отправки нет.", num,
                        _card_name(owner) if owner is not None else "готов")
            return
        preview = self._previews.get(num)
        if preview is not None:
            # превью: промпт из prompts.txt как есть (без Gemini, стиля и пресета), кадр фото, случайный сид
            preview.card = _card_name(slot)
            preview.status = previews.STATUS_RUNNING
            payload = {"num": num, "prompt": preview.prompt,
                       "num_frames": PHOTO_NUM_FRAMES, "seed": preview.seed}
            if preview.refs is not None:
                # референсы блока: поле уходит только когда оно есть в файле промптов (старые блоки без изменений)
                payload["refs"] = list(preview.refs)
            elif self._refs_enabled_for_role(slot.role):
                # превью без референсов в профиле с refs: явный пустой список (иначе воркер падает на ref_7..10)
                payload["refs"] = []
            log.info("генерация превью: промпт %d, сид %d", preview.x, preview.y, extra=KEY_EVENT_EXTRA)
        else:
            entry = self._prompts.get(str(num))
            entry = entry if isinstance(entry, dict) else {}
            is_i2v_video = Orchestrator._needs_input_image(self, slot)
            if is_i2v_video:
                with self._lock_state():
                    if not hasattr(self, "_i2v_phase2_nums") or not isinstance(self._i2v_phase2_nums, set):
                        self._i2v_phase2_nums = set()
                    self._i2v_phase2_nums.add(num)
                raw_prompt = entry.get("video_prompt")
                if not isinstance(raw_prompt, str) or not raw_prompt.strip():
                    self._attempts[num] = MAX_ATTEMPTS
                    self._fail_clip(num, "в prompts.json нет корректного video_prompt")
                    return
                num_frames = entry.get("video_num_frames")
                if not isinstance(num_frames, int) or isinstance(num_frames, bool) or num_frames <= 0:
                    self._attempts[num] = MAX_ATTEMPTS
                    self._fail_clip(num, "в prompts.json нет корректного video_num_frames")
                    return
            else:
                raw_prompt = entry.get("prompt")
                if not isinstance(raw_prompt, str) or not raw_prompt.strip():
                    self._attempts[num] = MAX_ATTEMPTS
                    self._fail_clip(num, "в prompts.json нет корректного prompt")
                    return
                num_frames = PHOTO_NUM_FRAMES if slot.role == "photo" else entry.get("num_frames")
                if not isinstance(num_frames, int) or isinstance(num_frames, bool) or num_frames <= 0:
                    # Подставлять значение по умолчанию нельзя: клип сразу считается неудачным.
                    self._attempts[num] = MAX_ATTEMPTS
                    self._fail_clip(num, "в prompts.json нет корректного num_frames")
                    return
            seed = self.seed_base + num
            if self._seed_mode_run_for_role(slot.role):  # Блок 3: профиль роли с seed_mode: run
                run_seed = getattr(self, "_run_seed", None)
                if run_seed is None:
                    self._attempts[num] = MAX_ATTEMPTS
                    self._fail_clip(num, "не задан run_seed для профиля с seed_mode: run")
                    return
                seed = run_seed
            payload = {"num": num, "prompt": raw_prompt,
                       "num_frames": num_frames, "seed": seed}
            if is_i2v_video:
                cache_path = self._photos_cache_dir() / f"{num}.png"
                if not cache_path.is_file():
                    uploader = getattr(self, "_uploader", None)
                    if (uploader is not None and hasattr(uploader, "download_clip_asset")
                            and num in getattr(uploader, "done_photos", ())):
                        with self._lock_state():
                            asset_downloads = self.__dict__.setdefault("_asset_downloads", set())
                            in_flight = num in asset_downloads
                            if not in_flight:
                                asset_downloads.add(num)
                        if not in_flight:
                            def _bg_download_asset(_n=num, _p=cache_path, _u=uploader) -> None:
                                try:
                                    _u.download_clip_asset(f"{_n}.png", _p)
                                except Exception as exc:
                                    log.warning("Не удалось скачать %d.png из Release для I2V: %s", _n, exc)
                                finally:
                                    with self._lock_state():
                                        self.__dict__.setdefault("_asset_downloads", set()).discard(_n)
                            threading.Thread(target=_bg_download_asset, name=f"asset-dl-{num}", daemon=True).start()
                        self._video_queue.append(num)
                        return
                if not cache_path.is_file():
                    self._attempts[num] = MAX_ATTEMPTS
                    self._fail_clip(num, f"в photos_cache нет входного изображения {num}.png")
                    return
                try:
                    input_image_name = self._upload_input_image(slot, num, cache_path)
                except _WorkerNetError as exc:
                    slot.net_fail += 1
                    with self._lock_state():
                        self._queue_for_role(slot.role).appendleft(num)
                    self._warn_card(slot, f"post_input_image:{num}:{exc}",
                                    "Воркер %s не принял изображение клипа %d (сбой связи: %s).",
                                    _card_name(slot), num, exc)
                    return
                except _WorkerHttpError as exc:
                    if exc.status == 429:
                        with self._lock_state():
                            self._queue_for_role(slot.role).appendleft(num)
                        blocked = getattr(self, "_tick_429", None)
                        if blocked is not None:
                            blocked.add(slot.index)
                        return
                    slot.net_fail += 1
                    self._bump_attempts(num)
                    self._fail_clip(num, f"воркер отклонил входное изображение ({exc})")
                    return
                payload["input_image"] = input_image_name
            entry_refs = _entry_refs(entry)
            if entry_refs is not None:
                # референсы задачи: поле уходит на воркер только когда оно есть в prompts.json (старые задачи без изменений)
                if not _valid_refs(entry_refs):
                    self._attempts[num] = MAX_ATTEMPTS
                    self._fail_clip(num, "в prompts.json некорректное поле refs")
                    return
                payload["refs"] = sorted(entry_refs)
            elif self._refs_enabled_for_role(slot.role):
                # профиль с референсами, а у клипа их нет: явный пустой список, воркер уберёт все LoadImage (SPEC 8.1)
                payload["refs"] = []
        try:
            resp = self._call(slot, "POST", "/task", payload)
        except _WorkerNetError as exc:
            slot.net_fail += 1
            with self._lock_state():
                self._queue_for_role(slot.role).appendleft(num)
            self._warn_card(slot, f"post_task:{num}:{exc}", "Воркер %s не принял клип %d (сбой связи: %s).",
                            _card_name(slot), num, exc)
            return
        except _WorkerHttpError as exc:
            if exc.status == 429:
                # воркер занят (backpressure): клип возвращается в начало очереди без попытки и без сбоя карты
                with self._lock_state():
                    self._queue_for_role(slot.role).appendleft(num)
                blocked = getattr(self, "_tick_429", None)
                if blocked is not None:
                    blocked.add(slot.index)  # до следующего обхода этой карте задачи не назначаем
                log.debug("%s: воркер занят (429), клип %d возвращён в очередь без попытки.",
                          _card_name(slot, cap=True), num)
                return
            slot.net_fail += 1
            self._bump_attempts(num)
            self._fail_clip(num, f"воркер ответил {exc}")
            return
        slot.contacted = True
        slot.net_fail = 0
        self._bump_attempts(num)
        data = self._json(resp)
        tid = str(data.get("id") or data.get("task_id") or num)
        slot.tasks.append(_Task(num, tid, now))  # задача встаёт в буфер карты; состояние queued до статуса running
        slot.accepted = True
        # текст промпта не логируем: только длина и короткий SHA-256 (SPEC 0.1)
        prompt = str(payload["prompt"])
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        log.info("Клип %d отправлен: %s (попытка %d, промпт %d симв., sha256 %s).",
                 num, _card_name(slot), self._attempts[num], len(prompt), digest)
        log.info("%s: начало", self._clip_label(num), extra=KEY_EVENT_EXTRA)

    @staticmethod
    def _drop_task(slot: _CardSlot, task: _Task) -> None:
        """Снимает с карты одну задачу (по ссылке), остальные задачи буфера не трогает."""
        slot.tasks[:] = [x for x in slot.tasks if x is not task]

    def _task_timed_out(self, slot: _CardSlot, now: float) -> bool:
        """Таймаут рендера (task_timeout_sec). Выполняющаяся задача — от её старта на карте (running_since).

        Если выполняющихся задач нет, а самая давняя задача ждёт в очереди воркера дольше таймаута,
        воркер считается зависшим; клип при этом не виноват и попытки не теряет. True — карта снята.
        """
        for t in list(slot.tasks):
            if t.running_since is not None and now - t.running_since >= self.task_timeout:
                self._drop_task(slot, t)
                self._fail_clip(t.num, "таймаут рендера")
                self._retire(slot, "воркер завис", bad=True)
                return True
        if slot.tasks and not any(t.running_since is not None for t in slot.tasks):
            oldest = min(slot.tasks, key=lambda t: t.started)
            if now - oldest.started >= self.task_timeout:
                self._retire(slot, "воркер завис", bad=True)
                return True
        return False

    def _poll_task(self, slot: _CardSlot, now: float) -> None:
        """Опрос задач буфера карты (каждый обход, task_poll). Ошибка одной задачи не трогает остальные."""
        if self._task_timed_out(slot, now):
            return
        for t in list(slot.tasks):
            if not any(x is t for x in slot.tasks):
                continue  # задача уже снята в этом обходе
            try:
                resp = self._call(slot, "GET", f"/task/{t.id}")
            except _WorkerNetError:
                slot.net_fail += 1
                return  # связь с картой пропала: остальные задачи — на следующем обходе
            except _WorkerHttpError as exc:
                self._drop_task(slot, t)
                self._fail_clip(t.num, f"статус задачи: {exc}")
                continue
            slot.net_fail = 0
            slot.contacted = True
            data = self._json(resp)
            status = str(data.get("status") or data.get("state") or "").lower()
            if status == "running" or status in _DONE_STATUSES:
                t.state = "running"
                if t.running_since is None:
                    t.running_since = now  # старт на карте: отсюда таймаут рендера
            if status in _DONE_STATUSES:
                self._drop_task(slot, t)
                self._finish_clip(slot, now, task=t)
            elif status in _FAILED_STATUSES:
                self._drop_task(slot, t)
                err = self._mask_remote(str(data.get("error", "")))  # ошибка воркера целиком, полная маска с карты
                if _is_out_of_memory(err):
                    self._stop_on_out_of_memory(slot, t.num, err)
                else:
                    self._fail_clip(t.num, f"воркер сообщил об ошибке: {err}")

    def _download(self, slot: _CardSlot, tid: str, path: str) -> None:
        try:
            with self._http.stream("GET", f"{slot.url}/file/{tid}", headers=self._headers,
                                   timeout=self.http_timeout) as resp:
                if resp.status_code >= 400:
                    raise _WorkerHttpError(resp.status_code)
                with open(path, "wb") as fh:
                    for chunk in resp.iter_bytes():
                        fh.write(chunk)
        except httpx.HTTPError as exc:
            raise _WorkerNetError(type(exc).__name__) from None

    # --- A2: скачивание, ack и фоновая выгрузка в Release -------------------------
    def _bump_attempts(self, num: int) -> None:
        """Счётчик попыток клипа: запись под блокировкой состояния (фоновый поток читает его при отказе)."""
        with self._lock_state():
            self._attempts[num] = self._attempts.get(num, 0) + 1

    def _start_upload_thread(self) -> None:
        """Один фоновый поток выгрузки на запуск: все вызовы ReleaseUploader и gh идут только из него."""
        self._upload_thread = threading.Thread(target=self._upload_worker, name="release-uploader", daemon=True)
        self._upload_thread.start()

    def _upload_worker(self) -> None:
        q = self._upload_q()
        while True:
            item = q.get()
            try:
                if item is None:
                    return
                self._process_upload(item)
            finally:
                q.task_done()

    def _join_download_threads(self) -> None:
        """Дожидается завершения всех фоновых потоков скачивания/ack перед остановкой загрузчика."""
        while True:
            with self._lock_state():
                threads = list(getattr(self, "_clip_download_threads", None) or [])
            alive = [t for t in threads if t.is_alive()]
            if not alive:
                with self._lock_state():
                    if hasattr(self, "_clip_download_threads"):
                        self._clip_download_threads = []
                return
            for t in alive:
                t.join()

    def _stop_upload_thread(self) -> None:
        """Дозаливка перед выходом из _work: None ставится в конец очереди, поэтому все скачанные клипы уходят в Release раньше.

        Ожидание без таймаута: иначе _tmp удалился бы, пока файлы ещё нужны загрузчику. Раз в минуту пишется строка о ходе.
        """
        self._join_download_threads()
        thread = self._upload_thread
        if thread is None:
            return
        q = self._upload_q()
        q.put(None)
        while thread.is_alive():
            thread.join(timeout=UPLOAD_JOIN_LOG_SEC)
            if thread.is_alive():
                log.info("Дозаливка в Release продолжается: клипов в очереди %d.", self._pending_uploads_count())
        self._upload_thread = None
        # поток завершился аварийно: остаток очереди разбирает главный поток, чтобы ничего не потерять
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            try:
                if item is not None:
                    self._process_upload(item)
            finally:
                q.task_done()

    def _enqueue_upload(self, num: int, path: str, duration: float, is_preview: bool, card: str) -> None:
        item = (num, path, duration, is_preview, card)
        with self._lock_state():
            self._pending_uploads += 1  # счётчик растёт ДО постановки: _inflight не отпустит цикл раньше времени
        if getattr(self, "_upload_thread", None) is None:
            # вне _work (прямой вызов, тесты): выгрузка в этом же потоке, как раньше
            self._process_upload(item)
            return
        self._upload_q().put(item)

    @staticmethod
    def _accepts_refresh(uploader) -> bool:
        """Есть ли у upload_clip параметр refresh_links (заглушки в тестах принимают только путь)."""
        try:
            return "refresh_links" in inspect.signature(uploader.upload_clip).parameters
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _accepts_allow_upgrade(uploader) -> bool:
        """Есть ли у upload_clip параметр allow_upgrade (I2V: дозагрузка .mp4 поверх .png)."""
        try:
            return "allow_upgrade" in inspect.signature(uploader.upload_clip).parameters
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _release_download(path: str) -> None:
        """Удаляет скачанный файл и его каталог задачи, если тот уже пуст."""
        try:
            os.unlink(path)
        except OSError:
            pass
        try:
            os.rmdir(os.path.dirname(path))
        except OSError:
            pass

    def _process_upload(self, item: tuple) -> None:
        """Выгрузка одного скачанного клипа. Файл удаляется всегда, счётчик ожидающих уменьшается всегда."""
        num, path, duration, is_preview, card = item
        try:
            self._upload_one(num, path, duration, is_preview, card)
        finally:
            self._release_download(path)
            with self._lock_state():
                pending_i2v = getattr(self, "_pending_i2v_uploads", None)
                if isinstance(pending_i2v, set) and path.lower().endswith(".png"):
                    pending_i2v.discard(num)
                self._pending_uploads -= 1

    def _upload_one(self, num: int, path: str, duration: float, is_preview: bool, card: str) -> None:
        uploader = self._uploader
        i2v = getattr(self, "i2v_mode", False)
        is_photo_file = not is_preview and path.lower().endswith(".png")
        is_video_upgrade = i2v and not is_preview and not is_photo_file
        try:
            if uploader is None:
                raise gp.GeminiRuntimeError("загрузчик Release не открыт")
            if is_preview:
                uploader.upload_preview(path)  # превью в ФИНАЛ · ГЕНЕРАЦИЯ, не в generated_links.txt
            else:
                kwargs = {}
                if self._accepts_refresh(uploader):
                    kwargs["refresh_links"] = False  # файл ссылок обновляется пакетом ниже
                if is_video_upgrade and self._accepts_allow_upgrade(uploader):
                    kwargs["allow_upgrade"] = True
                uploader.upload_clip(path, **kwargs)
        except Exception as exc:
            with self._lock_state():
                self._fail_clip(num, f"не удалось загрузить в Release: {exc}")
            return
        if is_preview:
            with self._lock_state():
                preview = self._previews.get(num)
                if preview is not None:
                    # превью не входит в счётчики клипов (готово/из скольких, ср. время клипа, покрытие SRT)
                    preview.status = previews.STATUS_DONE
                    log.info("генерация превью: промпт %d, сид %d: готово, в итоговом релизе", preview.x, preview.y,
                             extra=KEY_EVENT_EXTRA)
            return
        # пакетное обновление generated_links.txt: после LINKS_REFRESH_EVERY выгруженных клипов
        with self._lock_state():
            self._uploaded_since_links += 1
            refresh_now = self._uploaded_since_links >= LINKS_REFRESH_EVERY
            if refresh_now:
                self._uploaded_since_links = 0
        if refresh_now and hasattr(uploader, "refresh_links"):
            try:
                uploader.refresh_links()
            except Exception as exc:  # сбой ссылок не отменяет уже выгруженный клип
                log.warning("Не удалось обновить generated_links.txt: %s", exc)
        if i2v and is_photo_file:
            with self._lock_state():
                entry = self._prompts.get(str(num))
                is_i2v_entry = isinstance(entry, dict) and entry.get("i2v") is True
                video_ready = is_i2v_entry and _video_prompt_ready(entry)
            if is_i2v_entry and video_ready:
                cache_dest = self._photos_cache_dir() / f"{num}.png"
                tmp_cache = cache_dest.with_suffix(".png.tmp")
                shutil.copyfile(path, tmp_cache)
                os.replace(tmp_cache, cache_dest)
                with self._lock_state():
                    if not hasattr(self, "_i2v_phase2_nums") or not isinstance(self._i2v_phase2_nums, set):
                        self._i2v_phase2_nums = set()
                    self._attempts[num] = 0
                    self._i2v_phase2_nums.add(num)
                    self._video_queue.append(num)
                    pending_i2v = getattr(self, "_pending_i2v_uploads", None)
                    if isinstance(pending_i2v, set):
                        pending_i2v.discard(num)
                    photo_done = len(self._i2v_phase2_nums)
                    photo_total = len(self._photo_nums) if getattr(self, "_photo_nums", None) else self._total_needed
                log.info("Фото %d.png выдано в Release (рендер: %s, %.1f с); клип поставлен в очередь I2V.",
                         num, card, duration)
                log.info("[фото] готово %d из %d (%d%%)",
                         photo_done, photo_total, photo_done * 100 // photo_total if photo_total else 0,
                         extra=KEY_EVENT_EXTRA)
                return
            if is_i2v_entry and not video_ready:
                self._record_i2v_fallback(num, "видео-промпт не готов")
                return
        with self._lock_state():
            if i2v and not is_photo_file:
                entry = self._prompts.get(str(num))
                if isinstance(entry, dict):
                    entry["video_render_status"] = "done"
            self._done.add(num)
            self._consecutive_clip_failures = 0
            self._durations.append(duration)
            if is_photo_file:
                self.__dict__.setdefault("_photo_durations", []).append(duration)
            else:
                self.__dict__.setdefault("_video_durations", []).append(duration)
            self._mark(num, "done")
            log.info("Клип %d выдан в Release (рендер: %s, %.1f с).", num, card, duration)
            total = self._total_needed
            done = len(self._done)
            log.info("%s: готов", self._clip_label(num), extra=KEY_EVENT_EXTRA)
            log.info("[видео] готово %d из %d (%d%%)", done, total, done * 100 // total if total else 0,
                     extra=KEY_EVENT_EXTRA)

    def _finish_clip(self, slot: _CardSlot, now: float, task: Optional[_Task] = None) -> None:
        # без аргумента task берётся текущая задача карты (прежний вызов); с task — конкретная задача буфера
        task = task if task is not None else slot.task
        preview = self._previews.get(task.num)
        if preview is not None:
            name = preview.filename
        else:
            name = f"{task.num}.png" if slot.role == "photo" else clip_filename(task.num, self.width, self.template)
        # имя файла сохраняется (uploader разбирает номер по basename); уникальность даёт каталог задачи
        path = os.path.join(self._tmp, "pending", task.id, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # задача снимается с карты сразу: буфер не ждёт GitHub, её файл учитывается в _pending_uploads
        self._drop_task(slot, task)
        # время рендера от старта на карте (running_since), а не от постановки в буфер
        started_at = task.running_since if task.running_since is not None else task.started
        duration = max(0.0, now - started_at)
        is_preview = preview is not None
        is_photo = slot.role == "photo"
        card_name = _card_name(slot)

        def _bg_download_and_ack() -> None:
            try:
                try:
                    self._download(slot, task.id, path)
                except (_WorkerNetError, _WorkerHttpError) as exc:
                    self._release_download(path)  # частично скачанный файл не нужен
                    with self._lock_state():
                        self._fail_clip(task.num, f"не удалось скачать клип с воркера ({exc})")
                    return
                # файл уже у оркестратора: воркер освобождает диск сразу; сбой ack сам файл не отменяет
                try:
                    self._call(slot, "POST", f"/ack/{task.id}")
                except (_WorkerNetError, _WorkerHttpError):
                    log.warning("Воркер не подтвердил удаление файла %s с диска карты.", name)
                if getattr(self, "i2v_mode", False) and is_photo and not is_preview:
                    with self._lock_state():
                        if self._is_i2v_clip(task.num):
                            if not hasattr(self, "_pending_i2v_uploads") or not isinstance(self._pending_i2v_uploads, set):
                                self._pending_i2v_uploads = set()
                            self._pending_i2v_uploads.add(task.num)
                self._enqueue_upload(task.num, path, duration, is_preview, card_name)
            finally:
                with self._lock_state():
                    slot.pending_acks = max(0, slot.pending_acks - 1)

        with self._lock_state():
            slot.pending_acks += 1
        if getattr(self, "_upload_thread", None) is None:
            _bg_download_and_ack()
        else:
            t = threading.Thread(target=_bg_download_and_ack, name=f"clip-dl-{task.num}", daemon=True)
            with self._lock_state():
                if not hasattr(self, "_clip_download_threads") or not isinstance(self._clip_download_threads, list):
                    self._clip_download_threads = []
                self._clip_download_threads.append(t)
            t.start()

    # --- финал -------------------------------------------------------------------
    def _cleanup(self) -> None:
        # F1 (1): логи и JSON живых карт до уборки по метке, не дольше ARTIFACT_SAVE_LIMIT_SEC
        deadline = self.clock() + ARTIFACT_SAVE_LIMIT_SEC
        for slot in list(self._slots.values()):
            left = deadline - self.clock()
            if left <= 0:
                log.warning("Лимит %d с на сохранение логов исчерпан: карта %d без выгрузки логов.",
                            int(ARTIFACT_SAVE_LIMIT_SEC), slot.instance_id)
                continue
            self._dump_before_destroy(slot, timeout=min(LOGS_TIMEOUT_SEC, left), budget=left)
            self._save_instance(slot)
        try:
            ids = self.vast.destroy_by_label(self.label)
            self._destroyed += len(ids)
            log.info("Уничтожено карт по метке %s: %d.", self.label, len(ids), extra=KEY_EVENT_EXTRA)
        except Exception as exc:  # уборка не должна маскировать исходную ошибку
            self.cleanup_ok = False
            log.error("Не удалось уничтожить карты по метке %s: %s", self.label,
                      exc if isinstance(exc, VastError) else type(exc).__name__)
            if isinstance(exc, VastDestroyError):
                # уничтоженные карты не живут: их учёт закрываем так же, как при обычной уборке
                self._destroyed += len(exc.destroyed_ids)
                self._close_budget_records(exc.destroyed_ids, self.clock())
            return
        now = self.clock()
        for rec in self.budget.summary(now)["breakdown"]:
            if rec["active"]:
                try:
                    self.budget.track_instance_stop(rec["instance_id"], now)
                except BudgetError:
                    pass

    def _log_budget(self) -> None:
        """Одна строка в конце запуска: режим аренды, расход по картам и итог (SPEC 10)."""
        now = self.clock()
        rows = self.budget.summary(now)["breakdown"]
        per_card = ", ".join(f"карта {r['instance_id']}: {r['cost_usd']:.4f} USD" for r in rows)
        mode = "прерываемая (bid)" if self.offer_filter.interruptible else "обычная (on-demand)"
        log.info("Бюджет запуска: режим аренды %s; по картам: %s; всего %.4f USD из лимита %.2f USD.",
                 mode, per_card or "карт не арендовано", self.budget.current_spent(now),
                 self.budget.budget_limit_usd)

    def _close_budget_records(self, instance_ids: list[int], now: float) -> None:
        """Закрывает открытые записи бюджета только у перечисленных карт (те же вызовы, что в уборке)."""
        for rec in self.budget.summary(now)["breakdown"]:
            if rec["active"] and rec["instance_id"] in instance_ids:
                try:
                    self.budget.track_instance_stop(rec["instance_id"], now)
                except BudgetError:
                    pass

    def _card_status(self, slot: _CardSlot, text: str) -> None:
        if self._artifact is not None:
            self._artifact.card_status(slot, text)

    def _save_instance(self, slot: _CardSlot) -> None:
        """JSON экземпляра перед уничтожением (SPEC 8.3 в, 10.2); ошибка не мешает уборке."""
        if self._artifact is None:
            return
        try:
            info = self.vast.get_instance(slot.instance_id)
            self._artifact.card_instance(slot, dict(getattr(info, "raw", None) or {}))
        except Exception as exc:
            log.warning("Не удалось сохранить JSON карты %d: %s.", slot.instance_id, type(exc).__name__)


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


def run_generation(*args, **kwargs) -> RunSummary:
    """Удобная обёртка: создаёт Orchestrator и запускает конвейер."""
    return Orchestrator(*args, **kwargs).run()
