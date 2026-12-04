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


try:
    from .orch_types import *  # noqa: F401,F403
    from .orch_split import *  # noqa: F401,F403
    from .orch_artifacts import *  # noqa: F401,F403
    from .orch_pilot import *  # noqa: F401,F403
    from .orch_pilot import _PilotMixin
    from .orch_logs import _LogsMixin
    from .orch_vast import _VastMixin
    from .orch_dispatch import _DispatchMixin
except ImportError:  # pragma: no cover
    from orch_types import *  # type: ignore  # noqa: F401,F403
    from orch_split import *  # type: ignore  # noqa: F401,F403
    from orch_artifacts import *  # type: ignore  # noqa: F401,F403
    from orch_pilot import *  # type: ignore  # noqa: F401,F403
    from orch_pilot import _PilotMixin  # type: ignore
    from orch_logs import _LogsMixin  # type: ignore
    from orch_vast import _VastMixin  # type: ignore
    from orch_dispatch import _DispatchMixin  # type: ignore

class Orchestrator(_PilotMixin, _LogsMixin, _VastMixin, _DispatchMixin):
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



def run_generation(*args, **kwargs) -> RunSummary:
    """Удобная обёртка: создаёт Orchestrator и запускает конвейер."""
    return Orchestrator(*args, **kwargs).run()
