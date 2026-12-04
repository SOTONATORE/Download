from __future__ import annotations

try:
    from .orch_split import *  # noqa: F401,F403
except ImportError:
    from orch_split import *  # noqa: F401,F403

try:
    from .orch_pilot import *  # noqa: F401,F403
    from .orch_artifacts import *  # noqa: F401,F403
except ImportError:
    from orch_pilot import *  # noqa: F401,F403
    from orch_artifacts import *  # noqa: F401,F403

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

class _DispatchMixin:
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
            is_i2v_video = getattr(type(self), "_needs_input_image", lambda _t, _c: False)(self, slot)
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

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
