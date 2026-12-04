from __future__ import annotations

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

class _LogsMixin:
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

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
