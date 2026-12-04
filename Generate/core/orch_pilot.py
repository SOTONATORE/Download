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



class _PilotMixin:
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

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
