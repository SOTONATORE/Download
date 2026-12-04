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

class _VastMixin:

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

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
