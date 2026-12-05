from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

try:  # пакетный и «плоский» импорт (как в остальных модулях core)
    from .srt_parser import Segment
    from .cues_loader import build_batch_cue_guide, format_segment_cue
    from .model_constants import PRESET_NONE, PROFILE_NAME_PATTERN
    from .frame_rules import rephrase_note  # правило для запрещённых типов кадра (шаг 4)
    from .prompt_check import (PROBLEM_CAMERA_MOTION, find_camera_motion, find_problems,  # проверка промптов (шаг 6)
                           make_problem, problem_ru, rework_remark,
                           CONTENT_HINT_BY_REASON, content_reasons, ethnicity_reasons, ethnicity_hits, RELAXABLE_RULES,
                           CONTENT_REASON_RU, PROBLEM_PEOPLE_COUNT, PROBLEM_ETHNICITY, people_hint, problem_code, problem_label,
                           RulesValues, PEOPLE_LIMIT, EMOTION_VALUES, SUBJECT_SOURCE_VALUES,
                           PROBLEM_MANY_OF_ONE, MANY_OF_ONE_VEHICLES_HINT_EN, animal_plurals_by_count,
                           PROBLEM_REF_TAG, PROBLEM_DUPLICATE_PROMPT, validate_allowed_shot_items,
                           PROBLEM_DANGLING_TEXT, PROBLEM_LETTERING_NOT_IN_SEGMENT, frame_has_lettering)
except ImportError:  # pragma: no cover
    from srt_parser import Segment  # type: ignore
    from cues_loader import build_batch_cue_guide, format_segment_cue  # type: ignore
    from model_constants import PRESET_NONE, PROFILE_NAME_PATTERN  # type: ignore
    from frame_rules import rephrase_note  # type: ignore
    from prompt_check import (PROBLEM_CAMERA_MOTION, find_camera_motion, find_problems,  # type: ignore
                          make_problem, problem_ru, rework_remark,
                          CONTENT_HINT_BY_REASON, content_reasons, ethnicity_reasons, ethnicity_hits, RELAXABLE_RULES,
                          CONTENT_REASON_RU, PROBLEM_PEOPLE_COUNT, PROBLEM_ETHNICITY, people_hint, problem_code, problem_label,
                           RulesValues, PEOPLE_LIMIT, EMOTION_VALUES, SUBJECT_SOURCE_VALUES,
                           PROBLEM_MANY_OF_ONE, MANY_OF_ONE_VEHICLES_HINT_EN, animal_plurals_by_count,
                           PROBLEM_REF_TAG, PROBLEM_DUPLICATE_PROMPT, validate_allowed_shot_items,
                           PROBLEM_DANGLING_TEXT, PROBLEM_LETTERING_NOT_IN_SEGMENT, frame_has_lettering)

try:  # отметка «ключевое событие» для консоли GitHub (см. log_setup.ConsoleFilter)
    from .log_setup import KEY_EVENT_EXTRA
except ImportError:
    try:
        from log_setup import KEY_EVENT_EXTRA  # type: ignore
    except ImportError:  # log_setup тянет vast_client, а тот — httpx; без httpx модуль грузится, значение то же
        KEY_EVENT_EXTRA = {"console_key": True}


try:
    from .gemini_types import (BatchRequest,FIX_BATCH_SIZE,GeminiError,GeminiRuntimeError,GeminiTransport,PromptConfig,PromptResult,REPAIR_ROUNDS,log)
    from .gemini_sentences import (SENTENCE_END_CHARS)
    from .gemini_parse_validate import (TEXTLESS_REWORK_TEXT,_DUP_REASON,_ETHNICITY_REASON,_content_rule_label,_content_slug,_dump_response,_fail_fast_stop,_fail_unfixed,_find_all_problems,_is_clean,_merge_parse_reasons,_num_ranges,_parse_slug,_retry_note,_rework_gate_open,_segment_rule_label,_strip_image_tags_without_refs,_textless_round,_wave_summary,ethnicity_problems,parse_and_validate)
    from .gemini_requests import (_Builder)
    from .gemini_style_check import (_PARSE_PREFIX,_problem_ru_any,_ref_fix_problems,_rework_text)
    from .gemini_transport import (_pool_module)
    from .gemini_rules import (attach_style,preset_text)
except ImportError:  # pragma: no cover
    from gemini_types import (BatchRequest,FIX_BATCH_SIZE,GeminiError,GeminiRuntimeError,GeminiTransport,PromptConfig,PromptResult,REPAIR_ROUNDS,log)  # type: ignore
    from gemini_sentences import (SENTENCE_END_CHARS)  # type: ignore
    from gemini_parse_validate import (TEXTLESS_REWORK_TEXT,_DUP_REASON,_ETHNICITY_REASON,_content_rule_label,_content_slug,_dump_response,_fail_fast_stop,_fail_unfixed,_find_all_problems,_is_clean,_merge_parse_reasons,_num_ranges,_parse_slug,_retry_note,_rework_gate_open,_segment_rule_label,_strip_image_tags_without_refs,_textless_round,_wave_summary,ethnicity_problems,parse_and_validate)  # type: ignore
    from gemini_requests import (_Builder)  # type: ignore
    from gemini_style_check import (_PARSE_PREFIX,_problem_ru_any,_ref_fix_problems,_rework_text)  # type: ignore
    from gemini_transport import (_pool_module)  # type: ignore
    from gemini_rules import (attach_style,preset_text)  # type: ignore

def _run_batch(transport: GeminiTransport, model: str, builder: _Builder, batch: BatchRequest,
               tag: str = "", dump: Optional[Callable[[str, str], None]] = None) -> dict:
    """Запрос батча + один retry для номеров с нарушениями. Возвращает num -> PromptResult.

    tag: префикс строк журнала батча (имя волны в пуле, например «[видео] »); без пула пустой.
    dump: необязательный приёмник сырого ответа (диагностика): dump(суффикс, текст); «» — первый ответ,
    «r<k>» — повтор формата. Без него поведение прежнее."""
    expected = list(batch.nums)
    raw = transport.generate_json(model, batch.system, batch.user, batch.schema)
    if dump is not None:
        dump("", raw)   # Русский: сырой ответ до разбора; разбор и повтор ниже не меняются
    results, problems = parse_and_validate(raw, expected, builder.cfg, builder.texts)
    final: dict = {n: results[n] for n in expected if _is_clean(results, n, problems)}
    bad = [n for n in expected if n not in final]
    invalid_refs: dict = {}   # номер -> причины refs, не исправленные повтором (только refs_enabled)
    extras = [p for p in problems if p.num is not None and p.num not in set(expected)]
    if extras:
        log.warning("%sGemini вернул лишние номера: %d шт., они проигнорированы.", tag, len(extras))
    if builder.cfg.fail_fast and (bad or problems):
        # fail_fast: первая проблема батча останавливает прогон; повтора и исправлений нет
        bad_nums = sorted({p.num for p in problems if p.num is not None} | set(bad))
        slug = _parse_slug(problems, expected)
        # подпись правила — только для ниши с max_characters; у остальных ниш сообщение прежнее
        label = _segment_rule_label(problems) if (slug == "segment" and builder.cfg.max_characters is not None) else None
        _fail_fast_stop(builder.cfg, expected, bad_nums, slug, raw, label, system=batch.system, user=batch.user)

    # нарушения правил (номер с текстом и причинами) повтора не получают: клип с needs_review уходит
    # в очередь исправлений шага 6, как и раньше. Повтор — только для ответа без пригодного текста (формат)
    fmt_bad = [n for n in bad if n not in results or _DUP_REASON in results[n].review_reason]
    for n in bad:
        if n in fmt_bad:
            continue
        best = results[n]
        final[n] = PromptResult(n, best.prompt, True, best.review_reason, best.extra)
        if builder.cfg.refs_enabled:
            ref_left = [p.reason for p in problems if p.num == n and p.reason.startswith("refs:")]
            if ref_left:
                invalid_refs[n] = ref_left
    if fmt_bad:
        log.warning("%sБатч %s..%s: нет пригодного ответа по %d из %d записей, повторный запрос.",
                    tag, expected[0], expected[-1], len(fmt_bad), len(expected))
        retry = builder.batches(fmt_bad)  # fmt_bad <= batch_size: ровно один батч
        for k, rb in enumerate(retry, 1):
            note = _retry_note(rb.nums, problems, builder.cfg.max_characters, builder.cfg.rules.animals_count)
            if note:
                rb = replace(rb, user=rb.user + note)
            raw2 = transport.generate_json(model, rb.system, rb.user, rb.schema)
            if dump is not None:
                dump(f"r{k}", raw2)   # Русский: сырой ответ повтора формата (диагностика)
            res2, prob2 = parse_and_validate(raw2, list(rb.nums), builder.cfg, builder.texts)
            for n in rb.nums:
                if _is_clean(res2, n, prob2):
                    final[n] = res2[n]
                    continue
                # остаток: лучшая из имеющихся версий, помечается needs_review
                best = res2.get(n) or results.get(n)
                reason = "; ".join(p.reason for p in prob2 if p.num == n) or \
                         "; ".join(p.reason for p in problems if p.num == n) or "нарушение формата"
                if best is None:
                    best = PromptResult(n, "")
                final[n] = PromptResult(n, best.prompt, True, reason, best.extra)
                # невалидный refs, переживший повтор: как метки, уходит в очередь исправлений (шаг 6)
                if builder.cfg.refs_enabled:
                    src = prob2 if n in res2 else problems   # та же версия, что и best
                    ref_left = [p.reason for p in src if p.num == n and p.reason.startswith("refs:")]
                    if ref_left:
                        invalid_refs[n] = ref_left
    # шаг 6 без запроса: запрещённые типы и маркеры помечаются очередью исправлений (rework_pending);
    # текст пока без стиля, исправление идёт пакетами после главных батчей (_WaveJob.process_fix)
    for n in list(final):
        r = final[n]
        if r.prompt.strip():
            found = _find_all_problems(r.prompt, builder.cfg, r.extra.get("refs"), builder.texts.get(n),
                                       setting=str(r.extra.get("setting") or ""))
            if n in invalid_refs:
                found = list(dict.fromkeys(found + _ref_fix_problems(r.prompt, None, invalid_refs[n])))
            if _rework_gate_open(builder.cfg, r):
                # Русский: клип с флагом разбора (стиль, длина, мусор, этнос) идёт в очередь, даже если find_problems
                # нашёл свою находку; причины разбора, не покрытые ею, добавляются (_merge_parse_reasons).
                # Внешность с фрагментом (по тексту сегментов n-1..n+1) идёт в очередь как нарушение, а не причина разбора.
                parse_reasons = r.review_reason.split("; ")
                eth = ethnicity_problems(r.prompt, n, builder.texts) if _ETHNICITY_REASON in parse_reasons else []
                if eth:
                    parse_reasons = [x for x in parse_reasons if x != _ETHNICITY_REASON]
                    found = list(dict.fromkeys(found + eth))
                found = _merge_parse_reasons(found, parse_reasons)
            if found:
                if builder.cfg.fail_fast:
                    # fail_fast: исправлений нет; сырой ответ этого батча — первый (других запросов не было)
                    _fail_fast_stop(builder.cfg, expected, [n], _content_slug(found), raw,
                                    _content_rule_label(found, builder.cfg.max_characters),
                                    system=batch.system, user=batch.user)
                r.rework_pending = found
                r.rework_round = 0
    return final


class _LoggedTransport:
    """Обёртка только для журнала: при неудачном запросе пишет номер батча, номер попытки в батче
    и класс ошибки. Ответ и исключение пробрасываются без изменений; повторов обёртка не делает.
    В журнал не попадают тело запроса, текст промпта и ключ API."""

    def __init__(self, inner: "GeminiTransport", tag: str = ""):
        self._inner = inner
        self._batch_no = 0
        self._attempt = 0
        self._tag = tag  # префикс строк журнала: имя волны в пуле; без пула пустой
        self._unit = "Батч"  # слово перед номером в строке журнала: «Батч» или «Фикс»

    def start_batch(self, batch_no: int, unit: str = "Батч") -> None:
        # номер попытки считается заново для каждого батча (или пакета исправлений)
        self._batch_no = batch_no
        self._unit = unit
        self._attempt = 0

    def generate_json(self, model: str, system: str, user: str, schema: dict) -> str:
        self._attempt += 1
        try:
            return self._inner.generate_json(model, system, user, schema)
        except Exception as exc:
            # безопасное сообщение GeminiRuntimeError не содержит тела ответа; прочим классам — только имя класса
            detail = f" ({exc})" if isinstance(exc, GeminiRuntimeError) else ""
            log.warning("%s%s %s: попытка %d не удалась, класс ошибки %s%s.",
                        self._tag, self._unit, self._batch_no, self._attempt, type(exc).__name__, detail)
            raise


# Максимум параллельных батчей в generate_prompts (не больше числа ключей Gemini)
MAX_PARALLEL_BATCHES = 10


def _provider_key_count(provider: str) -> int:
    """Число ключей провайдера в окружении: ключи провайдера openrouter из окружения; для остальных — ключи Gemini из окружения, как раньше.

    Ключи нигде не выводятся. Если ключей нет, load_* бросает исключение: вызывающий код считает это нулём."""
    if provider == "openrouter":
        try:
            from . import openrouter_transport as ort
        except ImportError:  # плоский импорт, как в остальных модулях core
            import openrouter_transport as ort  # type: ignore
        return len(ort.load_openrouter_keys(os.environ))
    return len(_pool_module().load_gemini_keys(os.environ))


def openrouter_thread_count(key_count: int, sends_per_window: Optional[int] = None) -> int:
    """Потоки для OpenRouter: ключи × настроенное openrouter_sends_per_window.

    Константа SENDS_PER_WINDOW здесь не используется. Лимит MAX_PARALLEL_BATCHES для OpenRouter не действует.
    Значение не передано: один поток на ключ.
    """
    # значение приходит из конфига через gemini_options; без него — по одному потоку на ключ
    per_key = 1 if sends_per_window is None else max(1, int(sends_per_window))
    return max(1, key_count) * per_key


def openrouter_wave_threads(key_count: int, sends_per_window: Optional[int], n_batches: int) -> int:
    """Потоки одной волны OpenRouter: min(ключи × отправки, число батчей волны), не меньше одного.

    Один поток нужен и при нуле батчей: очередь исправлений волны всё равно выполняется потоком."""
    return max(1, min(openrouter_thread_count(key_count, sends_per_window), n_batches))


EMPTY_LENGTH_CODE = "EMPTY_RESPONSE_LENGTH"            # код ошибки OpenRouter: пустой ответ по лимиту вывода
EMPTY_LENGTH_REASON = "пустой ответ по лимиту вывода"  # причина needs_review для половины, упавшей снова


def _nums_ranges(nums) -> str:
    """Русский: номера клипов диапазонами, например «1–3, 5, 7–8»."""
    xs = sorted(int(n) for n in nums)
    if not xs:
        return "нет"
    parts, start = [], xs[0]
    prev = xs[0]
    for x in xs[1:]:
        if x == prev + 1:
            prev = x
            continue
        parts.append(str(start) if start == prev else f"{start}–{prev}")
        start = prev = x
    parts.append(str(start) if start == prev else f"{start}–{prev}")
    return ", ".join(parts)


_SUBTITLE_NOTE_CODES = frozenset({PROBLEM_DUPLICATE_PROMPT, PROBLEM_LETTERING_NOT_IN_SEGMENT, PROBLEM_DANGLING_TEXT,
                                  PROBLEM_ETHNICITY})


def _rework_subtitle_note(c: PromptResult, texts: dict, by_segment: Optional[dict] = None) -> str:
    """Текст субтитра текущего сегмента для повтора: при дубликате, надписи не из реплики, незаконченном тексте
    и при этносе из очереди (причина разбора с префиксом тоже учитывается).

    Русский: при дубликате короткого или незаконченного фрагмента добавляется предложение-контекст (by_segment),
    только для смысла сцены; слова из него в надпись не переносятся. Без by_segment — прежний текст."""
    reasons = {p[len(_PARSE_PREFIX):] if p.startswith(_PARSE_PREFIX) else p for p in c.rework_pending}
    need = any(problem_code(p) in _SUBTITLE_NOTE_CODES for p in c.rework_pending) \
        or CONTENT_REASON_RU[PROBLEM_ETHNICITY] in reasons
    if not need:
        return ""
    seg_text = " ".join(str(texts.get(c.num) or "").split())
    if not seg_text:
        return ""
    note = f" Subtitle text for segment_index {c.num}: {seg_text}."
    dup = any(problem_code(p) == PROBLEM_DUPLICATE_PROMPT for p in c.rework_pending)
    sen = (by_segment or {}).get(c.num)
    fragment = len(seg_text.split()) <= 4 or seg_text[-1] not in SENTENCE_END_CHARS
    if dup and fragment and sen is not None and getattr(sen, "text", ""):
        sentence = " ".join(str(sen.text).split())
        if sentence and sentence != seg_text:
            note += (" Sentence (for visual meaning only, never copy words from it into on-frame text): "
                     f"{sentence}.")
    return note


_dup_subtitle_note = _rework_subtitle_note   # прежнее имя: совместимость


class _WaveJob:
    """Батчи одной волны и всё, нужное для их выполнения: построитель, модель, стиль, колбэк, свои out и out_lock.

    Поля очереди (next_idx, stopped, first_error, inflight, main_inflight) меняются под замком очереди: своим у одиночной волны
    или общим у SharedBatchPool. Модель вызывается вне всех замков.
    """

    def __init__(self, wave: str, builder, batches: list, transport, model: str, style_text: str,
                 on_batch: Optional[Callable[[list], None]], tag: str = "", sched_lock=None,
                 rework: Optional[list] = None) -> None:
        self.wave = wave                 # имя волны: по нему пул учитывает вызовы модели
        self.tag = tag                   # префикс строк журнала батчей: «[имя волны] » в пуле, «» без пула
        self.builder = builder
        # Русский: размер пакета исправлений — fix_batch_size профиля, иначе FIX_BATCH_SIZE (25, как раньше)
        fbs = getattr(getattr(builder, "cfg", None), "fix_batch_size", None)
        self.fix_batch_size = fbs if isinstance(fbs, int) and not isinstance(fbs, bool) and fbs >= 1 else FIX_BATCH_SIZE
        self.batches = batches
        self.transport = transport
        self.model = model
        self.style_text = style_text
        self.on_batch = on_batch
        self.out: dict = {}
        self.out_lock = threading.Lock()  # out и вызов on_batch под одним замком; не держится при вызове модели
        self.next_idx = 0                 # следующий непринятый батч
        self.stopped = False              # первая ошибка волны (или остановка пула): новые батчи не берём
        self.first_error: list = []       # первая ошибка волны; последующие не сохраняются
        self.inflight = 0                 # батчи, которые выполняются сейчас (в любом потоке)
        self.main_inflight = 0            # главные батчи, которые выполняются сейчас; остаток исправлений ждёт их конца
        # замок очереди: у пула свой (его _cond), у одиночной волны — замок её очереди батчей
        self.sched_lock = sched_lock if sched_lock is not None else threading.Lock()
        self.rework_queue: list = list(rework or [])  # клипы, ждущие исправления (PromptResult); меняются под замком очереди
        self.fix_no = 0                   # номер последнего пакета исправлений волны (с 1); растёт под замком очереди пула, без пула — в вызывающем потоке
        self.pool = None                  # общий пул, если волна в нём; ставится в arrive_and_wait
        self.labels: list = [str(i + 1) for i in range(len(batches))]  # метка батча: номер или x.1 / x.2
        self.is_half: list = [False] * len(batches)  # половина разделённого по лимиту вывода батча: не делится снова
        self.base_count = len(batches)    # число батчей волны до разделения (для строк «из N»)
        self.pkg_round: dict = {}         # номер пакета -> номер раунда (для журнала)
        self.round_left: dict = {}        # раунд -> пакетов, ещё не выполненных
        self.round_stats: dict = {}       # раунд -> счётчики для строки итога раунда
        self.stat_lock = threading.Lock() # счётчики раунда; короткий замок, без вызова модели
        self.round_pkgs: list = []        # пакеты текущего раунда исправлений, ещё не выданные: (номер пакета, клипы)
        self.round_inflight = 0           # пакеты раунда, которые выполняются сейчас
        self.round_no = 0                 # номер последнего раунда исправлений волны (с 1)

    def process(self, logged, idx: int) -> None:
        """Выполняет батч idx: запрос, стиль, журнал, затем out и on_batch под out_lock. Исключения не глотает."""
        label = self.labels[idx]   # номер батча или x.1 / x.2 для половины
        batch_no = label           # имя батча в строках журнала ниже
        batch = self.batches[idx]
        logged.start_batch(label)
        log.info("%sБатч %s из %d: начало, клипов в батче: %d.", self.tag, label, self.base_count,
                 len(batch.nums), extra=KEY_EVENT_EXTRA)
        t_batch = time.monotonic()
        def dump(suffix: str, text: str) -> None:
            # Русский: сырой ответ батча (круг 0); имя — волна, круг 0, метка батча и суффикс повтора
            _dump_response(self.builder.cfg, getattr(self, "wave", ""), 0, label + suffix, text)

        try:
            batch_res = _run_batch(logged, self.model, self.builder, batch, self.tag, dump=dump)
        except GeminiRuntimeError as exc:
            if getattr(exc, "code", "") != EMPTY_LENGTH_CODE:
                raise  # прочие ошибки: как раньше, волна останавливается
            if not self.is_half[idx] and len(batch.nums) > 1:
                self._split_batch(idx, batch)  # батч заменяется двумя половинами; результата пока нет
                return
            # половина (или один клип), упавшая снова: без деления, клипы на проверку с причиной
            log.warning("%sБатч %s: пустой ответ по лимиту вывода и без деления, клипы на проверку: %s.",
                        self.tag, label, _num_ranges(sorted(batch.nums)))
            batch_res = {n: PromptResult(n, "", True, EMPTY_LENGTH_REASON) for n in batch.nums}
        for r in batch_res.values():
            if r.prompt.strip() and r.rework_pending:
                # клип в очереди исправлений: сырой текст в prompt_raw (по нему проверка и исправление), в prompt — со стилем
                r.prompt_raw = r.prompt
            if r.prompt.strip():
                # стиль пресета прикрепляется последним; пустой промпт не трогаем
                r.prompt = attach_style(r.prompt, self.style_text)
        # журнал по клипам: принятые — с длиной и коротким хешем (текст промпта в журнал не пишется)
        review_nums = []
        for n in batch.nums:
            r = batch_res.get(n)
            if r is None:
                continue
            if r.needs_review:
                review_nums.append(n)
            elif r.prompt.strip() and not r.rework_pending:
                digest = hashlib.sha256(r.prompt.encode("utf-8")).hexdigest()[:12]
                log.info("Промпт принят: клип %d, %d символов, sha256 %s.", n, len(r.prompt), digest)
        if review_nums:
            log.warning("%sБатч %s: промпты требуют проверки, клипы: %s.",
                        self.tag, batch_no, ", ".join(str(n) for n in review_nums))
        # клипы с нарушениями: в запись уходят со стилем, сырой текст в prompt_raw; в очередь исправлений — после записи
        queued = [batch_res[n] for n in batch.nums if n in batch_res and batch_res[n].rework_pending]
        for r in queued:
            # Русский: причина клипа в очереди — по его текущему тексту, той же функцией, что у исправления;
            # раньше здесь оставалась причина разбора, и она могла не совпадать с текстом
            r.review_reason = "; ".join(_problem_ru_any(p) for p in r.rework_pending)
        if queued:
            log.info("%sБатч %s: клипов с нарушениями, в очереди исправлений: %d.", self.tag, batch_no, len(queued))
        with_text = sum(1 for r in batch_res.values() if r.prompt.strip())
        log.info("%sБатч %s: получено промптов с текстом: %d из %d, за %.1f с.",
                 self.tag, batch_no, with_text, len(batch_res), time.monotonic() - t_batch,
                 extra=KEY_EVENT_EXTRA)
        with self.out_lock:
            self.out.update(batch_res)
            if self.on_batch is not None:
                self.on_batch([batch_res[n] for n in batch.nums])
        self.enqueue(queued)

    def _split_batch(self, idx: int, batch) -> None:
        """Пустой ответ по лимиту вывода: батч idx заменяется половинами x.1 и x.2 в конце очереди волны.

        Номера делятся пополам: первая половина n // 2 номеров (для 25 клипов — 12), вторая остальные (13).
        Каждая половина — один батч (не больше batch_size). Очередь выдаёт их как обычные батчи, в том числе разным ключам.
        """
        nums = sorted(batch.nums)
        cut = len(nums) // 2
        label = self.labels[idx]
        first = self.builder.batches(nums[:cut])[0]
        second = self.builder.batches(nums[cut:])[0]
        items = [(f"{label}.1", first), (f"{label}.2", second)]
        if self.pool is not None:
            self.pool.add_batches(self, items)
        else:
            with self.sched_lock:
                self.append_batches(items)
        log.warning("%sБатч %s: пустой ответ по лимиту вывода, батч разделён на %s.1 (%d клипов) и %s.2 (%d клипов).",
                    self.tag, label, label, len(first.nums), label, len(second.nums))

    def append_batches(self, items: list) -> None:
        """Добавляет батчи-половины в конец очереди волны. Вызывается под замком очереди (пул или одиночная волна)."""
        for label, b in items:
            self.batches.append(b)
            self.labels.append(label)
            self.is_half.append(True)

    def start_round(self) -> None:
        """Новый раунд исправлений: снимок очереди режется на пакеты по FIX_BATCH_SIZE по порядку.

        Раунд — это клипы очереди на момент начала. Клипы, которые вернутся с нарушениями, попадут в очередь
        и пойдут в следующий раунд. Вызывается под замком очереди (пул) или без потоков волны (одиночная волна).
        """
        clips = list(self.rework_queue)
        self.rework_queue.clear()
        self.round_no += 1
        pkgs = []
        for i in range(0, len(clips), self.fix_batch_size):
            self.fix_no += 1   # номер пакета волны: растёт и здесь, под замком очереди
            pkgs.append((self.fix_no, clips[i:i + self.fix_batch_size]))
            self.pkg_round[self.fix_no] = self.round_no
        self.round_pkgs = pkgs
        self.round_left[self.round_no] = len(pkgs)
        self.round_stats[self.round_no] = {"in": len(clips), "fixed": 0, "returned": 0, "review": 0,
                                           "t0": time.monotonic()}
        log.info("%sРаунд исправлений %d: клипов %d, пакетов %d.", self.tag, self.round_no, len(clips), len(pkgs))

    def enqueue(self, clips: list) -> None:
        """Ставит клипы в очередь исправлений. Замок очереди не держится при вызове модели."""
        if not clips:
            return
        if self.pool is not None:
            self.pool.enqueue(self, clips)
            return
        with self.sched_lock:
            self.rework_queue.extend(clips)

    def abandon_queue(self) -> None:
        """Клипы, оставшиеся в очереди исправлений после остановки волны, не исправлены: помечаются на проверку.

        Вызывается только когда потоков волны уже нет (после join или pool.wait_job): остановленная волна
        новых пакетов не берёт, поэтому замок очереди не нужен. Клипы не возвращаются в очередь; rework_pending
        и prompt_raw сохраняются, повторный запуск продолжит исправление. Записываются один раз под out_lock.
        """
        left = list(self.rework_queue)
        for _no, clips in self.round_pkgs:   # пакеты раунда, не выданные из-за остановки
            left.extend(clips)
        self.round_pkgs = []
        self.rework_queue.clear()
        if not left:
            return
        for c in left:
            c.needs_review = True
            c.review_reason = "очередь исправлений не выполнена: прогон остановлен"
            if c.prompt_raw.strip():
                c.prompt = attach_style(c.prompt_raw, self.style_text)
        ordered = sorted(left, key=lambda c: c.num)
        with self.out_lock:
            self.out.update({c.num: c for c in ordered})
            if self.on_batch is not None:
                self.on_batch(ordered)
        log.warning("%sНе исправлено клипов из-за остановки: %d, номера: %s.",
                    self.tag, len(ordered), _num_ranges([c.num for c in ordered]))

    def process_fix(self, logged, clips: list, fix_no: int) -> None:
        """Исправляет пакет клипов очереди: один запрос на волну, разбор, проверка, стиль, запись.

        fix_no: номер пакета в волне (с 1); он попадает в строки журнала пакета с тем же префиксом волны, что и батчи.
        В запрос входят только текущий промпт и что убрать: без SRT, пресета и стиля. Системная инструкция и схема
        берутся у волны. Замков при вызове модели нет. Исключения транспорта не глотаются (как у батча).
        """
        builder = self.builder
        if builder.cfg.fail_fast:
            # fail_fast: исправлений нет; до запроса к модели исключение (защита на случай очереди из прошлого запуска)
            raise GeminiError("Ошибка: исправление промптов не запускается в режиме fail_fast.")
        nums = [c.num for c in clips]
        logged.start_batch(fix_no, "Фикс")   # номер попытки и номер пакета в строках повторов
        rnd = self.pkg_round.get(fix_no, self.round_no)
        log.info("%sФикс: круг %d, пакет %d, клипы %s, начало, клипов в пакете: %d.",
                 self.tag, rnd, fix_no, _nums_ranges(nums), len(clips), extra=KEY_EVENT_EXTRA)
        src_photos = builder.cfg.source_photo_prompts or {}
        durs = builder.cfg.segment_durations or {}
        lines = []
        for c in clips:
            line = (f"Prompt for segment_index {c.num}: {c.prompt_raw} "
                    f"{_rework_text(c.rework_pending, hero_canon=builder.cfg.rules.hero_canon)}"
                    + _rework_subtitle_note(c, builder.texts, getattr(builder, "by_segment", None))
                    # Русский: на 4-м и далее круге клипа только с надписями — кадр без текста; иначе строка прежняя
                    + (" " + TEXTLESS_REWORK_TEXT
                       if _textless_round(builder.cfg, c.rework_pending, (c.rework_round or 0) + 1) else "")
                    + (f" Refs for segment_index {c.num}: "
                       f"{json.dumps(c.extra['refs']) if 'refs' in c.extra else 'missing or invalid, return a valid refs list'}."
                       if builder.cfg.refs_enabled else ""))
            if c.num in durs and durs[c.num] is not None:
                line += f" Duration: {durs[c.num]:.2f}s."
            if c.num in src_photos and src_photos[c.num]:
                line += f" Source photo (animate ONLY what is already drawn here): {src_photos[c.num]}"
            lines.append(line)
        user = "\n".join(lines) + "\n\nReturn only the JSON array with one item per segment_index."
        try:
            t_req = time.monotonic()
            raw = logged.generate_json(self.model, builder.system, user, builder.schema)
            # Русский: сырой ответ исправления — до разбора (диагностика); круг rnd, номер пакета fix_no
            _dump_response(builder.cfg, getattr(self, "wave", ""), rnd, str(fix_no), raw)
            results, fix_problems = parse_and_validate(raw, nums, builder.cfg, builder.texts)
        except BaseException as exc:
            # пакет не выполнен (запрос или разбор): каждый клип пакета помечается на проверку с причиной.
            # rework_pending, rework_round и prompt_raw сохраняются; в очередь клипы не возвращаются.
            # Запись та же, что у обычного пути: под out_lock, один раз. Ошибка пробрасывается, волна останавливается.
            reason = f"исправление прервано: {type(exc).__name__}"
            for c in clips:
                c.needs_review = True
                c.review_reason = reason
                if c.prompt_raw.strip():
                    c.prompt = attach_style(c.prompt_raw, self.style_text)
            failed = sorted(clips, key=lambda c: c.num)
            with self.out_lock:
                self.out.update({c.num: c for c in failed})
                if self.on_batch is not None:
                    self.on_batch(failed)
            raise
        fixed = 0
        requeue: list = []
        for c in clips:
            new_text = results[c.num].prompt if c.num in results else ""
            empty_fix = not new_text.strip()
            if new_text.strip():
                c.prompt_raw = new_text   # пустой ответ: прежний сырой текст остаётся
            c.rework_round = (c.rework_round or 0) + 1
            rr_fix = results.get(c.num)
            if builder.cfg.refs_enabled and rr_fix is not None and rr_fix.extra.get("refs") is not None:
                c.extra["refs"] = rr_fix.extra["refs"]   # новый валидный refs ответа заменяет старый
            if rr_fix is not None and rr_fix.extra.get("setting"):
                c.extra["setting"] = rr_fix.extra["setting"]   # Русский: setting из ответа исправления обновляет запись
            ref_bad = [p.reason for p in fix_problems if p.num == c.num and p.reason.startswith("refs:")]
            found = _find_all_problems(c.prompt_raw, builder.cfg, c.extra.get("refs"),
                                       builder.texts.get(c.num),  # проверка по сырому тексту, до стиля
                                       textless=_textless_round(builder.cfg, c.rework_pending, c.rework_round),
                                       setting=str(c.extra.get("setting") or ""))
            if ref_bad:
                found = list(dict.fromkeys(found + _ref_fix_problems(c.prompt_raw, None, ref_bad)))
            # Флаг разбора ответа на исправление (стиль, длина, формат): клип без находок по сырому тексту, но с флагом,
            # ставится в очередь с этой причиной; на REPAIR_ROUNDS помечается на проверку, как и остальные клипы
            rr_now = results.get(c.num)
            parse_reasons = [p.reason for p in fix_problems if p.num == c.num]
            if not parse_reasons and rr_now is not None and rr_now.needs_review:
                parse_reasons = [x for x in (rr_now.review_reason or "ответ помечен на проверку").split("; ") if x]
            if _ETHNICITY_REASON in parse_reasons:
                # Русский: внешность из разбора — нарушение с фрагментом по сырому тексту клипа; без фрагментов
                # (нет окна текста) остаётся причиной разбора, как раньше
                eth = ethnicity_problems(c.prompt_raw, c.num, builder.texts)
                if eth:
                    parse_reasons = [x for x in parse_reasons if x != _ETHNICITY_REASON]
                    found = list(dict.fromkeys(found + eth))
            if empty_fix and c.rework_pending:
                # Русский: модель не вернула текст сегмента — прежняя очередь остаётся, причина «номер отсутствует»
                # или «пустой prompt» не пишется; prompt_raw не менялся, поэтому очередь прежняя
                found = list(c.rework_pending)
                parse_reasons = []
            found = _merge_parse_reasons(found, parse_reasons)
            c.prompt = attach_style(c.prompt_raw, self.style_text)  # в записи — текст со стилем, как у клипов вне очереди
            if not found:
                c.rework_pending = []
                c.prompt_raw = ""   # клип исправлен: сырого текста в записи нет
                # Флаг пересчитывается по новому тексту: исправленный промпт, прошедший все проверки
                # (стиль, содержание, внешность по тексту сегмента), снимает старую причину. Раньше флаг
                # снимался только у «прерванных» причин, и клипы с причиной содержания оставались на проверке.
                rr = results.get(c.num)
                if rr is not None and rr.prompt.strip():
                    c.needs_review = rr.needs_review
                    c.review_reason = rr.review_reason if rr.needs_review else ""
                else:
                    c.needs_review = False
                    c.review_reason = ""
                fixed += 1
            elif c.rework_round >= REPAIR_ROUNDS:
                # круги кончились: текст последней версии сохраняется, клип помечается на проверку
                c.rework_pending = found
                c.needs_review = True
                c.review_reason = "; ".join(_problem_ru_any(p) for p in found)
                log.warning("%sКлип %d: не исправлено за %d кругов: %s.",
                            self.tag, c.num, REPAIR_ROUNDS, c.review_reason)
            else:
                # Русский: в очередь уходит текст этого круга, поэтому причина — тоже этого круга; раньше
                # review_reason оставался от прошлого круга, и on_batch писал старую причину рядом с новым prompt
                c.rework_pending = found
                c.needs_review = False   # в очереди клип ещё не на проверке: остался круг
                c.review_reason = "; ".join(_problem_ru_any(p) for p in found)
                requeue.append(c)
        ordered = sorted(clips, key=lambda c: c.num)
        with self.out_lock:
            self.out.update({c.num: c for c in ordered})
            if self.on_batch is not None:
                self.on_batch(ordered)
        # Русский: строка пакета (запрос, исходы, причины по номерам) и итог раунда, когда раунд выполнен
        req_s = time.monotonic() - t_req
        back_ids = {id(c) for c in requeue}
        left = [c for c in clips if c.needs_review and id(c) not in back_ids]
        detail = "; ".join(f"{c.num}: {c.review_reason}" for c in left) or "нет"
        log.info("%sФикс: круг %d, пакет %d, запрос %.1f с, исправлено %d, в очередь %d, на проверке %d (%s).",
                 self.tag, rnd, fix_no, req_s, fixed, len(requeue), len(left), detail)
        with self.stat_lock:
            st = self.round_stats.get(rnd)
            if st is not None:
                st["fixed"] += fixed
                st["returned"] += len(requeue)
                st["review"] += len(left)
                self.round_left[rnd] -= 1
                if self.round_left[rnd] == 0:
                    log.info("Раунд исправлений %d: на входе клипов %d, исправлено %d, возвращено %d, "
                             "на проверке %d, длительность %.1f с.",
                             rnd, st["in"], st["fixed"], st["returned"], st["review"],
                             time.monotonic() - st["t0"])
        self.enqueue(requeue)
class SharedBatchPool:
    """Общий пул батчей двух волн (видео и фото): поток берёт батч из своей волны, иначе из чужой.

    shares: число потоков на волну (ключи делятся пополам: видео floor(K/2), фото ceil(K/2)).
    Если чужая волна в пул не пришла (вышла, не дойдя до батчей), её потоки достаются этой волне.
    bind: необязательный колбэк bind(имя волны | None) вокруг каждого батча в потоке пула; нужен для учёта вызовов по волнам.

    Замки: self._cond — очередь пула; его не держат при вызове модели и колбэка. out_lock волны и замок
    состояния файла от него независимы; вложенного захвата в обратном порядке нет.
    Барьер: ни один батч не берётся, пока обе волны не пришли в пул (или не вышли через leave). Так все
    чтения общего состояния идут до первого on_batch, и обе волны пишут в один словарь prompts.
    """

    def __init__(self, shares: dict, bind: Optional[Callable] = None, per_wave_cap: bool = False) -> None:
        self._shares = dict(shares)
        self._bind = bind
        # per_wave_cap: число потоков волны — её доля (ключи × отправки), но не больше числа её батчей; чужая волна не делит
        self._per_wave_cap = per_wave_cap
        self._cond = threading.Condition()   # очередь батчей пула
        self._arrived: set = set()           # волны, которые пришли в пул или вышли
        self._jobs: dict = {}                # волна -> _WaveJob
        self._fatal: Optional[BaseException] = None  # первая ошибка не-Gemini: останавливает все волны

    def leave(self, wave: str) -> None:
        """Волна вышла, не дойдя до пула (работы нет или ошибка до запросов). Повторный вызов безвреден."""
        with self._cond:
            self._arrived.add(wave)
            self._cond.notify_all()

    def arrive_and_wait(self, wave: str, job: "_WaveJob") -> int:
        """Регистрирует батчи волны, ждёт прихода обеих волн и возвращает число потоков этой волны."""
        if wave not in self._shares:
            raise ValueError(f"волна {wave!r} не объявлена в общем пуле")
        with self._cond:
            self._jobs[wave] = job
            job.pool = self   # очередь исправлений этой волны ведёт пул под своим замком
            self._arrived.add(wave)
            self._cond.notify_all()
            self._cond.wait_for(lambda: set(self._shares) <= self._arrived)
            if self._per_wave_cap:
                # Русский: батчей может не быть (только исправления) — тогда потоки считаются по пакетам исправлений
                rework_pkgs = ((len(job.rework_queue) + job.fix_batch_size - 1) // job.fix_batch_size
                               if job.rework_queue else 0)
                return max(1, min(int(self._shares[wave]), max(len(job.batches), rework_pkgs)))
            other_has_work = any(j is not None and (j.batches or j.rework_queue)
                                 for w, j in self._jobs.items() if w != wave)
            if other_has_work:
                return int(self._shares[wave])
            return sum(int(v) for v in self._shares.values())

    def _set_fatal(self, exc: BaseException) -> None:
        """Под замком очереди: первая ошибка не-Gemini останавливает все волны."""
        if self._fatal is None:
            self._fatal = exc
        for job in self._jobs.values():
            if job is not None:
                job.stopped = True

    def fail(self, exc: BaseException) -> None:
        """Остановка всего пула из вызывающего кода (например, ошибка видео вне батчей)."""
        with self._cond:
            self._set_fatal(exc)
            self._cond.notify_all()

    def failure(self) -> Optional[BaseException]:
        """Первая ошибка пула (не-Gemini) или None."""
        with self._cond:
            return self._fatal

    def add_batches(self, job: "_WaveJob", items: list) -> None:
        """Добавляет половины батчей волны в очередь пула и будит потоки."""
        with self._cond:
            job.append_batches(items)
            self._cond.notify_all()

    def _take(self, own: str):
        """Следующая работа потока: ('main', волна, idx) или ('fix', волна, (номер пакета, клипы)); None, когда работы больше не будет.

        Порядок: 1) полный пакет исправлений (FIX_BATCH_SIZE клипов) — раньше главного батча, даже если главные ещё есть;
        2) главный батч (своя волна, затем чужая); 3) остаток исправлений (меньше FIX_BATCH_SIZE) — только когда нигде
        не выполняется главный батч. Иначе поток ждёт в wait(); замок при ожидании отпускается. Ошибка пула останавливает выдачу.
        """
        with self._cond:
            while True:
                if self._fatal is not None:
                    return None
                fix = self._pick_fix(own, remainder=False)
                if fix is not None:
                    job, clips, fix_no = fix
                    return "fix", job, (fix_no, clips)
                main = self._pick_main(own)
                if main is not None:
                    job, idx = main
                    return "main", job, idx
                fix = self._pick_fix(own, remainder=True)
                if fix is not None:
                    job, clips, fix_no = fix
                    return "fix", job, (fix_no, clips)
                if self._idle():
                    return None
                self._cond.wait()

    def _pick_main(self, own: str):
        """Под замком очереди: следующий главный батч (своя волна, затем чужая) или None."""
        order = [own] + [w for w in self._shares if w != own]
        for w in order:
            job = self._jobs.get(w)
            if job is None or job.stopped or job.next_idx >= len(job.batches):
                continue
            idx = job.next_idx
            job.next_idx += 1
            job.inflight += 1
            job.main_inflight += 1   # парный декремент — в _finish при kind == "main"
            return job, idx
        return None

    def _pick_fix(self, own: str, remainder: bool):
        """Под замком очереди: пакет исправлений одной волны (своя, затем чужая) или None.

        remainder=False: только полный пакет (FIX_BATCH_SIZE клипов). Полный пакет снимка раунда выдаётся сразу;
        новый раунд начинается, когда пакетов раунда не осталось, а в очереди не меньше FIX_BATCH_SIZE клипов.
        Барьера раунда нет: клип, вернувшийся с нарушением, сразу попадает в очередь и уходит в следующий пакет.
        remainder=True: остаток (меньше FIX_BATCH_SIZE) — только когда нигде не выполняется главный батч.
        """
        order = [own] + [w for w in self._shares if w != own]
        alive = []
        for w in order:
            job = self._jobs.get(w)
            if job is not None and not job.stopped:
                alive.append(job)
        if not remainder:
            for job in alive:
                if job.round_pkgs and len(job.round_pkgs[0][1]) >= job.fix_batch_size:
                    return self._cut_fix(job)
            for job in alive:
                if not job.round_pkgs and len(job.rework_queue) >= job.fix_batch_size:
                    return self._cut_fix(job)
            return None
        if any(j.main_inflight for j in self._jobs.values() if j is not None):
            return None
        for job in alive:
            if job.round_pkgs or job.rework_queue:
                return self._cut_fix(job)
        return None

    @staticmethod
    def _cut_fix(job: "_WaveJob"):
        """Под замком очереди: выдаёт следующий пакет раунда волны; раунд начинается здесь, если пакетов нет."""
        if not job.round_pkgs:
            job.start_round()
        fix_no, clips = job.round_pkgs.pop(0)
        job.inflight += 1
        job.round_inflight += 1
        return job, clips, fix_no

    def _idle(self) -> bool:
        """Под замком очереди: в не остановленных волнах не осталось ни батчей, ни исправлений, ни выполнений."""
        for job in self._jobs.values():
            if job is None or job.stopped:
                continue
            if job.next_idx < len(job.batches) or job.rework_queue or job.round_pkgs or job.inflight:
                return False
        return True

    def enqueue(self, job: "_WaveJob", clips: list) -> None:
        """Ставит клипы волны в очередь исправлений и будит потоки пула."""
        with self._cond:
            job.rework_queue.extend(clips)
            self._cond.notify_all()

    def _finish(self, job: "_WaveJob", exc: Optional[BaseException], *, kind: str) -> None:
        """Под замком очереди: снимает отметку выполнения; главный батч (kind == "main") снимает и main_inflight."""
        with self._cond:
            job.inflight -= 1
            if kind == "main":
                job.main_inflight -= 1
            if kind == "fix":
                job.round_inflight -= 1   # пакет раунда завершён (с ошибкой или без): барьер раунда
            if exc is not None:
                # ошибка не глотается: первая ошибка волны; новые батчи волны не берём, запущенные доходят до конца
                if not job.first_error:
                    job.first_error.append(exc)
                job.stopped = True
                if not isinstance(exc, GeminiRuntimeError):
                    self._set_fatal(exc)
            self._cond.notify_all()

    def wait_job(self, job: "_WaveJob") -> None:
        """Ждёт, пока все батчи волны выполнены (или волна остановлена) и никто не выполняет её батч."""
        with self._cond:
            self._cond.wait_for(lambda: job.inflight == 0 and (
                job.stopped or self._fatal is not None
                or (job.next_idx >= len(job.batches) and not job.rework_queue and not job.round_pkgs)))

    def run_worker(self, own: str) -> None:
        """Тело потока пула: берёт главные батчи и пакеты исправлений, пока есть работа. Ошибка батча не останавливает поток."""
        while True:
            got = self._take(own)
            if got is None:
                return
            kind, job, payload = got
            logged = _LoggedTransport(job.transport, tag=job.tag)   # журнал свой у каждого батча: номер попытки сбрасывается
            exc: Optional[BaseException] = None
            if self._bind is not None:
                self._bind(job.wave)
            try:
                if kind == "main":
                    job.process(logged, payload)
                else:
                    fix_no, clips = payload
                    job.process_fix(logged, clips, fix_no)
            except BaseException as err:
                exc = err
            finally:
                if self._bind is not None:
                    self._bind(None)
            self._finish(job, exc, kind=kind)


def generate_prompts(segments: list, wanted_nums: list, cfg: PromptConfig,
                     transport: GeminiTransport, model: str,
                     on_batch: Optional[Callable[[list], None]] = None,
                     max_workers: Optional[int] = None, provider: str = "gemini",
                     pool: Optional["SharedBatchPool"] = None, wave: Optional[str] = None,
                     rework: Optional[list] = None, sends_per_window: Optional[int] = None) -> list:
    """Промпты для нужных номеров: список PromptResult по возрастанию номера.

    Все проверки входа выполняются до первого обращения к transport. Ошибки транспорта
    (GeminiRuntimeError) не перехватываются. Номер без пригодного текста получает prompt \"\"
    и needs_review=True: решение, пускать ли такой в генерацию, за оркестратором.

    on_batch(results): необязательный колбэк. Вызывается после каждого готового батча (с учётом
    retry) под общим замком; при параллельных батчах порядок вызовов соответствует порядку завершения батчей, а не номеру. results: list[PromptResult] этого батча по возрастанию номера,
    включая needs_review. Если позже случится GeminiRuntimeError, уже готовые батчи колбэку
    отданы. Исключения колбэка не перехватываются. Без колбэка поведение прежнее.

    max_workers: число потоков. По умолчанию берётся число ключей провайдера provider из окружения
    (для gemini тот же источник, что у RealTransport), не больше MAX_PARALLEL_BATCHES и числа батчей. При одном потоке
    работа идёт в вызывающем потоке, как раньше. Батчи берутся из очереди по порядку; вызовы
    on_batch идут под одним замком в порядке завершения батчей. Первая ошибка останавливает взятие
    новых батчей; уже запущенные батчи доходят до конца, после чего ошибка пробрасывается.

    provider: провайдер текстовой модели (gemini по умолчанию или openrouter). От него зависит,
    чьи ключи считаются для числа потоков, если max_workers не задан.

    pool, wave: общий пул батчей двух волн (SharedBatchPool) и имя этой волны в нём. Без пула (по умолчанию)
    работа идёт как раньше: своя очередь и потоки по числу ключей. С пулом число потоков и очередь задаёт пул,
    max_workers не используется; вызов возвращается, когда выполнены все батчи его волны, даже если их
    выполняли потоки другой волны. Ошибка волны пробрасывается ей, ошибка не-Gemini останавливает весь пул.

    rework: клипы из сохранённого состояния, у которых нарушения ещё не исправлены (очередь прошлого запуска).
    Им текст уже есть, батчей для них нет: они только попадают в очередь исправлений этого вызова.
    Без них поведение прежнее. Исправления после главных батчей идут в обоих путях (с пулом и без него).
    """
    seeds = list(rework or [])
    # построитель знает нужные номера и номера очереди; батчи строятся только для нужных номеров
    builder = _Builder(segments, list(wanted_nums) + [r.num for r in seeds], cfg)
    # текст пресета читается до первого запроса: ошибка файла остаётся ошибкой входа
    style_text = preset_text(cfg.preset, cfg.niche_preset_file)
    t_all = time.monotonic()
    batches = builder.batches(list(wanted_nums))
    # ключи для баннера: те же ключи провайдера, что и для числа потоков; ошибка чтения — ноль
    try:
        key_count = _provider_key_count(provider)
    except Exception:
        key_count = 0
    kind = "видео" if cfg.media == "video" else "фото"
    log.info("=== Генерация %s-промптов: клипов %d, батчей %d, ключей %d ===",
             kind, len(set(wanted_nums)), len(batches), key_count, extra=KEY_EVENT_EXTRA)

    if pool is None:
        # одиночная волна: число потоков по числу ключей провайдера; без ключей — один поток (как раньше)
        if max_workers is None:
            if provider == "openrouter":
                # значение openrouter_sends_per_window из конфига; без него — один поток на ключ
                max_workers = openrouter_thread_count(key_count, sends_per_window)
            else:
                max_workers = key_count
            if max_workers < 1:
                log.info("Ключей провайдера %s не найдено, батчи идут в один поток.", provider)
                max_workers = 1
        if provider == "openrouter":
            n_workers = max(1, min(max_workers, len(batches)))
        else:
            n_workers = max(1, min(max_workers, MAX_PARALLEL_BATCHES, len(batches)))
        log.info("Батчи выполняются в %d потоках.", n_workers)
        if provider == "openrouter":
            log.info("Потоки OpenRouter: ключей %d, отправок в окне %s, потоков %d.",
                     key_count, sends_per_window if sends_per_window is not None else "не задано", n_workers)

        queue_lock = threading.Lock()    # очередь батчей, флаг остановки, первая ошибка и очередь исправлений
        job = _WaveJob(kind, builder, batches, transport, model, style_text, on_batch,
                       sched_lock=queue_lock, rework=seeds)
        stop = threading.Event()
        first_error: list = []           # первая ошибка; последующие не сохраняются (их видно в журнале попыток)

        def worker() -> None:
            # журнал свой у каждого потока: номер батча и попытка не делятся между потоками
            logged = _LoggedTransport(transport)
            while True:
                with queue_lock:
                    if stop.is_set() or job.next_idx >= len(job.batches):
                        return
                    idx = job.next_idx
                    job.next_idx += 1
                try:
                    job.process(logged, idx)
                except BaseException as exc:
                    # ошибка не глотается: запоминаем первую, новые батчи не берём, запущенные доходят до конца
                    with queue_lock:
                        if not first_error:
                            first_error.append(exc)
                        stop.set()
                    return

        if n_workers == 1:
            worker()   # один ключ: тот же поток, та же последовательность, что раньше
        else:
            threads = [threading.Thread(target=worker, name=f"gemini-batch-{i + 1}")
                       for i in range(n_workers)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        # исправления очереди этой волны: потоков уже нет; раунды по барьеру, пакеты раунда — параллельно
        # Русский: потоки исправлений берутся по ключам, а не по числу главных батчей (при пустых batches — тоже)
        if provider == "openrouter":
            fix_max_workers = max(1, max_workers)
        else:
            fix_max_workers = max(1, min(max_workers, MAX_PARALLEL_BATCHES))
        while job.rework_queue and not first_error:
            job.start_round()
            fix_threads = max(1, min(fix_max_workers, len(job.round_pkgs)))
            if fix_threads > 1:
                log.info("Исправления очереди выполняются в %d потоках, пакетов: %d.", fix_threads, len(job.round_pkgs))

            def fix_worker() -> None:
                logged_fix = _LoggedTransport(transport)   # журнал свой у каждого потока
                while True:
                    with queue_lock:
                        if first_error or not job.round_pkgs:
                            return
                        fix_no, clips = job.round_pkgs.pop(0)
                    try:
                        job.process_fix(logged_fix, clips, fix_no)
                    except BaseException as exc:
                        with queue_lock:
                            if not first_error:
                                first_error.append(exc)
                        return

            if fix_threads == 1:
                fix_worker()
            else:
                fix_ths = [threading.Thread(target=fix_worker, name=f"gemini-fix-{i + 1}")
                           for i in range(fix_threads)]
                for th in fix_ths:
                    th.start()
                for th in fix_ths:
                    th.join()
        job.abandon_queue()   # клипы очереди остановленной волны не исправлены: на проверку, с причиной
        if first_error:
            _wave_summary(job)
            raise first_error[0]
        out = job.out
    else:
        # общий пул: батчи этой волны выполняют потоки пула (свои и чужие), число потоков задаёт пул
        wave_name = wave if wave is not None else kind
        # имя волны в строках батчей пула: «[видео] » или «[фото] »
        job = _WaveJob(wave_name, builder, batches, transport, model, style_text, on_batch,
                       tag=f"[{wave_name}] ", rework=seeds)
        n_workers = pool.arrive_and_wait(job.wave, job)
        log.info("%sБатчи выполняются в %d потоках (общий пул волн).", job.tag, n_workers)
        threads = [threading.Thread(target=pool.run_worker, args=(job.wave,), name=f"gemini-{job.wave}-{i + 1}")
                   for i in range(n_workers)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        # батчи этой волны могут выполнять потоки другой волны: ждём их конца, прежде чем отдать результат
        pool.wait_job(job)
        job.abandon_queue()   # клипы очереди остановленной волны не исправлены: на проверку, с причиной
        if job.first_error:
            _wave_summary(job)
            raise job.first_error[0]
        failure = pool.failure()
        if failure is not None:
            _wave_summary(job)
            raise failure
        out = job.out

    results = [out[n] for n in builder.wanted]
    # барьер после кругов исправления: без референсов метки <imageN> не уходят в рендер (для refs_enabled не выполняется)
    _strip_image_tags_without_refs(results, cfg)
    if cfg.on_unfixed == "fail":
        _fail_unfixed(results, cfg)
    flagged = sum(1 for r in results if r.needs_review)
    log.info("Промпты готовы: %d, из них требуют проверки: %d.", len(results), flagged)
    # итог по волне: клипы с нарушениями, не исправленными за REPAIR_ROUNDS кругов (текст последней версии сохранён)
    unfixed = [r.num for r in results if r.needs_review and r.rework_pending]
    log.info("[%s] Нарушения запрещённых типов и маркеров: не исправлено клипов %d, номера: %s.",
             wave if wave is not None else kind, len(unfixed), _num_ranges(unfixed) or "нет")
    # итог прогона: готово / без текста; клипы с отметкой проверки в эти числа не входят (их число в строке «Промпты готовы»)
    ready = sum(1 for r in results if r.prompt.strip() and not r.needs_review)
    no_text = sum(1 for r in results if not r.prompt.strip())
    log.info("=== Генерация %s-промптов готова: готово %d, без текста %d, за %.1f с ===",
             kind, ready, no_text, time.monotonic() - t_all, extra=KEY_EVENT_EXTRA)
    return results


# ---------------------------------------------------------------------------
# Реальный транспорт (httpx)
# ---------------------------------------------------------------------------

