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
    from .gemini_types import (GeminiError,Problem,PromptConfig,PromptResult,log)
    from .gemini_style_check import (LABEL_REASON,REF_CODE_INVALID,REF_CODE_LABELS,REF_COMBO_HINT,REF_REASON_COMBO,REF_TAG_REASON,_ANALYTIC_RX,_BLANK_CARD_REASON,_CARD_WORDS_RX,_CHARACTER_REF_RX,_CLAUSE_SPLIT_RX,_CLOTHING_TYPE_B_RX,_DEFINITE_WORDS,_DIEGETIC_SIGN_RX,_FREE_OF_REASON,_FREE_OF_RX,_GROUP_WORDS_RX,_HERO_CANON_PARTS,_HERO_CANON_REASON,_HERO_NAME_RX,_HERO_ROUND_HEAD_RX,_IMAGE_TAG_RX,_LONG_LABEL_REASON,_MOUTH_ABOVE_RX,_MOUTH_REASON,_MOUTH_TYPE_RXS,_NEGATION_REASON,_ORDINARY_MODES,_ORDINARY_OPENER_RX,_OVERLAY_CARRIER_REASON,_OVERLAY_CARRIER_RX,_PARSE_PREFIX,_READ_LABEL_RX,_READ_WORDS_RX,_REF_TAG_RX,_ROMAN_TOKEN_RX,_SECOND_CHARACTER_RX,_SINGLE_CHARACTER_RX,_SITUATIONAL_REASON,_SITUATIONAL_RX,_STYLE_HINTS,_STYLE_RULES,_TYPE_B_ON_HERO_REASON,_TYPE_LABEL_REASON,_TYPE_LABEL_RX,_UNAUTH_TEXT_REASON,_ZERO_PHRASE_REASON,_ZERO_RX,_check_refs,_combo_bad,_garbage_reason,_is_ref_problem,_label_reasons,_normalise_labels,_ref_fix_problems,_style_reasons)
except ImportError:  # pragma: no cover
    from gemini_types import (GeminiError,Problem,PromptConfig,PromptResult,log)  # type: ignore
    from gemini_style_check import (LABEL_REASON,REF_CODE_INVALID,REF_CODE_LABELS,REF_COMBO_HINT,REF_REASON_COMBO,REF_TAG_REASON,_ANALYTIC_RX,_BLANK_CARD_REASON,_CARD_WORDS_RX,_CHARACTER_REF_RX,_CLAUSE_SPLIT_RX,_CLOTHING_TYPE_B_RX,_DEFINITE_WORDS,_DIEGETIC_SIGN_RX,_FREE_OF_REASON,_FREE_OF_RX,_GROUP_WORDS_RX,_HERO_CANON_PARTS,_HERO_CANON_REASON,_HERO_NAME_RX,_HERO_ROUND_HEAD_RX,_IMAGE_TAG_RX,_LONG_LABEL_REASON,_MOUTH_ABOVE_RX,_MOUTH_REASON,_MOUTH_TYPE_RXS,_NEGATION_REASON,_ORDINARY_MODES,_ORDINARY_OPENER_RX,_OVERLAY_CARRIER_REASON,_OVERLAY_CARRIER_RX,_PARSE_PREFIX,_READ_LABEL_RX,_READ_WORDS_RX,_REF_TAG_RX,_ROMAN_TOKEN_RX,_SECOND_CHARACTER_RX,_SINGLE_CHARACTER_RX,_SITUATIONAL_REASON,_SITUATIONAL_RX,_STYLE_HINTS,_STYLE_RULES,_TYPE_B_ON_HERO_REASON,_TYPE_LABEL_REASON,_TYPE_LABEL_RX,_UNAUTH_TEXT_REASON,_ZERO_PHRASE_REASON,_ZERO_RX,_check_refs,_combo_bad,_garbage_reason,_is_ref_problem,_label_reasons,_normalise_labels,_ref_fix_problems,_style_reasons)  # type: ignore

def _retry_note(nums, problems: list, max_characters: Optional[int] = None, animals_count: bool = True) -> str:
    """Текст для повторного запроса: что именно исправить. Пусто, если стилевых нарушений нет.
    max_characters: при заданном лимите персонажей подсказка о людях и животных берётся из people_hint."""
    lines = []
    people_reason = CONTENT_REASON_RU[PROBLEM_PEOPLE_COUNT]
    many_reason = CONTENT_REASON_RU[PROBLEM_MANY_OF_ONE]
    by_count = animal_plurals_by_count(max_characters, animals_count)
    for n in nums:
        hints = []
        for p in problems:
            if p.num != n:
                continue
            if max_characters is not None and p.reason == people_reason:
                hints.append(people_hint(max_characters, animals_count))
            elif by_count and p.reason == many_reason:
                hints.append(MANY_OF_ONE_VEHICLES_HINT_EN)
            elif p.reason in _STYLE_HINTS:
                hints.append(_STYLE_HINTS[p.reason])
        if hints:
            lines.append(f"- segment_index: {n}: " + " ".join(dict.fromkeys(hints)))
    if not lines:
        return ""
    return ("\n\nThe previous attempt broke style rules. Fix these issues and keep the rest "
            "of the idea:\n" + "\n".join(lines))


def parse_and_validate(raw: str, expected_nums, cfg: PromptConfig, texts: Optional[dict] = None) -> tuple:
    """Разбирает ответ Gemini. Возвращает (results, problems).

    results: dict num -> PromptResult для каждого ожидаемого номера, у которого есть непустая
      строка prompt. Если к нему есть претензия, needs_review=True и указана причина.
    problems: list[Problem]: нарушения (номер или None для проблемы всего ответа).
    Номера без записи в results не получили пригодного текста. Лишние номера не попадают в results
    (фиксируются как Problem, но повторный запрос не вызывают: нужные данные целы).
    texts: номер -> текст сегмента; нужен для проверки внешности людей (не из текста ли она)."""
    expected = set(expected_nums)
    results: dict = {}
    problems: list = []

    def fail_all(reason: str):
        return {}, [Problem(None, reason)] + [Problem(n, reason) for n in sorted(expected)]

    if not isinstance(raw, str) or not raw.strip():
        return fail_all("пустой ответ")
    try:
        data = json.loads(raw)
    except ValueError:
        return fail_all("ответ не является JSON")
    if not isinstance(data, list):
        return fail_all("ожидался JSON-массив")

    seen: dict = {}
    for item in data:
        if not isinstance(item, dict):
            problems.append(Problem(None, "элемент ответа не объект"))
            continue
        idx = item.get("segment_index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            problems.append(Problem(None, "у элемента нет целого segment_index"))
            continue
        if idx not in expected:
            problems.append(Problem(idx, "лишний номер в ответе"))
            continue
        if idx in seen:
            problems.append(Problem(idx, "номер повторяется в ответе"))
            seen[idx]["dup"] = True
            continue
        seen[idx] = {"item": item, "dup": False}

    for n in sorted(expected):
        entry = seen.get(n)
        if entry is None:
            problems.append(Problem(n, "номер отсутствует в ответе"))
            continue
        item = entry["item"]
        raw_prompt = item.get("prompt")
        reasons = ["номер повторяется в ответе"] if entry["dup"] else []
        if not isinstance(raw_prompt, str) or not raw_prompt.strip():
            problems.append(Problem(n, "пустой prompt"))
            continue
        prompt = " ".join(raw_prompt.split())   # один абзац: переводы строк в пробелы
        if cfg.refs_enabled:
            # Русский: метки переводятся в позиции до всех проверок (длина, стиль, этнос, метки); refs берётся
            # из ответа только если он валиден, иначе текст не меняется и метки проверит _label_reasons
            prompt = _normalise_labels(prompt, _check_refs(item.get("refs"), cfg.ref_max)[0])
        if len(prompt) > cfg.max_prompt_chars:
            reasons.append(f"длина {len(prompt)} больше лимита {cfg.max_prompt_chars}")
        g = _garbage_reason(prompt)
        if g:
            reasons.append(g)
        if not cfg.refs_enabled and _REF_TAG_RX.search(prompt):
            reasons.append(REF_TAG_REASON)
        reasons.extend(_style_reasons(prompt, cfg.media, cfg.relaxed_rules, cfg.max_characters, cfg.rules))
        if texts is not None and n in texts:
            # Русский: корень этнического признака ищем в тексте сегмента и соседних (n-1, n+1); нет соседа — пусто
            window = " ".join(str(texts.get(k) or "") for k in (n - 1, n, n + 1))
            reasons.extend(ethnicity_reasons(prompt, window))
        refs, ref_reasons = None, []
        if cfg.refs_enabled:
            refs, ref_reasons = _check_refs(item.get("refs"), cfg.ref_max)
            reasons.extend(ref_reasons)
            if _combo_bad(refs, cfg):
                reasons.append(REF_REASON_COMBO)
            reasons.extend(_label_reasons(prompt, refs))
        extra = {k: v for k, v in item.items() if k not in ("segment_index", "prompt")}
        if cfg.refs_enabled:
            if refs is None:
                extra.pop("refs", None)   # невалидный refs в запись не попадает
            else:
                extra["refs"] = refs      # валидный — отсортирован; пишется в prompts.json через extra
        if "setting" in extra:
            # cartoon_photos: setting — одна строка без переводов строк; пустой остаётся пустой строкой
            extra["setting"] = " ".join(str(extra["setting"] or "").split())
        res = PromptResult(n, prompt, bool(reasons), "; ".join(reasons), extra)
        results[n] = res
        for r in reasons:
            if r != "номер повторяется в ответе":
                problems.append(Problem(n, r))
    return results, problems


# ---------------------------------------------------------------------------
# Прогон батчей на заданном транспорте (без лимитера и цепочки: это 4б)
# ---------------------------------------------------------------------------

def _is_clean(results: dict, num: int, problems: list) -> bool:
    r = results.get(num)
    return r is not None and not r.needs_review and not any(p.num == num for p in problems)


def _only_negation_flag(review_reason: str) -> bool:
    """Единственная причина разбора — флаг стиля «отрицание» (причины разделены «; »).
    Очередь исправлений эту функцию больше не использует (любой флаг разбора идёт в очередь); оставлена для проверок."""
    parts = {x for x in review_reason.split("; ") if x}
    return parts == {_NEGATION_REASON}


def _rework_gate_open(cfg: PromptConfig, r: PromptResult) -> bool:
    """Открыт ли путь в очередь исправлений для клипа с текстом и флагом разбора.

    Закрыт при fail_fast, без needs_review и без причины. Открыт при refs_enabled (прежнее условие) или при
    rework_style_flag_without_refs: тогда любой флаг разбора (стиль, длина, мусор, этнос, метки) ведёт в очередь
    и без refs. Профиль без refs и без этого ключа — прежнее поведение: клип остаётся на проверке."""
    if cfg.fail_fast or not r.needs_review or not r.review_reason:
        return False
    return bool(cfg.refs_enabled or cfg.rework_style_flag_without_refs)


# Повтор со 2-го круга для клипа, у которого все находки — надписи: кадр без текста (только при dangling_text_check)
TEXTLESS_FROM_ROUND = 2
_LETTERING_CODES = frozenset({PROBLEM_LETTERING_NOT_IN_SEGMENT, PROBLEM_DANGLING_TEXT})
TEXTLESS_REWORK_TEXT = ("Rewrite this still frame with NO on-frame text at all. Keep the subject of the segment as a scene, "
                        "a diagram or a character, and describe the action or object in plain words. Do not quote any phrase.")


def _textless_round(cfg: PromptConfig, pending: list, req_round: int) -> bool:
    """Клип на запросе req_round (с 1): все находки pending — только надписи. Без dangling_text_check или до 4-го круга — False."""
    if not cfg.rules.dangling_text_check or req_round < TEXTLESS_FROM_ROUND or not pending:
        return False
    return {problem_code(p) for p in pending} <= _LETTERING_CODES


def _ordinary_layout(text: str, setting: str) -> bool:
    """Обычная сцена: вид кадра из setting (префикс до «:») или из начала промпта. Русский: без вида — False."""
    mode = (setting or "").split(":", 1)[0].strip().lower()
    if mode in _ORDINARY_MODES:
        return True
    m = _ORDINARY_OPENER_RX.match(text[:60])
    return bool(m)


def _blank_card(text: str) -> bool:
    """Табличка или карточка названа, но в её предложении нет «read/reads/reading» или «:» с текстом.

    Русский: окно — до 40 символов назад и до 120 вперёд, но не дальше границ предложения («.» и «;»),
    иначе шаблон «header band separated by a thin line reading <TEXT>» ложно считается пустым.
    """
    for m in _CARD_WORDS_RX.finditer(text):
        left = max(text.rfind(".", 0, m.start()), text.rfind(";", 0, m.start())) + 1
        right_candidates = [i for i in (text.find(".", m.end()), text.find(";", m.end())) if i != -1]
        right = min(right_candidates) if right_candidates else len(text)
        window = text[max(left, m.start() - 40):min(right, m.end() + 120)]
        if not _READ_WORDS_RX.search(window):
            return True
    return False


def _label_too_long(text: str) -> bool:
    """Извлечённая надпись «reading <LABEL>» длиннее 4 слов или 26 символов; цифры в надписи — не нарушение."""
    for m in _READ_LABEL_RX.finditer(text):
        label = " ".join(m.group(1).split())
        if not label or re.search(r"\d", label):
            continue
        if len(label.split()) > 4 or len(label) > 26:
            return True
    return False


def _type_b_on_hero(text: str) -> bool:
    """Одно предложение описывает главного героя (тип A) и называет одежду типа B."""
    for sentence in re.split(r"(?<=[.;])\s+", text):
        hero = _HERO_NAME_RX.search(sentence) or _HERO_ROUND_HEAD_RX.search(sentence)
        if hero and _CLOTHING_TYPE_B_RX.search(sentence):
            return True
    return False


def _mouth_types(text: str) -> set:
    """Русский: индексы канонических типов рта, найденных в тексте (порядок — как в _MOUTH_TYPE_RXS)."""
    return {i for i, rx in enumerate(_MOUTH_TYPE_RXS) if rx.search(text)}


def _has_multiple_characters(text: str) -> bool:
    """Русский: в кадре больше одного персонажа.

    Да, если есть группа; есть главный герой и второй персонаж по роли; или второй персонаж назван
    по роли два раза и более как новое введение. Повтор «the farmer» (определённое слово перед ролью)
    и соседние слова одной фразы («adult figure») вторым персонажем не считаются.
    """
    if _GROUP_WORDS_RX.search(text):
        return True
    low = text.lower()
    if "white skin" in low and "natural skin" in low:
        return True
    if _HERO_NAME_RX.search(text) and _SECOND_CHARACTER_RX.search(text):
        return True
    introductions = 0
    last_end = None
    for m in _SECOND_CHARACTER_RX.finditer(text):
        adjacent = last_end is not None and m.start() - last_end <= 2   # «adult figure»: одна фраза
        last_end = m.end()
        if adjacent:
            continue
        before = re.findall(r"\b\w+\b", text[:m.start()])[-3:]
        if any(w.lower() in _DEFINITE_WORDS for w in before):           # «the farmer»: тот же персонаж
            continue
        introductions += 1
        if introductions >= 2:
            return True
    return False


def _mouth_conflict(text: str) -> bool:
    """Рот «выше» головы или два разных взаимоисключающих рта у одного персонажа.

    Русский: один персонаж (в том числе названный по роли и повторно: «a farmer … the farmer») — два разных
    типа рта в тексте конфликт. Повтор одного и того же типа не конфликт. Если персонажей несколько (группа
    или второй персонаж по роли), конфликт только когда оба рта стоят в одной клаузе с одной ссылкой на персонажа.
    """
    if _MOUTH_ABOVE_RX.search(text):
        return True
    if len(_mouth_types(text)) < 2:
        return False
    if not _has_multiple_characters(text):
        # Русский: одиночный персонаж — нужна хотя бы одна ссылка на персонажа в тексте
        return bool(_SINGLE_CHARACTER_RX.search(text) or _SECOND_CHARACTER_RX.search(text))
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        for clause in _CLAUSE_SPLIT_RX.split(sentence):
            if len(_mouth_types(clause)) >= 2 and len(_CHARACTER_REF_RX.findall(clause)) <= 1:
                return True
    return False


def _batch_style_reasons(text: str, setting: str = "", hero_canon: str = "stick") -> list:
    """cartoon_photos (batch_passage): причины разбора по одному клипу. Пусто — всё в порядке.

    Русский: все проверки — по этому клипу (без квот на пакет): канон героя, «free of X», пустая табличка,
    надпись на обычной сцене, «zero …», одежда типа B на герое типа A, рот, длинная надпись.
    """
    reasons: list = []
    low = text.lower()
    hero_parts = ("white skin",) if hero_canon == "white_skin" else _HERO_CANON_PARTS
    if _HERO_NAME_RX.search(text) and not all(part in low for part in hero_parts):
        reasons.append(_HERO_CANON_REASON)
    if _FREE_OF_RX.search(text):
        reasons.append(_FREE_OF_REASON)
    if _blank_card(text):
        reasons.append(_BLANK_CARD_REASON)
    if _OVERLAY_CARRIER_RX.search(text):
        reasons.append(_OVERLAY_CARRIER_REASON)
    if (frame_has_lettering(text) and _ordinary_layout(text, setting)
            and not _DIEGETIC_SIGN_RX.search(text)
            and not _ANALYTIC_RX.search(text)
            and not _ANALYTIC_RX.search(setting or "")
            and not re.search(r"\d", text)
            and not _ROMAN_TOKEN_RX.search(text)):
        reasons.append(_UNAUTH_TEXT_REASON)
    if _ZERO_RX.search(text):
        reasons.append(_ZERO_PHRASE_REASON)
    if hero_canon != "white_skin" and _type_b_on_hero(text):
        reasons.append(_TYPE_B_ON_HERO_REASON)
    if _mouth_conflict(text):
        reasons.append(_MOUTH_REASON)
    if _label_too_long(text):
        reasons.append(_LONG_LABEL_REASON)
    if _TYPE_LABEL_RX.search(text):
        reasons.append(_TYPE_LABEL_REASON)
    if _SITUATIONAL_RX.search(text):
        reasons.append(_SITUATIONAL_REASON)
    return reasons


def _find_all_problems(text: str, cfg: PromptConfig, refs=None, segment_text=None, textless: bool = False,
                       setting: str = "") -> list:
    """Нарушения промпта: запрещённые типы кадра, маркеры и содержание кадра; для фото ещё движение камеры.
    refs: валидный список номеров сегмента (только при refs_enabled): метки <imageN> должны совпадать с ним.
    segment_text: реплика текущего сегмента; надпись в кадре проверяется по ней (только при dangling_text_check)."""
    problems = find_problems(text, cfg.media, cfg.relaxed_rules, cfg.max_characters, cfg.rules, segment_text,
                             textless=textless)
    if cfg.media == "image":
        problems += [make_problem(PROBLEM_CAMERA_MOTION, m) for m in find_camera_motion(text)]
    if not cfg.refs_enabled:
        # метки без референсов — нарушение (очередь исправлений); барьер перед выдачей их удалит, если повтор не помог
        problems += [make_problem(PROBLEM_REF_TAG, m.group(0)) for m in _REF_TAG_RX.finditer(text)]
    if cfg.refs_enabled and refs is not None:
        problems += _ref_fix_problems(text, refs, [])
        if _combo_bad(refs, cfg):
            problems.append(f"{REF_CODE_INVALID}: «{REF_COMBO_HINT}»")
    if cfg.batch_passage:
        # Русский: причины разбора — как у прочих флагов стиля, чтобы повтор получил английскую подсказку
        problems += [_PARSE_PREFIX + r for r in _batch_style_reasons(text, setting, cfg.rules.hero_canon)]
    return list(dict.fromkeys(problems))


def _strip_image_tags_without_refs(results: list, cfg: PromptConfig) -> int:
    """Барьер перед выдачей: при refs_enabled: false убирает все метки <imageN> из текста промптов.
    Выполняется после кругов исправления; для профилей с референсами ничего не делает. Возвращает число меток."""
    if cfg.refs_enabled:
        return 0
    removed = 0
    for r in results:
        new, n = _IMAGE_TAG_RX.subn("", r.prompt or "")
        if n:
            r.prompt = " ".join(new.split())
            removed += n
        if r.prompt_raw:
            r.prompt_raw = " ".join(_IMAGE_TAG_RX.sub("", r.prompt_raw).split())
    if removed:
        log.warning("Удалено меток <imageN> из промптов без референсов: %d.", removed)
    return removed


def _num_ranges(nums: list) -> str:
    """Номера списком диапазонов: «3-5, 9». Пусто, если номеров нет."""
    spans: list = []
    for n in sorted(set(nums)):
        if spans and n == spans[-1][1] + 1:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def _wave_summary(job) -> None:
    """Итог волны перед выходом с ошибкой: клипы с нарушениями, не исправленные, и клипы, оставшиеся в очереди.

    Вызывается перед каждым raise в generate_prompts, после abandon_queue. Потоки волны уже завершены,
    поэтому out и очередь читаются без замков; модель не вызывается.
    """
    unfixed = [c.num for c in job.out.values() if c.needs_review and c.rework_pending]
    log.info("[%s] Итог волны до остановки: не исправлено клипов %d, номера: %s; в очереди исправлений клипов %d.",
             job.wave, len(unfixed), _num_ranges(unfixed) or "нет", len(job.rework_queue))


def _fail_unfixed(results: list, cfg: PromptConfig) -> None:
    """on_unfixed == «fail»: клипы, оставшиеся с нарушениями после всех кругов, останавливают прогон.

    Вызывается после обеих волн, до генерации фото и видео. Уже записанные в prompts.json промпты
    не удаляются: батчи сохраняются по ходу, поэтому повторный запуск продолжит с места остановки.
    """
    bad = [r for r in results if r.needs_review]
    if not bad:
        return
    parts = [f"сегмент {r.num}: {r.review_reason or 'нарушение'}" for r in bad]
    log.warning("Прогон остановлен (on_unfixed: fail): клипов с нарушениями %d.", len(bad))
    raise GeminiError(
        "Ошибка: после исправлений остались промпты с нарушениями (профиль с on_unfixed: fail), "
        "генерация не запущена. " + "; ".join(parts) + ". Уже сохранённые промпты в prompts.json не удалены.")


# fail_fast: фиксированные коды причин и их русские подписи. Текст причины в сообщение не попадает:
# он может содержать фрагмент промпта из ответа модели (make_problem), а сообщение печатается в журнал.
FAIL_FAST_LABELS = {
    "empty": "пустой ответ",
    "not_json": "ответ не является JSON",
    "not_array": "ожидался JSON-массив",
    "refs": "неверные refs или метки <imageN>",
    "segment": "нарушение у сегмента: номер, пустой текст, ограничения или стиль",
    "content": "нарушение в тексте промпта: запрещённый тип кадра, маркер или содержание",
    "other": "прочее нарушение ответа",
}


def _is_refs_reason(text: str) -> bool:
    return text.startswith("refs:") or _is_ref_problem(text)


def _parse_slug(problems: list, expected: list) -> str:
    """Код причины первой проблемы разбора (в том числе fail_all: пустой ответ, не JSON, не массив)."""
    if not problems:
        return "other"
    first = problems[0]
    if first.reason == "пустой ответ":
        return "empty"
    if first.reason == "ответ не является JSON":
        return "not_json"
    if first.reason == "ожидался JSON-массив":
        return "not_array"
    if _is_refs_reason(first.reason):
        return "refs"
    if first.num is not None and first.num in set(expected):
        return "segment"
    return "other"


def _content_slug(found: list) -> str:
    """Код причины нарушения в тексте промпта (шаг 6)."""
    return "refs" if _is_refs_reason(found[0]) else "content"


def _dump_raw(cfg: PromptConfig, batch_nums: list, slug: str, raw: str) -> None:
    """fail_fast: сырой ответ батча с проблемой пишется в <raw_dir>/batch_<первый>-<последний>_<код>.txt.
    Только при проблеме и только если raw_dir задан. В журнал текст не попадает: только путь файла.
    Сбой записи не скрывает ошибку батча."""
    if not cfg.raw_dir:
        return
    path = Path(cfg.raw_dir) / f"batch_{batch_nums[0]}-{batch_nums[-1]}_{slug}.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(raw if isinstance(raw, str) else "")
    except Exception as exc:  # noqa: BLE001
        log.warning("Не удалось записать сырой ответ модели в файл %s (%s).", path, type(exc).__name__)


def _dump_debug(cfg: PromptConfig, system, user) -> None:
    """fail_fast: системная инструкция и текст запроса батча с проблемой пишутся в <родитель raw_dir>/debug/
    (system_instruction.txt, user_request.txt). Только при проблеме и только если raw_dir задан.
    В журнал содержимое не попадает: только путь к папке. Сбой записи не скрывает ошибку батча."""
    if not cfg.raw_dir:
        return
    folder = Path(cfg.raw_dir).parent / "debug"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in (("system_instruction.txt", system), ("user_request.txt", user)):
            if text is None:
                continue
            with open(folder / name, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
    except Exception:  # noqa: BLE001
        log.warning("Не удалось записать отладочные файлы промпта в папку %s.", folder)


def _dump_response(cfg: PromptConfig, wave: str, rnd: int, batch: str, raw: str) -> None:
    """Диагностика: сырой текст ответа модели пишется в <raw_dir>/<ниша>_<волна>_<круг>_<батч>.txt.

    Круг 0 — главные батчи (первый ответ), круг N — исправления раунда N; батч — метка батча или номер пакета
    исправления; повтор формата — метка с суффиксом r<k>. Только при dump_raw_responses и заданном raw_dir.
    Сбой записи не поднимается: предупреждение с путём, без текста ответа. Файлы не удаляются."""
    if not getattr(cfg, "dump_raw_responses", False) or not getattr(cfg, "raw_dir", None):
        return
    path = Path(cfg.raw_dir) / f"{cfg.niche}_{wave}_{rnd}_{batch}.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(raw if isinstance(raw, str) else "")
    except Exception as exc:  # noqa: BLE001
        log.warning("Не удалось записать сырой ответ модели в файл %s (%s).", path, type(exc).__name__)


def _fail_fast_stop(cfg: PromptConfig, batch_nums: list, bad_nums: list, slug: str, raw: str,
                    rule_label: Optional[str] = None, system: Optional[str] = None,
                    user: Optional[str] = None) -> None:
    """fail_fast: первая проблема останавливает прогон. Сырой ответ уходит в файл, затем GeminiError. Повтора нет.
    rule_label: фиксированная русская подпись правила (из таблиц кодов); без неё — общая подпись по slug.
    system, user: системная инструкция и текст запроса батча для отладочных файлов (только при raw_dir)."""
    _dump_raw(cfg, batch_nums, slug, raw)
    _dump_debug(cfg, system, user)
    shown = _num_ranges(list(bad_nums)) or "нет"
    raise GeminiError(
        f"Ошибка: проверка промптов остановлена (fail_fast): батч {batch_nums[0]}-{batch_nums[-1]}, "
        f"клипы с нарушением: {shown}; причина: {rule_label or FAIL_FAST_LABELS[slug]}. "
        "Повтор и исправления не запускались.")


def _segment_rule_label(problems: list) -> Optional[str]:
    """Подпись правила для fail_fast по первой проблеме сегмента. Код в разборе не передаётся, поэтому подпись
    берётся только тогда, когда причина совпадает с фиксированной подписью правила; иначе None (общая подпись)."""
    if not problems:
        return None
    reason = problems[0].reason
    fixed = set(CONTENT_REASON_RU.values()) | {r for _, r, _ in _STYLE_RULES}
    return reason if reason in fixed else None


def _content_rule_label(found: list, max_characters: Optional[int] = None) -> Optional[str]:
    """Подпись правила для fail_fast по первому нарушению текста промпта (код до «: » в записи make_problem).
    Только при заданном max_characters (ниша с лимитом персонажей), иначе общая подпись — как раньше.
    None для refs и для неизвестного кода: тогда общая подпись."""
    if max_characters is None or _content_slug(found) != "content":
        return None
    return problem_label(problem_code(found[0]))


_CONTENT_CODE_BY_REASON = {reason: code for code, reason in CONTENT_REASON_RU.items()}


def ethnicity_problems(prompt: str, n: int, texts: Optional[dict]) -> list:
    """Русский: нарушения внешности клипа n с фрагментами, как «код: «фрагмент»» (очередь исправлений).

    Окно проверки — текст сегментов n-1, n, n+1 (как у разбора). Нет texts или номера в нём — пусто.
    Фрагменты берутся из промпта без стиля (prompt_raw или prompt до стиля)."""
    if texts is None or n not in texts:
        return []
    window = " ".join(str(texts.get(k) or "") for k in (n - 1, n, n + 1))
    return [make_problem(PROBLEM_ETHNICITY, frag) for frag in ethnicity_hits(prompt, window)]


_ETHNICITY_REASON = CONTENT_REASON_RU[PROBLEM_ETHNICITY]   # причина внешности без фрагмента (разбор ответа)


def _merge_parse_reasons(found: list, reasons) -> list:
    """Добавляет к находкам find_problems причины разбора («разбор: причина») и не дублирует уже покрытое.

    Причина пропускается, если находка с тем же смыслом уже есть: содержание с тем же кодом; тег <imageN> без
    референсов при PROBLEM_REF_TAG; refs и метки при коде refs_invalid или label_mismatch. Этнос не пропускается:
    find_problems его не проверяет. Порядок: сначала находки, затем причины разбора по порядку появления."""
    codes = {problem_code(p) for p in found}
    out = list(found)
    for reason in dict.fromkeys(x.strip() for x in reasons):
        if not reason:
            continue
        code = _CONTENT_CODE_BY_REASON.get(reason)
        if code is not None and code in codes:
            continue
        if reason == REF_TAG_REASON and PROBLEM_REF_TAG in codes:
            continue
        if (reason.startswith("refs:") or reason in (LABEL_REASON, REF_REASON_COMBO)) \
                and codes & {REF_CODE_INVALID, REF_CODE_LABELS}:
            continue
        out.append(_PARSE_PREFIX + reason)
    return list(dict.fromkeys(out))


_DUP_REASON = "номер повторяется в ответе"   # причина дубликата номера: относится к формату ответа


