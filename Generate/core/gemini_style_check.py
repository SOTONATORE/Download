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
    from .gemini_types import (GeminiInputError,REF_MAX)
except ImportError:  # pragma: no cover
    from gemini_types import (GeminiInputError,REF_MAX)  # type: ignore

_GARBAGE_PATTERNS = [
    (re.compile(r"```"), "markdown-ограждение"),
    # служебные формы: segment_index, «Segment 4», «segment #4», «Segment:» в начале.
    # Обычное слово («a segment of the wall») не мусор.
    (re.compile(r"\bsegment_index\b|\bsegment\s*#?\d+|^\s*segment\s*[:#\-]", re.I),
     "служебный маркер «segment»"),
    (re.compile(r"^\s*#+\s"), "markdown-заголовок"),
    # номер-метка в начале: «[3]», «12: », «3. », «4) »; «35-year-old», «2.5 m», «12:30» не мусор.
    (re.compile(r"^\s*(?:\[\d+\]|#?\d+\s*[:.)\-\u2013\u2014](?:\s|$))"), "номер в начале"),
    (re.compile(r"[\"']prompt[\"']\s*:"), "обломок JSON"),
]


def _garbage_reason(prompt: str) -> str:
    for rx, name in _GARBAGE_PATTERNS:
        if rx.search(prompt):
            return f"служебный мусор: {name}"
    return ""


# Проверка стиля по правилам models/<профиль>/prompts/style.md: отрицания, кавычки, keyword spam, эмоциональные метки.
# Цифры намеренно не запрещены ("35-year-old", "3 candles" допустимы).
# Формат: (регулярка, причина для needs_review, подсказка для Gemini при повторном запросе).
# причина правила art_medium (отключается профилем: relaxed_rules); вынесена, чтобы пропуск знал, какое правило снять
_ART_MEDIUM_REASON = "стиль: художественная техника"
# причина правила emotion (отключается профилем: relaxed_rules); вынесена, чтобы пропуск знал, какое правило снять
_EMOTION_REASON = "стиль: эмоциональная метка"
_NEGATION_REASON = "стиль: отрицание"
# префикс причины, пришедшей с разбора ответа на исправление: такие причины не проходят через таблицы кодов нарушений
_PARSE_PREFIX = "разбор: "
# cartoon_photos (batch_passage): канон главного героя и позитивная формулировка вместо «free of X»
_HERO_CANON_REASON = "персонаж: неполное описание главного героя"
_FREE_OF_REASON = "стиль: «free of» вместо позитивного описания"
_HERO_NAME_RX = re.compile(r"\bmain character\b", re.I)
_HERO_CANON_PARTS = ("round head", "stick")
# «free of» и следом (до двух слов) визуальное существительное; «free of quotation marks» не ловится
# Русский: per-clip проверки batch_passage (без квот по пакету); английские подсказки — в _parse_hint_en
_BLANK_CARD_REASON = "надпись: пустая табличка или карточка без текста"
_UNAUTH_TEXT_REASON = "надпись: текст на обычной сцене без разрешения"
_OVERLAY_CARRIER_REASON = "надпись: запрещённая плашка или карточка поверх кадра"
_ZERO_PHRASE_REASON = "стиль: «zero» вместо позитивного описания"
_TYPE_B_ON_HERO_REASON = "персонаж: одежда типа B на главном герое типа A"
_MOUTH_REASON = "персонаж: рот противоречит себе или вынесен над головой"
_LONG_LABEL_REASON = "надпись: слишком длинная надпись (больше 4 слов или 26 символов)"
# внутренние метки типов персонажей («type A», «type C mascot») и служебное слово «situational» не должны попадать в кадр
_TYPE_LABEL_REASON = "персонаж: внутренняя метка типа (type A / type B / type C)"
_SITUATIONAL_REASON = "стиль: служебное слово «situational» в описании предмета"
_TYPE_LABEL_RX = re.compile(r"\btype\s+[abc]\b(?:\s+(?:mascot|character|cartoon|figure))?", re.IGNORECASE)
_SITUATIONAL_RX = re.compile(r"\bsituational\b", re.IGNORECASE)
_CARD_WORDS_RX = re.compile(r"\b(?:label card|title plaque|accent plaque|framed plaque|header band|nameplate)s?\b", re.I)
_OVERLAY_CARRIER_RX = re.compile(
    r"\b(?:label card|title plaque|accent plaque|framed plaque|header band|number card)s?\b", re.I)
_DIEGETIC_SIGN_RX = re.compile(
    r"\b(?:shop sign|storefront sign|street sign|harbor sign|harbour sign|wooden sign|signboard|"
    r"awning|street plaque|market sign|bakery sign)s?\b", re.I)
_READ_WORDS_RX = re.compile(r"\b(?:read|reads|reading)\b|:", re.I)
_ORDINARY_MODES = frozenset({"wide", "medium", "macro", "overhead", "spotlight", "podium", "neat"})
_ORDINARY_OPENER_RX = re.compile(r"^\W*(?:an?|the)?\s*(?:[\w-]+\s+){0,2}?(wide|medium|macro|overhead|spotlight|podium|neat)\b",
                                 re.I)
_ANALYTIC_RX = re.compile(r"\b(?:chart|timeline|split|scale|balance|diagram|cutaway|cross-section|checklist|process)\b"
                          r"|(?<!label )(?<!title )\bcard\b", re.I)
_ROMAN_TOKEN_RX = re.compile(r"\b[IVXLCDM]{2,6}\b")
_ZERO_RX = re.compile(r"\bzero\s+(?:characters?|people|persons?|figures?|text|labels?|words?|plaques?|signs?|numbers?|"
                      r"objects?|others?)\b", re.I)
_CLOTHING_TYPE_B_RX = re.compile(r"\b(?:shirts?|trousers|pants|sweaters?|jackets?|overalls|boots|lab coats?|suits?)\b", re.I)
_HERO_ROUND_HEAD_RX = re.compile(r"\bpure-white round head\b", re.I)
_MOUTH_ABOVE_RX = re.compile(r"\bmouth\b[^.]{0,25}\babove\b", re.I)
# Русский: четыре канонических типа рта из style.md; два разных типа у одного персонажа — конфликт, один тип дважды — нет
_MOUTH_TYPE_RXS = (
    re.compile(r"\bclosed-line mouth\b", re.I),
    re.compile(r"\bclosed-line smile\b", re.I),
    re.compile(r"\bopen O-shaped mouth\b", re.I),
    re.compile(r"\b(?:wavy worried|worried wavy) mouth\b", re.I),
)
# Русский: определённые слова перед ссылкой на персонажа — повтор того же персонажа («the farmer»), не второй
_DEFINITE_WORDS = frozenset({"the", "his", "her", "their", "its", "this", "that", "such"})
_GROUP_WORDS_RX = re.compile(r"\b(?:two|three|four|five|several|many|group|crowd|villagers|people|men|women|figures|children)\b",
                             re.I)
_SINGLE_CHARACTER_RX = re.compile(r"\bcharacter\b", re.I)
# Второй персонаж в кадре (названный по роли): «adult figure», «the farmer», «a historical figure» и т.п.
_SECOND_CHARACTER_RX = re.compile(r"\b(?:adults?|child|children|figures?|farmers?|scientists?|chefs?|miners?|men|man|"
                                  r"women|woman|persons?|microbes?|villagers?|boys?|girls?|"
                                  r"colleagues?|boss(?:es)?|managers?|directors?|bankers?|advisors?|notar(?:y|ies)|"
                                  r"lawyers?|clients?|partners?|employees?|supervisors?|clerks?|waiters?|friends?|"
                                  r"neighbou?rs?|relatives?)\b", re.I)
# Ссылка на персонажа внутри предложения: по ней режем клаузы («..., and the adult has ...»)
_CHARACTER_REF_RX = re.compile(r"\b(?:main character|character|adults?|child|figures?|farmers?|scientists?|chefs?|"
                               r"miners?|men|man|women|woman|persons?|microbes?|villagers?|boys?|girls?|"
                               r"colleagues?|boss(?:es)?|managers?|directors?|bankers?|advisors?|notar(?:y|ies)|"
                               r"lawyers?|clients?|partners?|employees?|supervisors?|clerks?|waiters?|friends?|"
                               r"neighbou?rs?|relatives?)\b", re.I)
# Граница клаузы: «; », «, while» или «and» перед новой ссылкой на персонажа («and one», «and the other» — тоже)
_CLAUSE_SPLIT_RX = re.compile(r";|,\s*while\b|\s+and\s+(?=(?:the\s+|an?\s+)?(?:main character|character|adults?|child|"
                              r"figures?|farmers?|scientists?|chefs?|miners?|men|man|women|woman|persons?|microbes?|"
                              r"villagers?|boys?|girls?|colleagues?|boss(?:es)?|managers?|directors?|bankers?|"
                              r"advisors?|notar(?:y|ies)|lawyers?|clients?|partners?|employees?|supervisors?|clerks?|"
                              r"waiters?|friends?|neighbou?rs?|relatives?|one|another|other)\b)", re.I)
# «reads/reading <LABEL>»: метка до «in … lettering», запятой, точки, строчного продолжения или конца
# Французские апострофы внутри метки (L'EAU, D'OR, C'EST) не обрезают надпись; строчные латинские с диакритикой включены
_READ_LABEL_RX = re.compile(
    r"\b(?i:reads?|reading)\s+(?:the\s+)?(?:words?\s+|text\s+|label\s+)?[\"'\u201c\u00ab]?"
    r"([^\n,.;\"\u201d\u00bb]+?)"
    r"(?=\s+(?i:in)\s|\s+[a-z\u00e0-\u00ff\u0153\u0430-\u044f\u0451]|[\"'\u201d\u00bb]?\s*[,.;]|$)"
)
_FREE_OF_RX = re.compile(r"\bfree of\s+(?:[\w-]+\s+){0,2}?(?:words?|text|labels?|smoke|fire|wood|clothing|headwear|"
                         r"expressions?|smiling|smile|stick limbs?|crowds?)\b", re.I)
_STYLE_RULES = [
    (re.compile(r"\b(?:no|not|without|never|nothing|nobody|none|"
                r"(?:don|doesn|isn|aren|can|won)['\u2019]?t|cannot)\b", re.I),
     _NEGATION_REASON,
     "Remove negations (no, not, without, never, nothing); describe only what is present."),
    (re.compile(r"[\"\u201c\u201d\u00ab\u00bb]"),
     "стиль: кавычки",
     "Remove quotation marks and any spoken or written words."),
    (re.compile(r"\b(?:4k|8k|uhd|masterpiece|trending|ultra[- ]detailed|highly detailed|"
                r"photorealistic|hyperrealistic|render\s+(?:engine|farm)|rendered|octane|unreal[ -]engine)\b", re.I),
     "стиль: keyword spam",
     "Remove photo and render terms such as 4k, 8k, UHD, photorealistic, masterpiece, trending, "
     "rendered, rendering, render, octane, unreal engine."),
    (re.compile(r"\b(?:thoughtful|pensive|contemplative|melancholy|melancholic|wistful|"
                r"nostalgic|solemn|somber|sombre|serene|peaceful|tense|anxious|mysterious|"
                r"eerie|haunting|majestic|epic|cinematic|sad|lonely|hopeless|hopeful|"
                r"confused|happy|angry|afraid|scared|joyful|stillness)\b", re.I),
     _EMOTION_REASON,
     "Replace mood or emotion words (thoughtful, solemn, serene, tense, cinematic, stillness) "
     "with visible physical cues or concrete objects."),
    (re.compile(r"\b(?:film\s+(?:still|grain)|anamorphic|bokeh|depth\s+of\s+field|35\s?mm|"
                r"lens|shot\s+on\s+(?:a\s+|an\s+)?(?:camera|film)|aperture|focal\s+length)\b", re.I),
     "стиль: кино и камера",
     "Remove film and lens terms such as film grain, anamorphic, bokeh, depth of field, 35mm, lens, "
     "aperture, focal length, shot on. For a magnifying glass write round glass disc or magnifier, never lens. "
     "Describe only the scene and its one camera move."),
    (re.compile(r"\b(?:illustrations?|cartoons?|anime|watercolou?r|oil\s+painting|sketch(?:es)?|"
                r"stickmen?|pixel\s+art)\b", re.I),
     _ART_MEDIUM_REASON,
     "Remove art-medium words such as illustration, cartoon, anime, watercolor, oil painting, sketch, "
     "stickman, pixel art. Describe the real scene instead."),
]
_STYLE_HINTS = {reason: hint for _, reason, hint in _STYLE_RULES}


_STYLE_HINTS.update(CONTENT_HINT_BY_REASON)  # подсказки для повтора по содержанию кадра

# Проверка refs и меток <imageN> (только профили с refs_enabled). Причины — русские (журнал и повтор),
# подсказки — английские (текст повтора, уходит в модель).
REF_REASON_MISSING = "refs: поле отсутствует"
REF_REASON_NOT_LIST = "refs: не список"
REF_REASON_NOT_INT = "refs: не целые числа"
REF_REASON_RANGE = "refs: номер вне 1…10"
REF_REASON_DUP = "refs: повторяющиеся номера"
LABEL_REASON = "метки <imageN>: не совпадают с refs сегмента"
REF_REASON_COMBO = "refs: сочетание не разрешено профилем"
REF_COMBO_HINT = "Use only one of the allowed reference combinations listed in the style guide."
REF_CODE_INVALID = "refs_invalid"
REF_CODE_LABELS = "label_mismatch"
_LABEL_RX = re.compile(r"<image(\d+)>")
_REF_HINT_TEXT = ("Use the tags <image1>…<imageN>, where N is the number of entries in the refs list of this "
                  "segment, numbered from 1 in ascending order of the refs numbers.")
_STYLE_HINTS.update({
    REF_REASON_MISSING: "Return a refs list of integers for this segment.",
    REF_REASON_NOT_LIST: "Return refs as a JSON list of integers.",
    REF_REASON_NOT_INT: "Return refs as integers only.",
    REF_REASON_RANGE: "Each refs number must be between 1 and 10.",
    REF_REASON_DUP: "Return each refs number only once.",
    LABEL_REASON: _REF_HINT_TEXT,
    REF_REASON_COMBO: REF_COMBO_HINT,
})


def _range_reason(limit: int) -> str:
    """Причина «номер вне 1…limit». Для лимита REF_MAX — прежний текст REF_REASON_RANGE."""
    if limit == REF_MAX:
        return REF_REASON_RANGE
    return f"refs: номер вне 1…{limit} (в нише {limit} референсов)"


# подсказка для повтора при любом числе референсов профиля (1…REF_MAX); для REF_MAX текст тот же, что выше
_STYLE_HINTS.update({_range_reason(k): f"Each refs number must be between 1 and {k}." for k in range(1, REF_MAX + 1)})

# Метки <imageN> и ref_N без референсов (refs_enabled: false): причина для повтора и барьер перед выдачей.
# Для профилей с референсами эти проверки не выполняются.
_REF_TAG_RX = re.compile(r"<image\d+>|\bref_\d+\b")
_IMAGE_TAG_RX = re.compile(r"<image\d+>")
REF_TAG_REASON = "метки <imageN> или ref_N при выключенных референсах"
_STYLE_HINTS.update({REF_TAG_REASON: "Do not write <imageN> or ref_N tags; this niche has no reference images. "
                                     "Describe the scene in words only."})


def _check_refs(value: Any, limit: int = REF_MAX) -> tuple:
    """(отсортированный список или None, причины). Пустой список допустим (сегмент без референсов).
    limit: число референсов профиля (ref_max); без аргумента — REF_MAX, как раньше."""
    if value is None:
        return None, [REF_REASON_MISSING]
    if not isinstance(value, list):
        return None, [REF_REASON_NOT_LIST]
    if any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        return None, [REF_REASON_NOT_INT]
    if any(v < 1 or v > limit for v in value):
        return None, [_range_reason(limit)]
    if len(set(value)) != len(value):
        return None, [REF_REASON_DUP]
    return sorted(value), []


def _combo_bad(refs, cfg) -> bool:
    """True, если отсортированные refs сегмента не равны ни одному разрешённому сочетанию профиля.
    Без allowed_refs или при невалидном refs — False (проверка сочетания не применяется)."""
    if cfg.allowed_refs is None or refs is None:
        return False
    return tuple(sorted(refs)) not in cfg.allowed_refs


def _label_detail(prompt: str, refs: list) -> str:
    """Пусто, если метки <imageN> совпадают с 1…len(refs); иначе английское описание для повтора."""
    found = sorted(set(int(m) for m in _LABEL_RX.findall(prompt or "")))
    expected = list(range(1, len(refs) + 1))
    if found == expected:
        return ""
    tags = ", ".join(f"<image{n}>" for n in found) or "none"
    want = (f"<image1>…<image{len(refs)}>" if refs else "no <imageN> tags")
    return f"tags {tags} found, expected {want} for {len(refs)} refs"


def _normalise_labels(prompt: str, refs) -> str:
    """Метки <imageN> переводятся из номеров референсов в позиции в refs (только профили с refs_enabled).

    Модель пишет номер референса (<image6> для референса 6), а ComfyUI и проверка меток ждут позицию в refs
    (1…len(refs)). Если каждая метка — номер из refs, она заменяется на позицию + 1. Если номера не из refs,
    текст не меняется: модель могла написать позиции, и проверка меток решит. refs: проверенный список или None;
    при None текст не меняется, метки проверит _label_reasons как раньше.
    """
    if refs is None or not prompt:
        return prompt
    found = [int(m) for m in _LABEL_RX.findall(prompt)]
    if not found:
        return prompt
    pos = {n: i + 1 for i, n in enumerate(refs)}
    if all(n in pos for n in found):
        return _LABEL_RX.sub(lambda m: f"<image{pos[int(m.group(1))]}>", prompt)
    return prompt


def _label_reasons(prompt: str, refs) -> list:
    """Причина меток для parse_and_validate (русская). Только когда refs валидны."""
    return [LABEL_REASON] if refs is not None and _label_detail(prompt, refs) else []


def _ref_fix_problems(prompt: str, refs, invalid_reasons: list) -> list:
    """Строки очереди исправлений для меток и refs: «код: «описание»», описание английское."""
    out = []
    if refs is not None:
        detail = _label_detail(prompt, refs)
        if detail:
            out.append(f"{REF_CODE_LABELS}: «{detail}»")
    elif invalid_reasons:
        if REF_REASON_COMBO in invalid_reasons:
            out.append(f"{REF_CODE_INVALID}: «{REF_COMBO_HINT}»")
        else:
            out.append(f"{REF_CODE_INVALID}: «refs must be a list of distinct integers 1…10»")
    return out


def _is_ref_problem(problem: str) -> bool:
    return problem.partition(": ")[0] in (REF_CODE_LABELS, REF_CODE_INVALID)


_LENGTH_REASON_RX = re.compile(r"^длина \d+ больше лимита (\d+)")


def _parse_hint_en(item: str, hero_canon: str = "stick") -> str:
    """Английская подсказка для причины разбора: текст правила стиля, подсказка содержания (этнос), английские
    подсказки длины и служебного мусора; иначе общая (причина по-русски в запрос не идёт)."""
    reason = item[len(_PARSE_PREFIX):]
    for _rx, label, hint in _STYLE_RULES:
        if label == reason:
            return hint
    if reason == _HERO_CANON_REASON:
        if hero_canon == "white_skin":
            return ("Describe the main character in full: a proportional 2D adult man with pure flat white skin, "
                    "neat short dark hair, small solid black dot eyes, thin curved eyebrows, a simple curved-line "
                    "nose, one mouth expression on the face, and his consistent full outfit.")
        return ("Describe the main character in full: a smooth pure-white round head with a crisp black outline, "
                "small solid black dot eyes, curved eyebrows, and a plain solid-black stick body with stick arms, "
                "hands and legs.")
    if reason == _FREE_OF_REASON:
        return ("Replace each phrase of the form free of X with a positive description of what IS visible instead, "
                "for example a blank dark screen, a bare stick body, clear air or neutral animal features; "
                "never name the excluded item.")
    if reason == _BLANK_CARD_REASON:
        return ("Either write valid uppercase text from the Text line on the card or plaque, or remove the card or "
                "plaque completely.")
    if reason == _UNAUTH_TEXT_REASON:
        return ("Remove all plaques, label cards, header bands, pointer-arrow text and lettering; keep this "
                "ordinary scene text-free.")
    if reason == _OVERLAY_CARRIER_REASON:
        return ("Remove all floating or overlaid text carriers (label cards, title plaques, accent plaques, "
                "framed plaques, header bands, number cards); keep the frame as a pure text-free visual illustration.")
    if reason == _ZERO_PHRASE_REASON:
        return ("Do not write zero with a count; describe only the visible elements in positive wording, for example "
                "an empty path or one figure.")
    if reason == _TYPE_B_ON_HERO_REASON:
        return ("The Type A stick-body main character has a bare solid-black stick body and wears at most a "
                "situational hat, apron or backpack; remove the shirt, trousers or other Type B clothing from it.")
    if reason == _MOUTH_REASON:
        return ("Give the single character one consistent mouth expression placed directly on its face; "
                "do not place a mouth above the head.")
    if reason == _TYPE_LABEL_REASON:
        return ("Remove internal character-type labels such as type A, type B, type C mascot or type C character; "
                "keep only the natural visual description of the character.")
    if reason == _SITUATIONAL_REASON:
        return ("Remove the word situational and name the item naturally, for example farmer hat instead of "
                "situational farmer hat.")
    if reason == _LONG_LABEL_REASON:
        return ("Shorten the label to 1 or 2 words, at most 26 characters, or remove it.")
    if reason in CONTENT_HINT_BY_REASON:
        return CONTENT_HINT_BY_REASON[reason]
    if reason.startswith("длина "):
        m = _LENGTH_REASON_RX.match(reason)
        if m:
            return (f"Shorten the prompt to at most {m.group(1)} characters; "
                    "keep the subject, count, action and setting.")
        return "Shorten the prompt; keep the subject, count, action and setting."
    if reason.startswith("служебный мусор:"):
        return ("Remove service text, markup, placeholders or code-like fragments; "
                "write plain descriptive prose only.")
    return "Fix the problem found when the previous version was checked; keep the rest of the prompt."


# Маркер вида кадра в фрагменте причины «дубликат промпта» от mark_monotony_for_rework: «N mode=<вид>»
_VISUAL_MODE_MARKER_RX = re.compile(r"\bmode=([a-z][a-z \-]{0,30})")

# Английский текст повтора для клипа, повторившего недавний вид кадра этого батча (без списка мест)
VISUAL_MODE_REWORK_TEXT = (
    "This frame repeats a recent {mode} scene of this batch. Rewrite it so the scene is visibly different: "
    "change the setting or location, the background, the props or the composition. "
    "Do not keep the same arrangement with only a few words swapped. "
    "Keep the segment's meaning and the character canon. Output only the rewritten prompt.")

# Английский текст повтора для клипа-дубликата. Текст модели: сцена должна стать заметно другой.
DUPLICATE_REWORK_TEXT = (
    "This prompt is the same as the prompt of another clip. Rewrite it so the scene is visibly different: "
    "change the layout, the main focal object, the setting or the character's pose and action. "
    "Do not merely swap left and right, cloud placement, or grass and dirt colours. "
    "Keep the segment's meaning and the subject type. Output only the rewritten prompt.")


def _rework_text(problems: list, hero_canon: str = "stick") -> str:
    """Английский текст повтора для строк очереди: причины разбора — подсказкой, остальное как раньше."""
    # Русский: дубликат промпта — свой текст повтора; прочие причины в той же строке идут обычным путём
    dup = [p for p in problems if problem_code(p) == PROBLEM_DUPLICATE_PROMPT]
    if dup:
        others = [p for p in problems if problem_code(p) != PROBLEM_DUPLICATE_PROMPT]
        head = _rework_text(others, hero_canon=hero_canon) if others else ""
        # Русский: повтор вида кадра из batch_passage — своя подсказка; точный дубликат — прежний текст
        tail = DUPLICATE_REWORK_TEXT
        for p in dup:
            m = _VISUAL_MODE_MARKER_RX.search(p)
            if m and m.group(1).strip():
                tail = VISUAL_MODE_REWORK_TEXT.format(mode=" ".join(m.group(1).split()))
                break
        return (head + " " if head else "") + tail
    parse = [p for p in problems if p.startswith(_PARSE_PREFIX)]
    rest = [p for p in problems if not p.startswith(_PARSE_PREFIX)]
    base = ("Rewrite this prompt. Keep the subject, count, action and setting from the segment. "
            "Output only the rewritten prompt.") if parse and not rest else _rework_text_core(rest)
    hints = " ".join(dict.fromkeys(_parse_hint_en(p, hero_canon=hero_canon) for p in parse))
    return base + (" " + hints if hints else "")


def _rework_text_core(problems: list) -> str:
    """Английский текст повтора для строк очереди. Строки меток и refs — свой текст; остальные — как раньше."""
    ref_items = [p for p in problems if _is_ref_problem(p)]
    if not ref_items:
        return rework_remark(problems)
    base = rework_remark([p for p in problems if not _is_ref_problem(p)]) if len(ref_items) < len(problems) \
        else rework_remark([])
    lines = [p.partition(": ")[2] for p in ref_items]
    if any(p.partition(": ")[0] == REF_CODE_LABELS for p in ref_items):
        return base + " Fix the image labels so that they match the refs list of this segment: " + \
            " ".join(lines) + " Return the refs list unchanged unless a fix needs it."
    # только невалидный refs (без меток): просим исправить сам список
    return base + " Fix the refs list of this segment: " + " ".join(lines) + \
        " Return refs as a JSON list of integers."


def _problem_ru_any(problem: str) -> str:
    if problem.startswith(_PARSE_PREFIX):
        return problem[len(_PARSE_PREFIX):]
    if _is_ref_problem(problem):
        code, _, rest = problem.partition(": ")
        if code == REF_CODE_LABELS:
            head = LABEL_REASON
        elif rest == f"«{REF_COMBO_HINT}»":
            head = REF_REASON_COMBO
        else:
            head = REF_REASON_NOT_LIST
        return f"{head}: {rest}"
    return problem_ru(problem)


def _only_caps_matches(prompt: str, rx) -> bool:
    # Исключение для текста на кадре: если профиль снимает frame_text, отрицание, написанное только заглавными
    # словами из двух и более букв (например, «NO TOOLS» на табличке), правилом стиля не считается;
    # строчные и смешанные совпадения (no, No) по-прежнему нарушают правило.
    found = [m.group(0) for m in rx.finditer(prompt)]
    return bool(found) and all(len(t) >= 2 and t.isupper() for t in found)


def _style_reasons(prompt: str, media: str = "video", relaxed=frozenset(), max_characters: Optional[int] = None,
                   rules: Optional[RulesValues] = None) -> list:
    """Стилевые причины и причины содержания кадра (дети, толпа, мелкие предметы, речь и т. д.).
    relaxed: отключённые профилем правила; art_medium снимает стилевое правило, small_objects — в содержании."""
    style = [reason for rx, reason, _ in _STYLE_RULES
             if rx.search(prompt) and not (reason == _ART_MEDIUM_REASON and "art_medium" in relaxed)
             and not (reason == _NEGATION_REASON and "frame_text" in relaxed and _only_caps_matches(prompt, rx))
             and not (reason == _EMOTION_REASON and "emotion" in relaxed)]
    return style + content_reasons(prompt, media, relaxed, max_characters, rules)


# ---------------------------------------------------------------------------
# Профиль ниши: relaxed_rules, text_language, референсы. Поля читаются строками profile.yaml, без PyYAML.
# ---------------------------------------------------------------------------

def _profile_value(lines: list, key: str) -> Optional[str]:
    """Сырое значение поля верхнего уровня: регистр сохраняется, комментарий и кавычки убраны. Нет поля — None."""
    for ln in lines:
        if ln.startswith(key + ":"):
            return ln.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'") or None
    return None


def parse_flow_list(value: str, key: str, profile: str) -> list:
    """Список вида [a, b] из значения поля. Другой вид значения — ошибка по-русски."""
    text = (value or "").strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml {key} должен быть списком вида [a, b].")
    return [item.strip().strip("\"'") for item in text[1:-1].split(",") if item.strip()]


def parse_relaxed_rules(names: list, profile: str) -> frozenset:
    """relaxed_rules профиля: только id из RELAXABLE_RULES. Иное имя — ошибка при загрузке профиля."""
    bad = [n for n in names if n not in RELAXABLE_RULES]
    if bad:
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml в relaxed_rules недопустимо: "
            f"{', '.join(bad)}. Допустимые значения: {', '.join(sorted(RELAXABLE_RULES))}.")
    return frozenset(names)


def profile_relaxation(lines: list, profile: str) -> tuple:
    """(relaxed_rules, text_language) из строк profile.yaml. Нет ключей — (пусто, None), как раньше.

    text_language: None; «srt» (язык берётся из SRT прогона); или название языка латиницей (задано явно).
    frame_text без text_language — ошибка: правило «следующее правило» без языка указывало бы в пустоту.
    """
    raw_rules = _profile_value(lines, "relaxed_rules")
    names = parse_flow_list(raw_rules, "relaxed_rules", profile) if raw_rules is not None else []
    relaxed = parse_relaxed_rules(names, profile)
    # allow_text: true — текст в кадре разрешён: правило frame_text отключено; без поля или false — как раньше
    allow_text = _profile_value(lines, "allow_text")
    if allow_text not in (None, "true", "false"):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml allow_text должен быть true или false.")
    if allow_text == "true":
        relaxed = relaxed | {"frame_text"}
    text_language = _profile_value(lines, "text_language")
    if text_language is not None and text_language != "srt" and not re.fullmatch(r"[A-Za-z]+", text_language):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml text_language должен быть «srt» "
            f"или название языка латиницей, например Russian.")
    if "frame_text" in relaxed and text_language is None:
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml relaxed_rules содержит frame_text, "
            f"но text_language не задан: нужен язык текста в кадре.")
    return relaxed, text_language


# Разрешённые сочетания refs (allowed_refs): строки в кавычках, в каждой номера через запятую.
# parse_flow_list здесь не годится: он режет по каждой запятой, и «1,2» распалось бы на два номера.
_QUOTED_ITEM_RX = re.compile(r"""\s*(?:"([^"]*)"|'([^']*)')\s*""")


def _allowed_error(profile: str, detail: str) -> GeminiInputError:
    return GeminiInputError(f"Ошибка входных данных: в профиле {profile}/profile.yaml allowed_refs {detail}.")


def parse_allowed_refs(lines: list, profile: str):
    """frozenset отсортированных кортежей номеров из allowed_refs; нет поля — None (проверки нет).

    Каждая запись — строка в кавычках: номера от 1 до REF_MAX через запятую, без повторов.
    Иное — ошибка при загрузке профиля."""
    raw = _profile_value(lines, "allowed_refs")
    if raw is None:
        return None
    text = raw.strip()
    form = "должен быть списком вида [\"1\", \"1,2\"]"
    if not (text.startswith("[") and text.endswith("]")):
        raise _allowed_error(profile, form)
    inner = text[1:-1]
    items, pos = [], 0
    while True:
        m = _QUOTED_ITEM_RX.match(inner, pos)
        if m is None:
            raise _allowed_error(profile, form)
        items.append(m.group(1) if m.group(1) is not None else m.group(2))
        pos = m.end()
        if inner[pos:].strip() == "":
            break
        if not inner[pos:].lstrip().startswith(","):
            raise _allowed_error(profile, form)
        pos = inner.index(",", pos) + 1
    combos = set()
    for item in items:
        nums = item.split(",") if re.fullmatch(r"\d+(,\d+)*", item) else None
        values = [int(x) for x in nums] if nums else []
        if not values or any(v < 1 or v > REF_MAX for v in values) or len(set(values)) != len(values):
            raise _allowed_error(profile, f"содержит недопустимую запись «{item}»: нужны номера от 1 до "
                                              f"{REF_MAX} через запятую без повторов, например «1,2»")
        combos.add(tuple(sorted(values)))
    return frozenset(combos)


# Определение языка текста по SRT: библиотека lingua (lingua-language-detector, Generate/requirements-lang.txt).
# Решение о языке принимает lingua (detect_language_of) с минимальным относительным отрывом LINGUA_MIN_GAP.
# LINGUA_MIN_CONFIDENCE не участвует в решении: только для строки в логе. Не определено — ошибка с просьбой
# задать text_language явно.
SRT_MIN_LETTERS = 20          # меньше букв в тексте — язык не определяется
LINGUA_MIN_CONFIDENCE = 0.80  # только для лога: уверенность выбранного языка пишется в строку лога
LINGUA_MIN_GAP = 0.10         # минимальный относительный отрыв лучшего языка от второго (задаётся детектору)

_SRT_INDEX_RX = re.compile(r"^\s*\d+\s*$")
_SRT_TIMING_RX = re.compile(r"^\s*\d{2}:\d{2}:\d{2}[,.]\d{3}\s*-->")
_SRT_TAG_RX = re.compile(r"<[^>]*>|\{[^}]*\}")
_LINGUA_DETECTOR = None   # детектор строится один раз на процесс


