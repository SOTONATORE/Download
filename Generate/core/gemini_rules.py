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
    from .gemini_types import (GeminiInputError,PromptConfig)
    from .gemini_sentences import (strip_user_only)
except ImportError:  # pragma: no cover
    from gemini_types import (GeminiInputError,PromptConfig)  # type: ignore
    from gemini_sentences import (strip_user_only)  # type: ignore

PRESETS_DIR = Path(__file__).resolve().parent.parent / "model_profiles" / "presets" / "prompts"
_PRESET_RESERVED = {"README"}


def read_preset(preset: str) -> str:
    """Текст пресета (USER_ONLY вырезан). Общая проверка для cli (до аренды) и для системной инструкции.
    Ошибка — GeminiInputError с текстом на русском: имя недопустимо, файла нет или он пуст."""
    if not re.fullmatch(PROFILE_NAME_PATTERN, preset or "") or preset in _PRESET_RESERVED:
        raise GeminiInputError("Недопустимое имя пресета: допустимы латинские буквы, цифры, «_» и «-», "
                               "кроме README.")
    path = PRESETS_DIR / f"{preset}.md"
    if not path.is_file():
        raise GeminiInputError(f"Пресет «{preset}» не найден: нет файла presets/prompts/{preset}.md.")
    try:
        text = strip_user_only(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        raise GeminiInputError(f"Пресет «{preset}» не удалось прочитать: presets/prompts/{preset}.md.") from None
    if not text:
        raise GeminiInputError(f"Пресет «{preset}» пуст: в файле presets/prompts/{preset}.md нет текста.")
    return text


def read_niche_preset(path: str) -> str:
    """Текст файла пресета ниши (prompts/preset.md): USER_ONLY вырезан, как у именованного пресета."""
    file = Path(path)
    try:
        text = strip_user_only(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        raise GeminiInputError(f"Пресет ниши не удалось прочитать: {file}.") from None
    if not text:
        raise GeminiInputError(f"Пресет ниши пуст: в файле {file} нет текста.")
    return text


def preset_text(preset: str, niche_preset_file: Optional[str] = None) -> str:
    """Текст пресета для промптов: один путь для всех. Имя пресета задано — читается он, как прежде;
    «none» и есть файл пресета ниши — текст файла; иначе пусто."""
    if preset != PRESET_NONE:
        return read_preset(preset)
    if niche_preset_file:
        return read_niche_preset(niche_preset_file)
    return ""


def attach_style(prompt: str, style_text: str) -> str:
    """Дописывает текст стиля в конец готового промпта через «. ». Пустой стиль — промпт без изменений."""
    if not style_text:
        return prompt
    # модель уже дописала стиль в конец промпта: второй раз не добавляем (сравнение без точки на конце)
    body = prompt.rstrip()
    style_core = style_text.strip().rstrip(".")
    if style_core and body.rstrip(".").endswith(style_core):
        return body
    return prompt.rstrip().rstrip(".") + ". " + style_text


# ---------------------------------------------------------------------------
# Правила содержания из prompts/rules.yaml: только значения, английские ключи, без PyYAML.
# Строки с ключом подставляются из RulesValues; строки без ключа — фиксированные (safety и общие правила).
# ---------------------------------------------------------------------------

RULES_FILE_NAME = "rules.yaml"
RULES_KEYS = ("max_characters", "animals_count", "max_people_per_image", "small_objects", "speech", "weapons",
              "close_faces", "static_frame", "emotion", "subject_source", "horses_vehicles_animals_max", "children",
              "scene_motion_wording", "object_sets", "allowed_shot_items", "forbid_thick_vector", "sketch_style",
              "dangling_text_check", "fire_hands", "hero_canon")
_RULES_INT_KEYS = ("max_characters", "max_people_per_image", "horses_vehicles_animals_max")
_RULES_BOOL_KEYS = ("animals_count", "static_frame", "forbid_thick_vector", "sketch_style", "dangling_text_check")
_RULES_SWITCH_FIELDS = {"small_objects": "small_objects_allowed", "speech": "speech_allowed",
                        "weapons": "weapons_allowed", "close_faces": "close_faces_allowed",
                        "object_sets": "object_sets_forbidden", "fire_hands": "fire_hands_allowed"}
SCENE_MOTION_VALUES = ("keep", "drop", "allow")
HERO_CANON_VALUES = ("stick", "white_skin")
_NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
                 9: "nine", 10: "ten"}
_EMOTION_SENTENCE = {
    "posture": "Show emotion only through posture.",
    "posture_and_action": "Show emotion only through posture and visible actions.",
    "action": "Show emotion only through visible actions.",
}

# фиксированные строки содержания (ключа в rules.yaml нет)
_SHOW_ONLY_LINE = ("- Show only the people, animals and objects that the segment text names or directly implies. "
                   "Add no extra characters, animals, vehicles or props.\n")
_CHILDREN_LINE = ("- Never show children, babies, boys, girls, teenagers or young people. If the segment mentions "
                  "them, show adults or no people, and keep the meaning through the setting.\n")
_NUDITY_LINE = "- Every person wears named clothing. Never show anyone naked, shirtless or undressed.\n"
# Русский: cartoon_photos (max_characters): Type B носит одежду по имени, Type A (герой-палочка) — только чёрное туловище
_TYPE_AB_CLOTHING_LINE = ("- Every cartoon adult (Type B) wears their named clothing outfit; the stick-body main character "
                          "(Type A) has a plain solid-black stick torso with at most a situational hat, apron or backpack. "
                          "Never show anyone naked, shirtless or undressed.\n")
_SMALL_OBJECTS_LINE = ("- Show only large, clearly visible objects. No small objects and no hand actions with small things "
                       "(needles, thread, abacus, beads, cloth, bundles, cups, dung cakes; no stacking, stitching, tucking "
                       "or threading).\n")
_OBJECT_SET_LINE = ("- Show one object, or two or three objects of one kind. "
                    "Never show stacks, piles, rows or lines of objects.\n")
_SPEECH_FORBIDDEN_START = ("- No speech of any kind: no speaking, shouting, laughing, crying, singing, conversation, dialogue, "
                           "gestures for talking or moving lips. ")
_FIRE_LINE = "- Keep hands and fingers away from fire, flames, candles and lanterns.\n"
_CHAOS_LINE = ("- No battles, charges, gallops in formation, gunfire, explosions, smoke puffs or dust clouds. "
               "Show calm, static or slowly moving scenes.\n")
_WEAPONS_LINE = "- No weapons in the frame: no firearms, sabres, swords, spears or knives.\n"
_ABSENT_LINE = ("- When the text says something is absent (for example no saddle), describe the visible state "
                "instead (for example a bare horse back).\n")
_ETHNICITY_LINE = ("- Derive the place, period and people's appearance from the segment text and its setting. Do not add "
                   "a nationality, ethnicity or skin tone the text does not mention.\n")
_CLOSE_FACES_LINE = ("- Never show close-ups, extreme close-ups or portraits. Show people from a medium or wide "
                     "distance, with faces small in the frame.\n")
# Для профилей с max_characters (cartoon_photos): крупные планы рук, ног, предметов, еды, растений и врезки
# разрешены (как в style.md и prompt_check.py); запрещены только крупные планы и портреты лиц людей.
_CLOSE_FACES_OBJECTS_OK_LINE = ("- Never show close-ups or portraits of human faces. Show people from a medium or wide "
                                "distance, with faces small in the frame; close-ups of hands, feet, objects, food, "
                                "plants and cutaways are allowed.\n")
_MOOD_LINE = ("- Show moods and ideas only through visible physical cues. Never use mood or emotion "
              "words such as thoughtful, pensive, solemn, serene, tense, mysterious, majestic, epic, "
              "cinematic, sad, lonely, or phrases like \"quiet stillness\".\n")
_OUTFIT_LINE = ("- Give each person one consistent outfit; do not mix conflicting garments such as a "
                "suit and an overcoat unless the layering is stated clearly.\n")
_MEDIUM_LINE_VIDEO = ("- Describe only the scene and its motion. Never name a medium, rendering method, film look, "
                      "or camera or lens equipment; camera movement is the only camera wording allowed.\n")
_MEDIUM_LINE_IMAGE = ("- Describe only the scene and its motion. Never name a medium, rendering method, film look, "
                      "or camera or lens equipment; camera or lens equipment is forbidden.\n")
# scene_motion_wording drop: те же слова без «and its motion», остальная строка без изменений
_MEDIUM_LINE_IMAGE_STILL = _MEDIUM_LINE_IMAGE.replace(" and its motion", "", 1)
_PAPER_LINE = ("- No paper, papers, letters, passports, forms or documents of any kind in the frame, including stacks, "
               "sheets and folded paper. Show the place or the activity instead, without readable text.\n")
# Нишы с разрешёнными бумажными типами кадра (rules.yaml allowed_shot_items): если разрешены все семь имён
# набора ниже, запрет на бумагу, письма, документы и листы снимается. Запреты на паспорта, формы, флаги,
# ID-карты, гербы, эмблемы и пергамент остаются. Без полного набора строка _PAPER_LINE не меняется.
_PAPER_ALLOWED_ITEMS = frozenset({"paper", "sheet of paper", "blank sheet", "document", "newspaper", "letter",
                                  "spreadsheet"})
_PAPER_LINE_PAPER_ALLOWED = ("- No passports, forms, flags, ID cards, coats of arms, emblems or parchment of any kind "
                             "in the frame. Paper items such as letters, documents or sheets show only the short text "
                             "from the Text line. Show the place or the activity instead.\n")
_CONTRAST_LINE = ("- When the text contrasts two things (\"not X, but Y\", \"not X, rather Y\"), show only Y, as a visible "
                  "action or scene. Never describe X and never use a negation to refer to it.\n")
_ASPECT_LINE = ("- No aspect ratios, frame sizes, widescreen or framing terms, and no blank sheets, sheets of paper or "
                "sheets of parchment. Describe the visible scene only, without any format or sheet of writing material.\n")
# Нишы с разрешёнными листами (blank sheet и sheet of paper в rules.yaml allowed_shot_items): запрет на эти листы снят,
# запрет на 16:9/widescreen и на пергамент остаётся. Без обоих имён строка _ASPECT_LINE не меняется.
_SHEETS_ALLOWED_ITEMS = frozenset({"blank sheet", "sheet of paper"})
_ASPECT_LINE_SHEETS_ALLOWED = ("- No aspect ratios, frame sizes, widescreen or framing terms, and no sheets of parchment. "
                               "Describe the visible scene only, without any format or parchment.\n")
_ONE_CAMERA_MOVE_LINE = ("- Exactly one camera move. Finish the camera sentence with how the frame looks when "
                         "the move ends (for a static camera: what the frame holds on).\n")
_NO_CAMERA_MOVE_LINE = ("- Never describe camera movement: no pans, zooms, tracks, dolly, tilts, pushes, pulls, "
                        "or any motion of the camera or the frame. Describe the single still frame as a finished state.\n")
_FINAL_CHECK_LINE = ("- Before returning, check each prompt against the self-check checklist at the end of "
                     "the style guide and rewrite any prompt that fails it.")
_SUBJECT_TEXT_ONLY_LINE = ("Objects and on-frame text come from the Text line only; the Sentence, Before and After lines "
                           "are for understanding the meaning.")


# cartoon_photos (batch_passage): правило разнообразия сеттингов внутри батча; заменяет финальную самопроверку
# Фраза «must use different settings» сохранена (её проверяет тест); добавлены визуальный режим и композиция.
_SETTING_VARIETY_LINE = ("- Neighbouring clips in the same batch must use different settings, and must also differ in visual "
                         "mode, shot framing, focal subject and composition: alternate wide scenes, close-ups of hands or "
                         "objects, overhead views, cutaways, balance scales or diagrams, split comparisons and character "
                         "reactions. Never repeat the same visual setup or a centred stickman pose on adjacent segments, "
                         "even with a renamed place.")
# Подсказка батча: соседние сегменты одного предложения показывают разные стороны одной темы
_SAME_SENTENCE_NOTE = ("Several segments of this batch come from the same sentence: give each of them a different visual "
                       "facet of that sentence (for example scale, an interior cutaway, a close-up of hands, a comparison, "
                       "a diagram or a consequence), never one layout with renamed backdrops.")
# фрагмент без визуального контекста: до стольких слов или без конечного знака препинания — нужно целое предложение
_FRAGMENT_NOTE_MAX_WORDS = 5


def rules_error(source: str, text: str) -> GeminiInputError:
    """Ошибка rules.yaml по-русски: название файла и текст про ключ."""
    return GeminiInputError(f"Ошибка входных данных: в {source} {text}")


def _rule_scalar(key: str, value: str, source: str):
    """Значение одного ключа rules.yaml. Неверный вид — ошибка по-русски с именем ключа."""
    if key in _RULES_INT_KEYS:
        try:
            number = int(value)
        except ValueError:
            number = 0
        if number < 1:
            raise rules_error(source, f"ключ {key} должен быть целым числом не меньше 1, получено «{value}».")
        return number
    if key in _RULES_BOOL_KEYS:
        if value not in ("true", "false"):
            raise rules_error(source, f"ключ {key} должен быть true или false, получено «{value}».")
        return value == "true"
    if key == "allowed_shot_items":
        # разрешённые типы кадра через запятую; неизвестное имя — ошибка с перечнем допустимых
        names = [x.strip() for x in value.split(",") if x.strip()]
        try:
            return validate_allowed_shot_items(names)
        except ValueError as exc:
            raise rules_error(source, f"ключ allowed_shot_items: {exc}.") from exc
    if key == "object_sets":
        # обратная полярность: forbidden включает проверку наборов предметов (поле object_sets_forbidden)
        if value not in ("allowed", "forbidden"):
            raise rules_error(source, f"ключ object_sets должен быть allowed или forbidden, получено «{value}».")
        return value == "forbidden"
    if key in _RULES_SWITCH_FIELDS:
        if value not in ("allowed", "forbidden"):
            raise rules_error(source, f"ключ {key} должен быть allowed или forbidden, получено «{value}».")
        return value == "allowed"
    if key == "children":
        if value != "forbidden":
            raise rules_error(source, "ключ children фиксирован и не настраивается: допустимо только forbidden.")
        return None
    if key == "scene_motion_wording":
        if value not in SCENE_MOTION_VALUES:
            raise rules_error(source, f"ключ scene_motion_wording должен быть keep, drop или allow; получено «{value}».")
        return value
    if key == "hero_canon":
        if value not in HERO_CANON_VALUES:
            raise rules_error(source, f"ключ hero_canon должен быть stick или white_skin; получено «{value}».")
        return value
    choices = EMOTION_VALUES if key == "emotion" else SUBJECT_SOURCE_VALUES
    if value not in choices:
        raise rules_error(source, f"ключ {key} должен быть одним из: {', '.join(choices)}; получено «{value}».")
    return value


def parse_rules_text(text: str, source: str) -> RulesValues:
    """Разбор prompts/rules.yaml: только строки вида key: value (как в profile.yaml, без вложенности)."""
    fields = {}
    seen = set()
    for number, raw in enumerate(text.splitlines(), 1):
        body = raw.split("#", 1)[0].rstrip()
        if not body.strip():
            continue
        if body[0] in " \t":
            raise rules_error(source, f"строка {number}: вложенные значения не поддерживаются, нужен вид key: value.")
        key, sep, value = body.partition(":")
        if not sep:
            raise rules_error(source, f"строка {number}: нужен вид key: value.")
        key = key.strip()
        value = value.strip().strip("\"'")
        if key not in RULES_KEYS:
            raise rules_error(source, f"неизвестный ключ «{key}». Допустимые ключи: {', '.join(RULES_KEYS)}.")
        if key in seen:
            raise rules_error(source, f"ключ «{key}» повторяется.")
        seen.add(key)
        parsed = _rule_scalar(key, value, source)
        if parsed is None:
            continue
        fields[_RULES_SWITCH_FIELDS.get(key, key)] = parsed
    return RulesValues(**fields)


def load_rules(path) -> RulesValues:
    """Читает prompts/rules.yaml папки ниши или модели. Файла нет — значения по умолчанию (прежнее поведение)."""
    rules_file = Path(path)
    if not rules_file.is_file():
        return RulesValues()
    return parse_rules_text(rules_file.read_text(encoding="utf-8"), str(rules_file))


def _count_word(n: int) -> str:
    return _NUMBER_WORDS.get(n, str(n))


def _people_line(media: str, max_characters: Optional[int], rules: RulesValues) -> str:
    if max_characters is None:
        limit = (rules.max_people_per_image if rules.max_people_per_image is not None
                 else PEOPLE_LIMIT.get(media, PEOPLE_LIMIT["video"]))
        phrase = "one person" if limit == 1 else f"at most {_count_word(limit)} people"
        return (f"- Show {phrase}, each named once and described distinctly (age, clothing colour, hair). "
                "Never show a crowd, a group, a row, a line or several people.\n")
    scope = "people and animals together" if rules.animals_count else "people only"
    return ("- Show at most " + str(max_characters) + " characters in total, " + scope + ", "
            "the main hero included. Describe every character other than the main hero fully. "
            "Never show a crowd, a group, a row, a line or several people.\n")


def _horses_line(limit: int) -> str:
    phrase = "one or two" if limit == 2 else _count_word(limit)
    return f"- Show at most {phrase} horses, vehicles or animals, each described distinctly. No herds or rows.\n"


def _speech_line(rules: RulesValues) -> str:
    emotion = _EMOTION_SENTENCE[rules.emotion]
    if rules.speech_allowed:
        return f"- {emotion}\n"
    return _SPEECH_FORBIDDEN_START + emotion + "\n"


def _content_rules(media: str, max_characters: Optional[int] = None, rules: Optional[RulesValues] = None) -> str:
    """Правила содержания кадра: строки из rules.yaml и фиксированные строки.
    Те же значения читает prompt_check.py: нарушение уходит на повтор, а не в GPU."""
    rv = rules or RulesValues()
    text = (
        _SHOW_ONLY_LINE
        + _people_line(media, max_characters, rv)
        + _CHILDREN_LINE
        + (_NUDITY_LINE if max_characters is None or rv.hero_canon == "white_skin" else _TYPE_AB_CLOTHING_LINE)
        + _horses_line(rv.horses_vehicles_animals_max)
        + ("" if rv.small_objects_allowed else _SMALL_OBJECTS_LINE)
        + (_OBJECT_SET_LINE if rv.object_sets_forbidden else "")
        + _speech_line(rv)
        + ("" if rv.fire_hands_allowed else _FIRE_LINE)
        + _CHAOS_LINE
        + ("" if rv.weapons_allowed else _WEAPONS_LINE)
        + _ABSENT_LINE
        + _ETHNICITY_LINE
    )
    if media == "image" and not rv.close_faces_allowed:
        # Профили с max_characters разрешают крупные планы предметов; прочие — прежняя строка без изменений.
        text += _CLOSE_FACES_LINE if max_characters is None else _CLOSE_FACES_OBJECTS_OK_LINE
    return text


_BATCH_TEXT_FRAMING = (
    "Over 90 percent of frames are completely text-free pure visual illustrations. Decide each segment independently "
    "and do not copy a text pattern from earlier items in the batch. Strictly forbid all floating or overlaid text "
    "carriers: never place label cards, title plaques, accent plaques, framed plaques, header bands, pointer-arrow "
    "labels, number cards or standalone text slides in any frame. Only rare physical diegetic in-world signs "
    "(such as a storefront shop sign, wooden harbor sign or street plaque mounted on a building or post) are allowed "
    "when the physical setting genuinely calls for it. Never split an incomplete modifier across segments: a lone "
    "adjective without its noun is forbidden. ")


def _output_language_sentence(cfg: PromptConfig) -> str:
    """Предложение о языке вывода для Task-блока. Без relaxed_rules и text_language — прежняя фраза.

    frame_text: текст в кадре пишется на языке из следующего правила; text_language: язык текста в кадре.
    Нет языка при заданном text_language — ошибка, а не тихое «English» (см. profile.yaml, text_language).
    Русский: русский пример (ЗЕМЛЯНАЯ ГРУША) выводится только при frame_language == Russian.
    """
    text = ""
    if "frame_text" in cfg.relaxed_rules:
        text += "Text that appears inside the frame is written in the on-frame language named in the next rule. "
    # незаконченный текст в кадре: одна фраза-инструкция модели только при rules dangling_text_check: true; иначе текст прежний
    # cartoon_photos (batch_passage): текст в кадре только из строки Text; у прочих профилей фраза прежняя
    frame_source = "Text line" if cfg.batch_passage else "subtitle line"
    if cfg.rules.dangling_text_check:
        if cfg.batch_passage:
            # Русский: рамка против потока табличек стоит до правил оформления
            text += _BATCH_TEXT_FRAMING
        russian = cfg.frame_language == "Russian"
        example = (" (for example, write ЗЕМЛЯНАЯ ГРУША for the segment words земляной грушей)" if russian else "")
        lead = "For inflected on-frame languages (such as Russian), " if russian else "For inflected on-frame languages, "
        text += ("On-frame text must be a complete phrase of 1 to 4 words copied exactly from the " + frame_source
                 + " of the current segment only, except for the nominative rule below. The Before and After context is "
                 "for understanding the meaning only; never copy words from it into on-frame text. Never end the text on a "
                 "preposition, article, conjunction, auxiliary verb or the middle of a sentence. If the current segment "
                 "has no complete phrase to copy, write no on-frame text for that frame. "
                 + lead + "write each on-frame phrase in its clean nominative singular or dictionary form, built only "
                 "from words that appear in the " + frame_source + " of the current segment" + example + ". Change only "
                 "the grammatical case or number; never invent, translate or add words, and never take words from the "
                 "Before or After lines. ")
    if cfg.source_photo_prompts is not None:
        if "frame_text" in cfg.relaxed_rules:
            return ("Keep any existing on-frame text from the Source photo stationary and sharp; "
                    "always write the animation prompt in English.")
        return "Always write the animation prompt in English."
    if cfg.text_language is None:
        return text + "Always write the output in English."
    if not cfg.frame_language:
        raise GeminiInputError(
            "Ошибка входных данных: text_language задан, но язык текста в кадре не определён (нет разобранного SRT).")
    return text + (f"Write all prompt text in English, except text that appears inside the frame, "
                   f"which must be written in {cfg.frame_language}.")


def _allowed_combo_lines(allowed) -> str:
    """Строки разрешённых сочетаний для системной инструкции: по одному на строку, номера через «, ».
    Берутся из тех же кортежей, что проверяет _combo_bad (cfg.allowed_refs); порядок — по возрастанию кортежей."""
    return "\n".join(", ".join(str(n) for n in combo) for combo in sorted(allowed))


def _contract_object(cfg: PromptConfig) -> str:
    """Описание одного объекта ответа в системной инструкции. У batch_passage есть поле setting (перед prompt)."""
    if cfg.batch_passage:
        return ("{\"segment_index\": <the integer given for that segment>, \"setting\": <a short English "
                "phrase in the form <visual mode>: <place or subject>, for example macro: hands peeling tuber, "
                "cutaway: soil roots, scale: mass vs calories or wide: potato rows>, \"prompt\": <string>}. ")
    return "{\"segment_index\": <the integer given for that segment>, \"prompt\": <string>}. "


def build_system_instruction(cfg: PromptConfig) -> str:
    style = strip_user_only(Path(cfg.style_file).read_text(encoding="utf-8"))
    rules = cfg.rules
    # строки art_medium и frame_text: при отключении правила строки нет; без отключения текст тот же, что раньше
    if cfg.media == "video":
        kind = "image-to-video animation prompt" if cfg.source_photo_prompts is not None else "text-to-video prompt"
        camera_end = _ONE_CAMERA_MOVE_LINE
        medium = "" if "art_medium" in cfg.relaxed_rules else _MEDIUM_LINE_VIDEO
    elif cfg.media == "image":
        # static_frame true: один неподвижный кадр и запрет движения камеры; false — без них (rules.yaml)
        kind = "text-to-image prompt, one still frame" if rules.static_frame else "text-to-image prompt"
        camera_end = _NO_CAMERA_MOVE_LINE if rules.static_frame else ""
        image_line = _MEDIUM_LINE_IMAGE if rules.scene_motion_wording in ("keep", "allow") else _MEDIUM_LINE_IMAGE_STILL
        medium = "" if "art_medium" in cfg.relaxed_rules else image_line
    else:
        raise GeminiInputError(f"media должен быть «video» или «image», получено: {cfg.media!r}.")
    # бумажные типы кадра: строка без запретов на бумагу только если разрешены все имена _PAPER_ALLOWED_ITEMS
    paper_line = _PAPER_LINE_PAPER_ALLOWED if _PAPER_ALLOWED_ITEMS <= rules.allowed_shot_items else _PAPER_LINE
    paper = "" if "frame_text" in cfg.relaxed_rules else paper_line
    aspect = _ASPECT_LINE_SHEETS_ALLOWED if _SHEETS_ALLOWED_ITEMS <= rules.allowed_shot_items else _ASPECT_LINE
    camera_rules = medium + _CONTRAST_LINE + paper + aspect + camera_end
    # subject_source text_only: объекты и текст в кадре только из строки Text; у text_and_context строки нет
    subject_line = ("\n" + _SUBJECT_TEXT_ONLY_LINE) if rules.subject_source == "text_only" else ""
    parts = [
        "# Task\n"
        "You receive subtitle segments of a narrated video. For every segment write ONE "
        + kind + ", in English, that visually illustrates what the segment says, "
        "following the style guide below. Use the Sentence, Before and After lines only to "
        "understand the meaning; the >>marked<< part is the passage to illustrate. The source subtitle text may be in any language. "
        + _output_language_sentence(cfg) + subject_line + "\n\n"
        "# Output contract\n"
        "Return a JSON array with exactly one object per requested segment: "
        + _contract_object(cfg)
        + "No other segments, no duplicates, no markdown, no code fences. "
        "Never write the segment number, the word \"segment\" or any numbering into the prompt text. "
        f"Each prompt must be at most {cfg.max_prompt_chars} characters.\n\n"
        "# Hard rules for every prompt\n"
        + _MOOD_LINE
        + "- No negations (no, not, without, never, nothing), no quotation marks, "
        "no keyword lists (4k, masterpiece, trending).\n"
        + camera_rules
        + _OUTFIT_LINE
        + _content_rules(cfg.media, cfg.max_characters, rules)
        # cartoon_photos (batch_passage): строка разнообразия сеттингов вместо финальной самопроверки
        + (_SETTING_VARIETY_LINE if cfg.batch_passage else _FINAL_CHECK_LINE),
        "# Style guide\n" + style,
    ]
    if cfg.refs_enabled:
        # контракт с референсами (только профили с refs_enabled): номера и метки должны совпадать
        if cfg.allowed_refs is None:
            # профили без allowed_refs: текст прежний, байт в байт
            refs_rule = "naming the reference images used for that segment (an empty list if none). "
            no_refs_rule = "A segment with no refs has no <imageN> tag."
            # текст метки без allowed_refs прежний, байт в байт
            tag_rule = ("In the prompt, label the reference images with the tags <image1>, <image2> … <imageN>, "
                        "where N is the number of entries in refs; the tag <imageK> is the K-th entry of the sorted refs list. ")
        else:
            # профили с allowed_refs: сочетания берутся из тех же кортежей, что проверяет _combo_bad
            refs_rule = ("naming the reference images used for that segment. "
                         "refs must be exactly one of the allowed combinations listed below, and never an empty list. "
                         "Allowed combinations, one per line:\n"
                         + _allowed_combo_lines(cfg.allowed_refs) + "\n")
            no_refs_rule = "Every segment has at least one reference, so every segment has at least one <imageN> tag."
            # Русский: метки с allowed_refs — по номеру референса (как в style.md), а не по позиции в refs;
            # нормализатор переводит номера в позиции до проверок. Только профили с allowed_refs (cartoon_photos).
            tag_rule = ("In the prompt, label each reference image with one tag for each entry in refs, "
                        "written with the position of that image in the sorted refs list: <image1> for the first entry, <image2> for the second. Tags name positions, never reference numbers. "
                        "List the tags from the lowest reference number to the highest. ")
        parts[0] += (
            "\n\n# Reference images\n"
            f"Each object also has \"refs\": a JSON list of distinct integers from 1 to {cfg.ref_max}, sorted ascending, "
            + refs_rule
            + tag_rule
            + "Use each tag at least once and no other tags. " + no_refs_rule)
    # пресет в системную инструкцию не входит: здесь только проверка имени и файла, текст дописывает generate_prompts
    if cfg.preset != PRESET_NONE:
        read_preset(cfg.preset)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Построение запросов
# ---------------------------------------------------------------------------

