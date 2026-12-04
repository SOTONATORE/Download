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
    from .gemini_types import (BatchRequest,GeminiInputError,PASSAGE_CONTEXT_SENTENCES,PromptConfig,REF_MAX,log)
    from .gemini_style_check import (LINGUA_MIN_GAP,SRT_MIN_LETTERS,_LINGUA_DETECTOR,_SRT_INDEX_RX,_SRT_TAG_RX,_SRT_TIMING_RX)
    from .gemini_sentences import (SENTENCE_END_CHARS,_format_segment_block,_strip_closers,merge_segments_into_sentences,response_schema)
    from .gemini_rules import (_FRAGMENT_NOTE_MAX_WORDS,_SAME_SENTENCE_NOTE,build_system_instruction)
except ImportError:  # pragma: no cover
    from gemini_types import (BatchRequest,GeminiInputError,PASSAGE_CONTEXT_SENTENCES,PromptConfig,REF_MAX,log)  # type: ignore
    from gemini_style_check import (LINGUA_MIN_GAP,SRT_MIN_LETTERS,_LINGUA_DETECTOR,_SRT_INDEX_RX,_SRT_TAG_RX,_SRT_TIMING_RX)  # type: ignore
    from gemini_sentences import (SENTENCE_END_CHARS,_format_segment_block,_strip_closers,merge_segments_into_sentences,response_schema)  # type: ignore
    from gemini_rules import (_FRAGMENT_NOTE_MAX_WORDS,_SAME_SENTENCE_NOTE,build_system_instruction)  # type: ignore

def _passage_context(sentences: list, first: int, last: int) -> tuple:
    """Два целых предложения до батча и два после. first и last — номера предложений первого и последнего
    сегмента батча; сами предложения батча сюда не попадают (их номера лежат внутри [first, last]).
    Пустые предложения пропускаются."""
    before: list = []
    i = first - 2                      # индекс предложения с номером first-1
    while i >= 0 and len(before) < PASSAGE_CONTEXT_SENTENCES:
        if sentences[i].text:
            before.append(sentences[i])
        i -= 1
    before.reverse()
    after: list = []
    i = last                           # индекс предложения с номером last+1
    while i < len(sentences) and len(after) < PASSAGE_CONTEXT_SENTENCES:
        if sentences[i].text:
            after.append(sentences[i])
        i += 1
    return before, after


def _needs_full_sentence(text: str) -> bool:
    """Фрагмент без визуального контекста: короткий (до _FRAGMENT_NOTE_MAX_WORDS слов) или без конечного знака."""
    core = _strip_closers(text)
    return len(text.split()) <= _FRAGMENT_NOTE_MAX_WORDS or not core or core[-1] not in SENTENCE_END_CHARS


def _shares_sentence(chunk: list, by_segment: dict) -> bool:
    """Есть ли два соседних по номеру сегмента батча из одного предложения."""
    nums = sorted(chunk)
    return any(by_segment[a].number == by_segment[b].number for a, b in zip(nums, nums[1:]))


def _format_passage(chunk: list, by_num: dict, sentences: list, by_segment: dict,
                    allowed_items=frozenset(), segment_cues: Optional[dict] = None) -> str:
    """Батч одним текстом для cartoon_photos: контекст до и после (только смысл, целые предложения),
    затем по одной строке на сегмент: segment_index, Text и Sentence с маркером >>...<<.
    Контекст не повторяется внутри батча. Правило перефразирования добавляется один раз, если нужно."""
    first = min(by_segment[n].number for n in chunk)
    last = max(by_segment[n].number for n in chunk)
    before, after = _passage_context(sentences, first, last)
    lines: list = []
    if before:
        lines.append("Before (context only): " + " ".join(x.text for x in before))
    notes: list = []
    for n in chunk:
        seg = by_num[n]
        sen = by_segment[n]
        text = " ".join((seg.text or "").split())
        if text:
            a, b = sen.spans[n]
            marked = f"{sen.text[:a]}>>{sen.text[a:b]}<<{sen.text[b:]}"
            line = f"segment_index: {n} | Text (what this segment says): {text} | Sentence: {marked}"
            if _needs_full_sentence(text):
                line += (" | Note: this is an incomplete fragment; base the visual on the whole Sentence, "
                         "not on these words alone.")
        else:
            line = f"segment_index: {n} | Text (what this segment says): (silence / no text)"
            if sen.text:
                line += f" | Sentence: {sen.text}"
        if segment_cues:
            cue_str = format_segment_cue(segment_cues.get(n))
            if cue_str:
                line += f" | Cue: {cue_str}"
        lines.append(line)
        note = rephrase_note(text, allowed_items)
        if note and note not in notes:
            notes.append(note)
    if after:
        lines.append("After (context only): " + " ".join(x.text for x in after))
    if _shares_sentence(chunk, by_segment):
        notes.append(_SAME_SENTENCE_NOTE)   # Русский: одна подсказка на батч, после строк сегментов
    lines.extend(notes)
    return "\n".join(lines)


def _check_config(cfg: PromptConfig) -> None:
    if cfg.media not in ("video", "image"):
        raise GeminiInputError(f"media должен быть «video» или «image», получено: {cfg.media!r}.")
    if cfg.batch_size < 1:
        raise GeminiInputError("batch_size должен быть не меньше 1.")
    if cfg.max_prompt_chars < 1:
        raise GeminiInputError("max_prompt_chars должен быть не меньше 1.")


class _Builder:
    """Контекст считается один раз по ПОЛНОМУ списку сегментов; затем выбираются нужные номера."""

    def __init__(self, segments: list, wanted_nums: list, cfg: PromptConfig):
        _check_config(cfg)
        if not segments:
            raise GeminiInputError("Список сегментов SRT пуст.")
        wanted = sorted(set(wanted_nums))
        if not wanted:
            raise GeminiInputError("Список нужных номеров пуст: нечего генерировать.")
        self.by_num = {s.num: s for s in segments}
        self.texts = {s.num: s.text for s in segments}  # для проверки внешности по тексту сегмента
        absent = [n for n in wanted if n not in self.by_num]
        if absent:
            shown = ", ".join(str(n) for n in absent)  # полный список номеров, без обрезки
            raise GeminiInputError(f"Номера отсутствуют в SRT: {shown}.")
        self.wanted = wanted
        self.cfg = cfg
        self.sentences, self.by_segment = merge_segments_into_sentences(list(segments))
        self.system = build_system_instruction(cfg)
        self.schema = response_schema(cfg.response_format)

    def batches(self, nums: list) -> list:
        nums = sorted(set(nums))
        size = self.cfg.batch_size
        cues_map = self.cfg.segment_cues or None
        out = []
        for i in range(0, len(nums), size):
            chunk = nums[i:i + size]
            if self.cfg.batch_passage:
                # cartoon_photos: батч одним текстом, строка на сегмент (см. _format_passage)
                body = _format_passage(chunk, self.by_num, self.sentences, self.by_segment,
                                       self.cfg.rules.allowed_shot_items, segment_cues=cues_map)
            else:
                src_photos = self.cfg.source_photo_prompts or {}
                durs = self.cfg.segment_durations or {}
                blocks = [_format_segment_block(self.by_num[n], self.sentences, self.by_segment,
                                                self.cfg.rules.allowed_shot_items,
                                                source_photo=src_photos.get(n),
                                                duration_sec=durs.get(n),
                                                segment_cues=cues_map)
                          for n in chunk]
                body = "\n\n".join(blocks)
            user = ("Write prompts for the following segments. Return only the JSON array.\n\n" + body)
            if cues_map:
                cue_guide = build_batch_cue_guide(cues_map.get(n) for n in chunk)
                if cue_guide:
                    user += "\n\n" + cue_guide
            out.append(BatchRequest(tuple(chunk), self.system, user, self.schema))
        return out


def build_requests(segments: list, wanted_nums: list, cfg: PromptConfig) -> list:
    """Список батчей (BatchRequest) для нужных номеров. Все проверки входа здесь, до транспорта."""
    b = _Builder(segments, wanted_nums, cfg)
    return b.batches(b.wanted)
# ---------------------------------------------------------------------------
# Разбор и проверка ответа
# ---------------------------------------------------------------------------

def _lingua_detector():
    """Детектор lingua по всем языкам. Импорт здесь, а не на уровне модуля: без библиотеки модуль грузится."""
    global _LINGUA_DETECTOR
    if _LINGUA_DETECTOR is None:
        try:
            from lingua import LanguageDetectorBuilder
        except ImportError:
            raise GeminiInputError(
                "Ошибка входных данных: для языка текста по SRT нужна библиотека lingua-language-detector "
                "(Generate/requirements-lang.txt), она не установлена.") from None
        # минимальный относительный отрыв: lingua сама возвращает None, если отрыв меньше LINGUA_MIN_GAP
        _LINGUA_DETECTOR = (LanguageDetectorBuilder.from_all_languages()
                            .with_minimum_relative_distance(LINGUA_MIN_GAP)
                            .build())
    return _LINGUA_DETECTOR


def detect_srt_language(path) -> str:
    """Название языка текста в SRT по-английски («Russian»). Неясно — GeminiInputError по-русски.

    Строки-индексы, тайминги и теги отбрасываются. Букв меньше SRT_MIN_LETTERS — ошибка. Иначе решение о языке
    принимает lingua (detect_language_of): None — ошибка, язык не определён. Уверенность пишется только в лог.
    Текст SRT в лог не пишется.
    """
    try:
        raw = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        raise GeminiInputError(f"Ошибка входных данных: SRT для языка текста в кадре не прочитан: {path}") from None
    kept = []
    for line in raw.splitlines():
        if not line.strip() or _SRT_INDEX_RX.match(line) or _SRT_TIMING_RX.match(line):
            continue
        kept.append(_SRT_TAG_RX.sub("", line))
    text = "\n".join(kept)
    letters = sum(1 for ch in text if ch.isalpha())
    hint = "Задайте text_language в профиле явно (название языка латиницей, например Russian)."
    if letters < SRT_MIN_LETTERS:
        raise GeminiInputError(
            f"Ошибка входных данных: язык текста в SRT не определён, мало букв ({letters}). {hint}")
    detector = _lingua_detector()
    # решение lingua: None — смешанный текст или отрыв меньше LINGUA_MIN_GAP; порог уверенности здесь не проверяется
    language = detector.detect_language_of(text)
    if language is None:
        raise GeminiInputError(
            f"Ошибка входных данных: язык текста в SRT не определён: текст смешанный или язык неясен. {hint}")
    name = language.name.title()
    # уверенность нужна только для строки в лог; на решение не влияет
    values = detector.compute_language_confidence_values(text)
    confidence = next((cv.value for cv in values if cv.language == language), 0.0)
    log.info("Язык текста в кадре определён по SRT: %s, уверенность %.2f.", name, confidence)
    return name


_REF_FILE_RX = re.compile(r"ref_(\d+)\.png")


def count_ref_files(refs_dir, profile: str) -> int:
    """Число допустимых референсов: ref_1.png…ref_N.png в папке refs профиля, не больше REF_MAX.

    Нет папки, нет файлов или номера не идут подряд с 1 — ошибка при загрузке профиля.
    """
    folder = Path(refs_dir)
    if not folder.is_dir():
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile} refs_enabled: true, но папки refs нет: {folder}")
    nums = set()
    for p in folder.iterdir():
        m = _REF_FILE_RX.fullmatch(p.name)
        if m:
            nums.add(int(m.group(1)))
    nums = sorted(nums)
    if not nums:
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile} в папке refs нет файлов ref_N.png: {folder}")
    if nums != list(range(1, len(nums) + 1)):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile} номера референсов должны идти подряд с 1 "
            f"(ref_1.png … ref_{len(nums)}.png), найдено: {nums}")
    return min(len(nums), REF_MAX)


