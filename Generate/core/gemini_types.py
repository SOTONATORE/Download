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


log = logging.getLogger("Generate.gemini_prompts")

API_KEY_HEADER = "x-goog-api-key"
API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

# Размеры окон контекста (слова), как в первой части.
CONTEXT_BEFORE_WORDS = 40
CONTEXT_AFTER_WORDS = 25
SHORT_SEGMENT_MAX_WORDS = 3
# cartoon_photos (batch_passage): сколько целых предложений контекста даётся до и после батча (только смысл)
PASSAGE_CONTEXT_SENTENCES = 2

# ---------------------------------------------------------------------------
# Исключения
# ---------------------------------------------------------------------------

class GeminiError(Exception):
    exit_code = 1


class GeminiInputError(GeminiError):
    """Неверный вход (номер вне SRT, пустой список, плохая настройка, нет ключа). Код выхода 2."""
    exit_code = 2


class GeminiRuntimeError(GeminiError):
    """Сбой при обращении к Gemini (сеть, HTTP-статус, неразборчивый ответ). Код выхода 3.

    Поля безопасные: только числа/короткие коды, без заголовков, тела и запроса.
      status       HTTP-статус или None (сетевой сбой);
      code         код ошибки Google (например RESOURCE_EXHAUSTED) или "";
      daily_quota  True, если в ответе признак суточной квоты (для 4б: смена модели);
      retry_after  рекомендованная пауза в секундах или None.
    """
    exit_code = 3

    def __init__(self, message: str, *, status: Optional[int] = None, code: str = "",
                 daily_quota: bool = False, retry_after: Optional[float] = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.daily_quota = daily_quota
        self.retry_after = retry_after


# ---------------------------------------------------------------------------
# Конфиг и результаты
# ---------------------------------------------------------------------------

# Лимит референсов (слоты графа ComfyUI). Выше PromptConfig: поле ref_max берёт значение отсюда.
REF_MAX = 10


@dataclass
class PromptConfig:
    style_file: str                  # путь к файлу стиля models/<профиль>/prompts/style.md (из профиля)
    media: str                       # тип промпта: "video" или "image"; без значения по умолчанию
    max_prompt_chars: int = 1500
    # max_characters: число персонажей в кадре (герой и остальные: люди и животные) из profile.yaml; None — PEOPLE_LIMIT
    max_characters: Optional[int] = None
    batch_size: int = 20
    response_format: Any = field(default_factory=lambda: [{"segment_index": int, "prompt": str}])
    # пресет профиля: Generate/model_profiles/presets/prompts/<preset>.md; «none» = без пресета
    preset: str = PRESET_NONE
    # refs_enabled: ответ с полем refs (номера референсов), метки <imageN> проверяются; по умолчанию выключено
    refs_enabled: bool = False
    # rework_style_flag_without_refs: клип с любым флагом разбора (стиль, длина, мусор, этнос, метки) идёт в очередь
    # исправлений и без refs; по умолчанию выключено (значение задаёт профиль через вызывающую сторону)
    rework_style_flag_without_refs: bool = False
    # on_unfixed: «keep» — клип с нарушением остаётся на проверке (прежнее поведение); «fail» — прогон останавливается
    on_unfixed: str = "keep"
    # fail_fast: первая проблема батча останавливает прогон сразу: без повтора и без исправлений; по умолчанию выключено
    fail_fast: bool = False
    # raw_dir: каталог для сырого ответа батча с проблемой (только при fail_fast); None = файлы не пишутся
    raw_dir: Optional[str] = None
    # relaxed_rules: отключённые профилем правила из RELAXABLE_RULES; по умолчанию ничего не отключено
    relaxed_rules: frozenset = frozenset()
    # text_language: None — как раньше; «srt» — язык текста в кадре из SRT; иначе название языка из профиля
    text_language: Optional[str] = None
    # frame_language: английское название языка текста в кадре; None, пока SRT не разобран
    frame_language: Optional[str] = None
    # ref_max: число допустимых референсов профиля (число ref_N.png, не больше REF_MAX); по умолчанию REF_MAX
    ref_max: int = REF_MAX
    # allowed_refs: разрешённые сочетания номеров refs (отсортированные кортежи) из profile.yaml; None — без проверки
    allowed_refs: Optional[frozenset] = None
    # niche_preset_file: prompts/preset.md папки ниши, если пресет «none»; None — файла нет
    niche_preset_file: Optional[str] = None
    # rules: значения prompts/rules.yaml папки ниши или модели; по умолчанию — значения прежнего поведения
    rules: RulesValues = field(default_factory=RulesValues)
    # niche: имя ниши (папка профиля) для имён файлов сырых ответов; задаёт профиль; пусто — файлы не пишутся
    niche: str = ""
    # dump_raw_responses: диагностика — сырой ответ каждого запроса (батч, повтор формата, исправление) в raw_dir;
    # по умолчанию выключено; разбор и тексты запросов от флага не зависят
    dump_raw_responses: bool = False
    # batch_passage: батч одним текстом (целые предложения контекста, строка на сегмент) и поле setting;
    # только cartoon_photos (profile.yaml prompt_batch_form: passage); по умолчанию выключено
    batch_passage: bool = False
    # fix_batch_size: размер пакета исправлений профиля (batch_size профиля задаёт и обычные батчи); None — FIX_BATCH_SIZE
    fix_batch_size: Optional[int] = None
    # I2V-режим: словарь {номер_сегмента: фото-промпт без хвоста preset.md} и {номер_сегмента: длительность_сек}
    source_photo_prompts: Optional[dict] = None
    segment_durations: Optional[dict] = None
    # Опциональные монтажные подсказки (montage_cues.json): словарь {номер_сегмента: SegmentCue}
    segment_cues: Optional[dict] = None

    def __post_init__(self) -> None:
        # Русский: fix_batch_size, если задан, — целое не меньше 1 (bool не принимается)
        if self.fix_batch_size is not None and (
                isinstance(self.fix_batch_size, bool) or not isinstance(self.fix_batch_size, int)
                or self.fix_batch_size < 1):
            raise GeminiInputError(
                f"Ошибка входных данных: fix_batch_size должен быть целым числом не меньше 1, а не {self.fix_batch_size!r}.")
        # max_characters задаётся в rules.yaml; поле cfg.max_characters — то же значение (сверяется)
        if self.max_characters is None:
            self.max_characters = self.rules.max_characters
        elif self.rules.max_characters is None:
            self.rules.max_characters = self.max_characters
        elif self.max_characters != self.rules.max_characters:
            raise GeminiInputError(
                f"Ошибка входных данных: max_characters в конфиге ({self.max_characters}) "
                f"не совпадает с rules.yaml ({self.rules.max_characters}).")


@dataclass(frozen=True)
class BatchRequest:
    nums: tuple          # номера сегментов батча (по возрастанию)
    system: str
    user: str
    schema: dict


@dataclass
class PromptResult:
    num: int
    prompt: str
    needs_review: bool = False
    review_reason: str = ""
    extra: dict = field(default_factory=dict)   # дополнительные поля из response_format профиля
    # очередь исправлений (шаг 6): нарушения, которые ещё не исправлены (строки, как у find_problems)
    rework_pending: list = field(default_factory=list)
    # число кругов исправления; None: клип очередь не проходил (в prompts.json поля не пишутся)
    rework_round: Optional[int] = None
    # сырой текст клипа в очереди исправлений (без стиля): по нему проверка и исправление; пусто вне очереди
    prompt_raw: str = ""


# Очередь исправлений: кругов на клип и размер пакета исправления (одна волна, один запрос)
REPAIR_ROUNDS = 5
FIX_BATCH_SIZE = 25


@dataclass(frozen=True)
class Problem:
    num: Optional[int]       # None: проблема всего ответа
    reason: str


class GeminiTransport(Protocol):
    def generate_json(self, model: str, system: str, user: str, schema: dict) -> str:
        """Один запрос. Возвращает сырой JSON-текст ответа модели. Ошибки: GeminiRuntimeError."""
        ...


# ---------------------------------------------------------------------------
# Склейка сегментов в предложения (порт идей из первой части)
# ---------------------------------------------------------------------------

# Русский: полноширинные завершители CJK («。！？») — разбиение японских и китайских SRT на предложения
