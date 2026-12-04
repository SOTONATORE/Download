"""Configuration, profile, SRT, preview, and I2V validation helpers for Generate.cli."""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import os
import re
import signal
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from Generate.core.srt_parser import SrtError, parse_srt, srt_hash

try:  # пакетный и «плоский» импорт
    from Generate.core.bad_hosts import BadHostsError, load_bad_hosts
    from Generate.core.config_loader import (
        DEFAULT_CONFIG_PATH, DEFAULT_MODEL_PROFILE, Config, load_config, load_profile_frame_rule,
        load_profile_number, load_profile_text_model, load_profile_type, profile_dir, profile_exists,
        profile_refs_enabled, load_profile_rework_style_flag_without_refs, load_profile_batch_size)
    from Generate.core.gemini_prompts import (
        GeminiInputError, GeminiRuntimeError, REF_MAX, count_ref_files, detect_srt_language, parse_allowed_refs, profile_relaxation, load_rules,
        read_preset)
    from Generate.core.model_constants import PRESET_NONE
    from Generate.core import previews
    from Generate.core.log_setup import mask_text, setup_logging, teardown_logging
    from Generate.core.orchestrator import (
        OPTIMIZED_SRT_FILENAME, ReleaseStartError, RunPublisher, run_generation)
    from Generate.core.release_adapter import (
        LINKS_FILENAME, PROMPTS_FILENAME, GhCommandRunner, ReleaseUploader)
    from Generate.core.release_names import final_tag
    from Generate.core.srt_parser import srt_hash
    from Generate.core.vast_client import (
        OfferFilter, VastClient, VastError, VastInstanceNotFound, VastRuntimeError)
except ImportError:  # pragma: no cover
    from bad_hosts import BadHostsError, load_bad_hosts  # type: ignore
    from config_loader import (  # type: ignore
        DEFAULT_CONFIG_PATH, DEFAULT_MODEL_PROFILE, Config, load_config, load_profile_frame_rule,
        load_profile_number, load_profile_text_model, load_profile_type, profile_dir, profile_exists,
        profile_refs_enabled, load_profile_rework_style_flag_without_refs, load_profile_batch_size)
    from gemini_prompts import (  # type: ignore
        GeminiInputError, GeminiRuntimeError, REF_MAX, count_ref_files, detect_srt_language, parse_allowed_refs, profile_relaxation, load_rules,
        read_preset)
    from model_constants import PRESET_NONE  # type: ignore
    import previews  # type: ignore
    from log_setup import mask_text, setup_logging, teardown_logging  # type: ignore
    from orchestrator import (  # type: ignore
        OPTIMIZED_SRT_FILENAME, ReleaseStartError, RunPublisher, run_generation)
    from release_adapter import (  # type: ignore
        LINKS_FILENAME, PROMPTS_FILENAME, GhCommandRunner, ReleaseUploader)
    from release_names import final_tag  # type: ignore
    from srt_parser import srt_hash  # type: ignore
    from vast_client import (  # type: ignore
        OfferFilter, VastClient, VastError, VastInstanceNotFound, VastRuntimeError)

EXIT_OK = 0
EXIT_INPUT = 2
EXIT_RUNTIME = 3

log = logging.getLogger("Generate.cli")

# уровень логов: единственная переменная окружения, которую читает этот модуль (SPEC 10)
LOG_LEVEL_ENV = "GEN_LOG_LEVEL"
LOG_LEVELS = ("INFO", "DEBUG")

# имена входных файлов по умолчанию (раздел 0, п.7 SPEC: в корне репозитория; это не настройка)
DEFAULT_SRT = "final.srt"
DEFAULT_MISSING = "missing.txt"
DEFAULT_PROMPTS = "prompts.json"
DEFAULT_CUES = "montage_cues.json"
STYLE_DIR = "Generate/model_profiles/models"
# папка режимов: style.md режима лежит здесь, если профиля нет в model_profiles/models
NISHES_DIR = "Generate/Nishes"
# файлы, без которых профиль модели не запускается (проверяются до аренды, см. _check_profile_and_preset)
PROFILE_REQUIRED_FILES = ("workflow.json", "bindings.json", "profile.yaml", "prompts/style.md")
# запасной профиль, если профиля или файла стиля для выбранного профиля нет (прежнее поведение)
FALLBACK_STYLE_PROFILE = DEFAULT_MODEL_PROFILE
# наблюдатель heartbeat (SPEC 8.3 а): пороги по умолчанию и формат времени в файле heartbeat
WATCH_DEFAULT_SILENCE_SEC = 120
WATCH_DEFAULT_CHECK_SEC = 30
HEARTBEAT_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# метка «запуск завершён»: файл рядом с heartbeat (SPEC 8.3 а)
FINISHED_SUFFIX = ".finished"
# наблюдатель: сколько ждать первый файл heartbeat (решение владельца 18.10.2026); до первой записи карты не арендуются
WATCH_FIRST_HEARTBEAT_LIMIT_SEC = 600
# исправление P4: переключение модели и прогрев занимают минуты. Если у любой карты в файле heartbeat состояние
# «switching» или «booting», порог тишины не меньше 900 с (= SWITCH_TIMEOUT_SEC в core/orchestrator.py)
WATCH_LONG_STATE_SILENCE_SEC = 900
WATCH_LONG_STATES = ("switching", "booting")
# исправление H2: у карты в обычном состоянии порог тишины не короче 300 с (запись heartbeat идёт в потоке, см. orchestrator)
WATCH_NORMAL_SILENCE_SEC = 300
# уборка по расписанию (SPEC 8.3 г): аварийный предел возраста карты и метки карт
MAX_AGE_SEC = 6 * 3600
GEN_LABEL_RE = re.compile(r"gen-([0-9]+)")
PILOT_LABEL_RE = re.compile(r"pilot-(.+)")
# метка testwf- (старый ручной тест воркфлоу, команда удалена): уборка узнаёт такие карты так же, как gen-/pilot-
TESTWF_LABEL_RE = re.compile(r"testwf-([0-9]+)")
CARD_LABEL_PREFIXES = ("gen-", "pilot-", "testwf-")
# статусы запуска GitHub Actions, при которых запуск ещё идёт (SPEC 8.3 г)
ACTIVE_RUN_STATUSES = ("in_progress", "queued", "waiting", "requested", "pending")
GH_STATUS_TIMEOUT_SEC = 60


def _err(text: str) -> None:
    # текст проходит маску до печати: в сообщении об ошибке может оказаться значение секрета (SPEC 0.1; этап 9а).
    # Код выхода не меняется; текст не обрезается.
    print(mask_text(text), file=sys.stderr)


def _usd_floor(value: float) -> str:
    """Кредит в USD до цента с округлением вниз: 4.996 не покажется как «5.00» при минимуме 5."""
    return f"{math.floor(value * 100) / 100:.2f}"


def _parse_verified(value: str) -> bool:
    """Вход --verified: только «1» (только проверенные хосты) или «0» (без фильтра по проверке).

    Любое другое значение, включая true, false и пустую строку, — ошибка аргументов (код 2),
    это происходит до первого вызова Vast. Введённое значение в сообщении не печатаем.
    Отсутствие флага (None) означает «взять из конфига» и сюда не попадает.
    """
    if value == "1":
        return True
    if value == "0":
        return False
    raise argparse.ArgumentTypeError(
        "допустимы только значения 1 и 0: 1 = только проверенные хосты, 0 = без фильтра")


def _parse_rental_type(value: str) -> Optional[str]:
    """Вход --rental-type: interruptible или on-demand. Пустая строка = не задано (конфиг не переопределяется).

    Любое другое значение — ошибка аргументов (код 2), до первого вызова Vast. Значение в сообщении не печатаем.
    """
    if value == "":
        return None
    if value in ("interruptible", "on-demand"):
        return value
    raise argparse.ArgumentTypeError("допустимы значения: interruptible, on-demand")


def _parse_scan_sec(value: str) -> Optional[int]:
    """Вход --scan-sec: целое число секунд больше 0. Пустая строка = не задано (берётся из конфига).

    Нечисловое или неположительное значение — ошибка аргументов (код 2), до первого вызова Vast.
    Введённое значение в сообщении не печатаем. Правило «не меньше 5 × scan_step_sec»
    проверяет config_loader уже на итоговом значении (после накладывания входов).
    """
    text = (value or "").strip()
    if text == "":
        return None
    if not re.fullmatch(r"[0-9]+", text) or int(text) < 1:
        raise argparse.ArgumentTypeError("допустимо только целое число секунд больше 0")
    return int(text)


# Сигналы остановки (SPEC 8.3 (в)): отмена запуска или SIGTERM переводят конвейер в режим уборки.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def _install_stop_handlers(stop: threading.Event) -> dict:
    """Ставит обработчики SIGINT и SIGTERM: они только выставляют флаг. Возвращает прежние обработчики.

    Логирование внутри обработчика не делается: оркестратор пишет строку, увидев флаг в цикле.
    Вне главного потока signal не ставится; тогда возвращается пустой словарь.
    """
    previous: dict = {}

    def _on_signal(signum, frame):  # noqa: ARG001 - сигнатура обязательна для signal
        stop.set()

    for sig in STOP_SIGNALS:
        try:
            previous[sig] = signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass
    return previous


def _restore_handlers(previous: dict) -> None:
    for sig, handler in previous.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def _balance_preflight(vast, min_balance_usd: float) -> Optional[int]:
    """Предстартовая проверка расходуемого кредита Vast.ai (SPEC 8.3, е).

    Кредит берётся через vast.get_balance_usd(), которое читает поле credit (не balance).
    Вызывается до поиска предложений и до любого вызова Gemini. Возвращает None, если
    запуск можно продолжать, иначе код завершения (сообщение уже напечатано):
    2 — кредита не хватает, 3 — кредит не удалось проверить. В обоих случаях ничего не потрачено.
    """
    try:
        credit = vast.get_balance_usd()
    except VastRuntimeError as e:
        # текст ошибки клиента безопасен: ключ в нём уже замаскирован (SPEC 0.1)
        _err(f"Не удалось проверить кредит Vast.ai: {e}. "
             f"Запуск не начат, карты не арендованы.")
        return EXIT_RUNTIME
    if credit < min_balance_usd:
        _err(f"Недостаточно средств на Vast.ai: кредит {_usd_floor(credit)} USD, "
             f"нужно не менее {min_balance_usd:.2f} USD. Пополните баланс и запустите снова.")
        return EXIT_INPUT
    log.info("Кредит Vast.ai: %s USD, минимум %.2f USD.", _usd_floor(credit), min_balance_usd)
    return None


def _vast_preflight(vast, min_balance_usd: float) -> Optional[int]:
    """Предстартовая проверка Vast API (SPEC 8.3, е): только чтение, до любого поиска и аренды.

    Сначала эндпоинт списка экземпляров: без него уборка (kill-cards) не сможет найти карты,
    и ошибка выплыла бы уже после аренды. Затем кредит. Возвращает None (можно продолжать)
    или код завершения; сообщение уже напечатано. В обоих случаях ничего не арендовано.
    """
    try:
        vast.check_instances_endpoint()
    except VastRuntimeError as e:
        # текст ошибки клиента безопасен: ключ в нём уже замаскирован, путь эндпоинта назван (SPEC 0.1)
        _err(f"Предстартовая проверка Vast API не пройдена: {e}. "
             f"Запуск не начат, карты не арендованы.")
        return EXIT_RUNTIME
    log.info("Эндпоинт списка экземпляров Vast отвечает.")
    return _balance_preflight(vast, min_balance_usd)


def _find_symbol(name: str, modules: tuple[str, ...]):
    """Ищет класс в перечисленных модулях core (пакетный и плоский импорт)."""
    for mod in modules:
        for prefix in ("Generate.core.", ""):
            try:
                module = importlib.import_module(prefix + mod)
            except ImportError:
                continue
            obj = getattr(module, name, None)
            if obj is not None:
                return obj
    raise ImportError(f"не найден {name}")


def _load_cfg(path: Optional[str], overrides: Optional[dict] = None) -> tuple[Optional[Config], Optional[int]]:
    """Возвращает (конфиг, None) или (None, код_ошибки); сообщение уже напечатано."""
    try:
        return load_config(path, overrides), None
    except GeminiInputError as e:
        _err(str(e))
        return None, EXIT_INPUT


def _frame_rule_for(profile: str) -> Optional[dict]:
    # профиль типа image (фото): правила кадров нет и запасной профиль не подставляется (STEP 7, блок B2)
    if profile_exists(profile) and load_profile_type(profile) == "image":
        return None
    # правило кадров берётся из profile.yaml выбранного профиля; если профиля нет, из запасного
    # (прежнее поведение: тот же 8k+1)
    src = profile if profile_exists(profile) else FALLBACK_STYLE_PROFILE
    return load_profile_frame_rule(src)


def _build_timing(cfg: Config, profile: str):
    frame_rule = _frame_rule_for(profile)
    if frame_rule is None:
        return None  # профиль фото: тайминг не строится (STEP 7, блок B2)
    cls = _find_symbol("TimingParams", ("timing", "gemini_prompts", "gemini_orchestrator"))
    # gpu_max_sec в конфиге может быть null: тогда берётся из профиля модели
    gpu_max = (cfg.gpu_max_sec if cfg.gpu_max_sec is not None
               else load_profile_number(profile, "gpu_max_sec"))
    return cls(fps=cfg.fps, frame_rule=frame_rule,
               clip_min_sec=cfg.clip_min_sec, clip_max_sec=cfg.clip_max_sec,
               gpu_max_sec=gpu_max, tail_pad_sec=cfg.tail_pad_sec)


def _check_photo_profile(photo_profile: str) -> Optional[int]:
    """Профиль фото (--photo-profile): папка с profile.yaml и тип image. Иначе — ошибка входа (STEP 7, блок B2).

    Возвращает None, если всё на месте; иначе печатает сообщение на русском и возвращает EXIT_INPUT.
    """
    try:
        folder = profile_dir(photo_profile)
    except GeminiInputError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    if not folder.is_dir() or not (folder / "profile.yaml").is_file():
        _err(f"Ошибка входных данных: профиль фото «{photo_profile}» не найден: нет папки "
             f"models/{photo_profile}/ или файла profile.yaml.")
        return EXIT_INPUT
    try:
        ptype = load_profile_type(photo_profile)
    except GeminiInputError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    if ptype != "image":
        _err(f"Ошибка входных данных: профиль фото «{photo_profile}» имеет тип «{ptype}»; "
             f"для фото нужен профиль с type: image.")
        return EXIT_INPUT
    return None


def _check_profile_and_preset(model_profile: str, preset: str) -> Optional[int]:
    """Проверка входов профиля модели и пресета ДО поиска цен и любого вызова Vast (вход run).

    Профиль: папка Generate/model_profiles/models/<профиль>/ должна существовать и содержать
    PROFILE_REQUIRED_FILES. Пресет: «none» допустим всегда; иначе нужен непустой файл пресета
    (проверка та же, что при сборке системной инструкции: read_preset).
    Возвращает None, если всё на месте; иначе печатает сообщение на русском и возвращает EXIT_INPUT.
    """
    try:
        folder = profile_dir(model_profile)
    except GeminiInputError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    if not folder.is_dir():
        _err(f"Ошибка входных данных: профиль модели «{model_profile}» не найден: нет папки "
             f"models/{model_profile}/.")
        return EXIT_INPUT
    missing = [name for name in PROFILE_REQUIRED_FILES if not (folder / name).is_file()]
    if missing:
        _err(f"Ошибка входных данных: профиль модели «{model_profile}» неполный: нет файлов "
             f"{', '.join(missing)}.")
        return EXIT_INPUT
    if preset == PRESET_NONE:
        return None
    try:
        read_preset(preset)
    except GeminiInputError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    return None


def _style_dir(profile: str) -> str:
    """Папка, где лежит профиль для style.md: сначала STYLE_DIR, затем NISHES_DIR (тот же порядок, что profile_dir)."""
    if os.path.isdir(os.path.join(STYLE_DIR, profile)):
        return STYLE_DIR
    if os.path.isdir(os.path.join(NISHES_DIR, profile)):
        return NISHES_DIR
    return STYLE_DIR


def _style_file_for(profile: str) -> str:
    """Путь к prompts/style.md профиля: STYLE_DIR, NISHES_DIR или NISHES_DIR/<niche>/i2v."""
    candidate = f"{_style_dir(profile)}/{profile}/prompts/style.md"
    if not os.path.isfile(candidate) and profile.endswith("_i2v") and len(profile) > 4:
        i2v_path = f"{NISHES_DIR}/{profile[:-4]}/i2v/prompts/style.md"
        if os.path.isfile(i2v_path):
            return i2v_path
    return candidate


def _srt_kwargs(profile: str, srt_path: str) -> dict:
    """srt_path для _build_prompt_config — только профилю с text_language: srt; остальным вызов прежний (без аргумента)."""
    try:
        lines = (profile_dir(profile) / "profile.yaml").read_text(encoding="utf-8").splitlines()
    except (OSError, GeminiInputError):
        return {}
    return {"srt_path": srt_path} if _profile_flag(lines, "text_language", profile, default="") == "srt" else {}


def _niche_preset_file(profile: str, preset: str) -> Optional[str]:
    """Файл prompts/preset.md папки ниши: только при пресете «none» и профиле из папки Nishes.
    Именованный пресет (не none) не меняется; у других профилей файла нет — None."""
    if preset != PRESET_NONE:
        return None
    try:
        folder = profile_dir(profile)
    except GeminiInputError:
        return None
    if folder.parent.name != "Nishes" or folder.name != profile:
        return None
    path = folder / "prompts" / "preset.md"
    return str(path) if path.is_file() else None


def _load_segment_cues(cues_path: Optional[str], segments: list) -> Optional[dict]:
    """Загружает montage_cues.json и сопоставляет подсказки с сегментами SRT.

    Пустая строка, None или «none» -> None (работа без cues).
    Если передан путь по умолчанию (montage_cues.json) и файла нет -> INFO-лог и None.
    Если передан явный пользовательский путь и файла нет -> GeminiInputError.
    """
    raw = (cues_path or "").strip()
    if not raw or raw.lower() == "none":
        return None
    if not os.path.isfile(raw):
        if raw == DEFAULT_CUES and os.path.basename(raw) == DEFAULT_CUES:
            log.info("%s не найден, работаем без cues.", DEFAULT_CUES)
            return None
        raise GeminiInputError(f"Файл cues не найден: {raw}")
    try:
        from Generate.core.cues_loader import load_montage_cues, map_cues_to_segments
    except ImportError:  # pragma: no cover
        from cues_loader import load_montage_cues, map_cues_to_segments  # type: ignore
    try:
        data = load_montage_cues(raw)
        mapped = map_cues_to_segments(segments, data)
    except (ValueError, OSError) as exc:
        raise GeminiInputError(f"Ошибка загрузки файла cues ({raw}): {exc}") from None
    log.info("Загружены cues из %s: сопоставлено сегментов %d из %d.", raw, len(mapped), len(segments))
    return mapped


def _build_prompt_config(profile: str, batch_size: int, preset: str = PRESET_NONE,
                         fail_fast: bool = False, raw_dir: Optional[str] = None,
                         srt_path: Optional[str] = None,
                         segment_cues: Optional[dict] = None):
    cls = _find_symbol("PromptConfig", ("gemini_prompts", "gemini_orchestrator", "timing"))
    # тип профиля (type: video | image) читается строкой, без PyYAML; значения по умолчанию нет
    try:
        profile_lines = (profile_dir(profile) / "profile.yaml").read_text(encoding="utf-8").splitlines()
    except OSError:
        profile_lines = []
    media = next((ln.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
                  for ln in profile_lines if ln.startswith("type:")), None)
    if media not in ("video", "image"):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml не задан тип «type» (video или image).")
    style_file = _style_file_for(profile)
    # профиль type: image (фото, Z-Image-Turbo) читает только свой style.md и не подменяется стилем LTX
    if load_profile_type(profile) == "image":
        if not os.path.isfile(style_file):
            raise GeminiInputError(
                f"Ошибка входных данных: для профиля {profile} (type: image) "
                f"не найден файл стиля: {style_file}")
    elif not os.path.isfile(style_file):
        # профили video и без поля type: прежняя подмена на профиль по умолчанию
        style_file = f"{STYLE_DIR}/{FALLBACK_STYLE_PROFILE}/prompts/style.md"
    # флаги ответа и исправлений из profile.yaml; без них поведение прежнее (refs выключены, on_unfixed: keep)
    refs_enabled = _profile_flag(profile_lines, "refs_enabled", profile, default="false") == "true"
    on_unfixed = _profile_flag(profile_lines, "on_unfixed", profile, default="keep")
    if on_unfixed not in ("keep", "fail"):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml on_unfixed должен быть «keep» или «fail».")
    if _profile_flag(profile_lines, "refs_enabled", profile, default="false") not in ("true", "false"):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml refs_enabled должен быть true или false.")
    # relaxed_rules и text_language из profile.yaml: без ключей — пусто и None, как раньше
    relaxed_rules, text_language = profile_relaxation(profile_lines, profile)
    for rule in sorted(relaxed_rules):
        # один раз на прогон и профиль; текст модели в лог не пишется
        log.info("Правило «%s» отключено профилем %s (relaxed_rules): проверка этого правила пропускается.",
                 rule, profile)
    # язык текста в кадре: «srt» — определяется по SRT прогона (код); явное название из профиля — как задано
    frame_language = None
    if text_language == "srt":
        frame_language = detect_srt_language(srt_path) if srt_path else None
    elif text_language is not None:
        frame_language = text_language
    # референсы: число ref_N.png в refs профиля, не больше REF_MAX; без refs_enabled — REF_MAX, как раньше
    ref_max = count_ref_files(profile_dir(profile) / "refs", profile) if refs_enabled else REF_MAX
    # allowed_refs: разрешённые сочетания refs из profile.yaml; без поля — None, как раньше
    allowed_refs = parse_allowed_refs(profile_lines, profile)
    # пресет ниши: файл prompts/preset.md, если пресет не выбран («none»)
    niche_preset_file = _niche_preset_file(profile, preset)
    # правила содержания из prompts/rules.yaml папки профиля; без файла — значения по умолчанию (прежнее поведение)
    rules = load_rules(profile_dir(profile) / "prompts" / "rules.yaml")
    # max_characters в profile.yaml — устаревший ключ: действует, пока значение не перенесено в rules.yaml
    legacy_max = _profile_int(profile_lines, "max_characters", profile)
    if legacy_max is not None:
        log.warning("Ключ max_characters в profile.yaml профиля %s устарел: перенесите его в prompts/rules.yaml "
                    "(сейчас взято значение из profile.yaml).", profile)
        if rules.max_characters is None:
            rules.max_characters = legacy_max
        elif rules.max_characters != legacy_max:
            raise GeminiInputError(
                f"Ошибка входных данных: max_characters в profile.yaml ({legacy_max}) не совпадает с "
                f"prompts/rules.yaml ({rules.max_characters}) профиля {profile}.")
    max_prompt_chars = _profile_int(profile_lines, "max_prompt_chars", profile)
    # fail_fast и raw_dir по умолчанию выключены: без них конфиг прежний
    kwargs = {"refs_enabled": refs_enabled, "on_unfixed": on_unfixed, "fail_fast": fail_fast, "raw_dir": raw_dir,
              "relaxed_rules": relaxed_rules, "text_language": text_language, "frame_language": frame_language,
              "ref_max": ref_max, "allowed_refs": allowed_refs if refs_enabled else None,
              "niche_preset_file": niche_preset_file}
    kwargs["rework_style_flag_without_refs"] = load_profile_rework_style_flag_without_refs(profile)  # ключ профиля: клип только с флагом стиля в очередь исправлений
    # батч одним текстом и поле setting: ключ prompt_batch_form профиля (cartoon_photos); без ключа — blocks, как раньше
    batch_form = _profile_flag(profile_lines, "prompt_batch_form", profile, default="blocks")
    if batch_form not in ("blocks", "passage"):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml prompt_batch_form должен быть blocks или passage.")
    batch_passage = batch_form == "passage"
    if batch_passage:
        kwargs["batch_passage"] = True
    # передаём только заданные ключи: без них конфиг и фейки получают те же аргументы, что раньше
    kwargs["rules"] = rules
    if rules.max_characters is not None:
        kwargs["max_characters"] = rules.max_characters
    if max_prompt_chars is not None:
        kwargs["max_prompt_chars"] = max_prompt_chars
    if refs_enabled:
        # ответ с номерами референсов: список целых на каждый сегмент
        kwargs["response_format"] = [{"segment_index": int, "prompt": str, "refs": [int]}]
    if batch_passage:
        # ответ cartoon_photos: setting перед prompt; refs добавляется только у профиля с референсами
        item = {"segment_index": int, "setting": str, "prompt": str}
        if refs_enabled:
            item["refs"] = [int]
        kwargs["response_format"] = [item]
    # диагностика сырых ответов: блок debug в profile.yaml; без блока или false — ключи не передаются, как раньше
    dump_raw = _profile_nested_flag(profile_lines, "debug", "dump_raw_responses", profile, default="false")
    if dump_raw not in ("true", "false"):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml debug.dump_raw_responses должен быть true или false.")
    if dump_raw == "true":
        kwargs["dump_raw_responses"] = True
        kwargs["niche"] = profile
    # batch_size профиля (video и photo): задаёт и обычные батчи, и пакеты исправлений; без ключа — как раньше
    profile_batch = load_profile_batch_size(profile)
    if profile_batch is not None:
        batch_size = profile_batch
        kwargs["fix_batch_size"] = profile_batch
    if segment_cues is not None:
        kwargs["segment_cues"] = segment_cues
    return cls(style_file=style_file, media=media, batch_size=batch_size, preset=preset, **kwargs)


def _profile_flag(lines: list, key: str, profile: str, default: str) -> str:
    """Значение поля верхнего уровня из profile.yaml строкой, без PyYAML. Нет поля — default."""
    for ln in lines:
        if ln.startswith(key + ":"):
            return ln.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'").lower() or default
    return default


def _profile_nested_flag(lines: list, section: str, key: str, profile: str, default: str) -> str:
    """Поле второго уровня (key внутри блока section:) из profile.yaml строкой, без PyYAML. Нет блока или поля — default.

    Блок — строка без отступа «section:»; поле — строка с отступом «key: значение» внутри него. Пустые строки и
    строки-комментарии пропускаются; значение без комментария, в нижнем регистре."""
    inside = False
    for ln in lines:
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        if not ln[0].isspace():
            # Русский: новая строка верхнего уровня закрывает прошлый блок
            inside = ln.split("#", 1)[0].strip() == section + ":"
            continue
        if inside and ln.strip().startswith(key + ":"):
            return ln.strip().split(":", 1)[1].split("#", 1)[0].strip().strip("\"'").lower() or default
    return default


def _profile_int(lines: list, key: str, profile: str) -> Optional[int]:
    """Целое поле верхнего уровня из profile.yaml. Нет поля — None (поведение как раньше); не целое ≥1 — ошибка."""
    raw = _profile_flag(lines, key, profile, default="")
    if raw == "":
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml {key} должен быть целым числом не меньше 1.")
    return int(raw)


def _segments_mode(profile: str) -> str:
    """Режим списка клипов из profile.yaml ниши: «missing» (номера из missing.txt, по умолчанию) или «all» (все сегменты SRT).

    Нет поля segments — «missing», как раньше; любое другое значение — ошибка входа, до трат.
    """
    try:
        lines = (profile_dir(profile) / "profile.yaml").read_text(encoding="utf-8").splitlines()
    except (OSError, GeminiInputError):
        return "missing"
    mode = _profile_flag(lines, "segments", profile, default="missing")
    if mode not in ("missing", "all"):
        raise GeminiInputError(
            f"Ошибка входных данных: в профиле {profile}/profile.yaml segments должен быть «missing» или «all», "
            f"а не «{mode}».")
    return mode


def _key_names_range(provider: str) -> str:
    """Диапазон имён переменных ключей семейства для вывода (значения ключей не выводятся).

    Имена собираются из констант модулей ключей, поэтому литеральных имён переменных в коде cli нет.
    Импорт ленивый: без модуля OpenRouter путь gemini работает как раньше.
    """
    if provider == "openrouter":
        try:
            from Generate.core.openrouter_transport import KEY_ENV_COUNT, KEY_ENV_PREFIX
        except ImportError:  # плоский импорт, как в остальных модулях core
            from core.openrouter_transport import KEY_ENV_COUNT, KEY_ENV_PREFIX  # type: ignore
    else:
        try:
            from Generate.core.gemini_pool import KEY_ENV_COUNT, KEY_ENV_PREFIX
        except ImportError:  # плоский импорт
            from core.gemini_pool import KEY_ENV_COUNT, KEY_ENV_PREFIX  # type: ignore
    return f"{KEY_ENV_PREFIX}1…{KEY_ENV_PREFIX}{KEY_ENV_COUNT}"


def resolve_text_family(cfg: Config, requested: Optional[str],
                        profile: Optional[str] = None) -> tuple[str, str, Optional[list[str]]]:
    """Семейство текстовой модели.

    Приоритет: requested (--text-model), затем text_model из profile.yaml профиля режима,
    затем default_text_model из конфига. Возвращает (имя, провайдер, модели); у gemini модели
    могут быть None (берутся из gemini_models). Неизвестное имя = ошибка входа (GeminiInputError, код 2).
    """
    from_profile = load_profile_text_model(profile) if profile else None
    name = requested or from_profile or cfg.default_text_model
    if name not in cfg.text_model_families:
        raise GeminiInputError(
            f"Ошибка входных данных: неизвестное семейство текстовой модели «{name}». "
            f"Доступны: {', '.join(sorted(cfg.text_model_families))}.")
    spec = cfg.text_model_families[name]
    return name, spec["provider"], spec["models"]


def _text_chain(cfg: Config, family: tuple) -> list[str]:
    """Цепочка моделей семейства; у gemini без явного списка это gemini_models (как раньше)."""
    return list(family[2] or cfg.gemini_models)


def _text_family_line(cfg: Config, family: tuple) -> str:
    """Строка для check: семейство, провайдер, модели по порядку и имена ключей (значения ключей не выводятся)."""
    name, provider, _models = family
    return (f"Текстовая модель: семейство {name}, провайдер {provider}, "
            f"модели: {', '.join(_text_chain(cfg, family))}, ключи: {_key_names_range(provider)}")


def _gemini_options(cfg: Config, family: tuple) -> dict:
    opts = {"models": tuple(_text_chain(cfg, family)), "rpm_limit": cfg.gemini_rpm_limit,
            "tpm_limit": cfg.gemini_tpm_limit, "rpd_limit": cfg.gemini_rpd_limit,
            "transient_switch_after": cfg.gemini_transient_switch_after}
    if family[1] == "openrouter":
        # число отправок в окне из конфига: по нему считаются потоки OpenRouter; для gemini ключа нет
        opts["openrouter_sends_per_window"] = cfg.openrouter_sends_per_window
    return opts


def _make_transport(cfg: Config, family: tuple):
    if family[1] == "openrouter":
        # импорт внутри функции: без модуля OpenRouter путь gemini работает как раньше
        try:
            from Generate.core.openrouter_transport import OpenRouterTransport
        except ImportError:  # плоский импорт, как в остальных модулях core
            from core.openrouter_transport import OpenRouterTransport  # type: ignore
        # один набор лимитов из openrouter_limits на каждую модель семейства (на ключ)
        limits = (cfg.openrouter_limits["rpm"], cfg.openrouter_limits["tpm"], cfg.openrouter_limits["rpd"])
        model_limits = {m: limits for m in _text_chain(cfg, family)}
        # model_limits передаётся для совместимости и не используется: лимиты заменены планировщиком отправок
        return OpenRouterTransport(base_url=cfg.openrouter_base_url, model_limits=model_limits,
                                   max_output_tokens=cfg.openrouter_max_output_tokens,
                                   reasoning_effort=cfg.openrouter_reasoning_effort,
                                   send_gap_sec=cfg.openrouter_send_gap_sec,
                                   sends_per_window=cfg.openrouter_sends_per_window,
                                   window_sec=cfg.openrouter_window_sec)
    cls = _find_symbol("RealTransport", ("gemini_client", "gemini_transport",
                                          "gemini_orchestrator", "gemini_prompts"))
    # лимиты по моделям из раздела gemini_model_limits; раздела нет: один набор лимитов для всех моделей (как раньше)
    model_limits = {m: (v["rpm"], v["tpm"], v["rpd"]) for m, v in (cfg.gemini_model_limits or {}).items()}
    # лимиты из конфига попадают в пул ключей; ключ читается внутри класса
    return cls(rpm_limit=cfg.gemini_rpm_limit, tpm_limit=cfg.gemini_tpm_limit,
               rpd_limit=cfg.gemini_rpd_limit, model_limits=model_limits or None)


def _make_release_store(repo: str):
    cls = _find_symbol("GhReleaseStore", ("release_adapter",))
    return cls(repo=repo)


def _load_srt(srt_path: str):
    """Возвращает (сегменты, None) или (None, код_ошибки); сообщение уже напечатано."""
    if not os.path.isfile(srt_path):
        _err(f"Ошибка входных данных: файл SRT не найден: {srt_path}")
        return None, EXIT_INPUT
    try:
        return parse_srt(srt_path), None
    except SrtError as e:
        _err(f"Ошибка входных данных: файл SRT не разобран ({srt_path}). {e}")
        return None, EXIT_INPUT
    except (OSError, UnicodeDecodeError) as e:
        # из исключения берём только тип: текст может содержать лишнее
        _err(f"Ошибка входных данных: файл SRT не удалось прочитать "
             f"({srt_path}): {type(e).__name__}.")
        return None, EXIT_INPUT


def _resolve_docker_image(docker_image: str) -> str:
    """Имя образа карты (SPEC 8.4, вариант A): значение возвращается как есть.

    Проверяется только, что строка непустая и без пробельных символов. ValueError несёт текст
    для пользователя.
    """
    if not docker_image:
        raise ValueError("образ Docker пуст: укажите имя образа без пробелов.")
    if any(ch.isspace() for ch in docker_image):
        raise ValueError("имя образа Docker содержит пробельные символы.")
    return docker_image


def _check_previews(prompts_count, prompts_file: str, photo_profile) -> Optional[int]:
    """Превью из prompts.txt: переключатель 1..4 требует фото-модели и читаемый файл с промптами.

    Переключатель «выкл» (или пусто) ничего не проверяет. Ошибка — до аренды карт."""
    try:
        if previews.count_value(prompts_count) == 0:
            return None
        if not photo_profile:
            raise previews.PreviewInputError("Превью не запускаются: фото-модель выключена (photo_model=none).")
        specs = previews.load_prompt_specs(prompts_file)
        if any(refs is not None for _text, refs in specs):
            # блоки с refs: фото-профиль должен вести референсы; сочетания и метки — по профилю ниши
            try:
                lines = profile_dir(photo_profile).joinpath("profile.yaml").read_text(encoding="utf-8").splitlines()
            except (OSError, GeminiInputError):
                raise previews.PreviewInputError(
                    f"Превью с refs: профиль фото-модели «{photo_profile}» не читается (profile.yaml).") from None
            if _profile_flag(lines, "refs_enabled", photo_profile, default="false") != "true":
                raise previews.PreviewInputError(
                    f"Превью с refs: в блоках файла промптов, но фото-профиль «{photo_profile}» "
                    f"не ведёт референсы (refs_enabled: true нужен в profile.yaml).")
            previews.check_refs(specs, parse_allowed_refs(lines, photo_profile))
    except (previews.PreviewInputError, GeminiInputError) as exc:
        _err(f"Ошибка входных данных: {exc}")
        return EXIT_INPUT
    return None


def _validate_i2v_params(
    args,
) -> tuple[float, float, float, Optional[float], Optional[float], float]:
    """Проверяет числовые параметры --i2v-mode; при ошибке бросает GeminiInputError."""
    intro_minutes = float(getattr(args, "intro_minutes", 3.0))
    intro_video_percent = float(getattr(args, "intro_video_percent", 70.0))
    after_intro_video_percent = float(getattr(args, "after_intro_video_percent", 10.0))
    raw_total = getattr(args, "total_video_percent", None)
    total_video_percent = float(raw_total) if raw_total is not None else None
    raw_after_half = getattr(args, "after_half_video_percent", None)
    after_half_video_percent = float(raw_after_half) if raw_after_half is not None else None
    min_anim_sec = float(getattr(args, "min_anim_sec", 2.5))
    if not math.isfinite(intro_minutes) or intro_minutes < 0:
        raise GeminiInputError("Ошибка входных данных: --intro-minutes должен быть неотрицательным числом.")
    if not math.isfinite(intro_video_percent) or not 0.0 <= intro_video_percent <= 100.0:
        raise GeminiInputError("Ошибка входных данных: --intro-video-percent должен быть от 0 до 100.")
    if not math.isfinite(after_intro_video_percent) or not 0.0 <= after_intro_video_percent <= 100.0:
        raise GeminiInputError("Ошибка входных данных: --after-intro-video-percent должен быть от 0 до 100.")
    if total_video_percent is not None and (
        not math.isfinite(total_video_percent) or not 0.0 <= total_video_percent <= 100.0
    ):
        raise GeminiInputError("Ошибка входных данных: --total-video-percent должен быть от 0 до 100.")
    if after_half_video_percent is not None and (
        not math.isfinite(after_half_video_percent) or not 0.0 <= after_half_video_percent <= 100.0
    ):
        raise GeminiInputError("Ошибка входных данных: --after-half-video-percent должен быть от 0 до 100.")
    if not math.isfinite(min_anim_sec) or min_anim_sec < 0:
        raise GeminiInputError("Ошибка входных данных: --min-anim-sec должен быть неотрицательным числом.")
    return (
        intro_minutes,
        intro_video_percent,
        after_intro_video_percent,
        total_video_percent,
        after_half_video_percent,
        min_anim_sec,
    )



__all__ = [
    'EXIT_OK',
    'EXIT_INPUT',
    'EXIT_RUNTIME',
    'log',
    'LOG_LEVEL_ENV',
    'LOG_LEVELS',
    'DEFAULT_SRT',
    'DEFAULT_MISSING',
    'DEFAULT_PROMPTS',
    'DEFAULT_CUES',
    'STYLE_DIR',
    'NISHES_DIR',
    'PROFILE_REQUIRED_FILES',
    'FALLBACK_STYLE_PROFILE',
    'WATCH_DEFAULT_SILENCE_SEC',
    'WATCH_DEFAULT_CHECK_SEC',
    'HEARTBEAT_UTC_FORMAT',
    'FINISHED_SUFFIX',
    'WATCH_FIRST_HEARTBEAT_LIMIT_SEC',
    'WATCH_LONG_STATE_SILENCE_SEC',
    'WATCH_LONG_STATES',
    'WATCH_NORMAL_SILENCE_SEC',
    'MAX_AGE_SEC',
    'GEN_LABEL_RE',
    'PILOT_LABEL_RE',
    'TESTWF_LABEL_RE',
    'CARD_LABEL_PREFIXES',
    'ACTIVE_RUN_STATUSES',
    'GH_STATUS_TIMEOUT_SEC',
    '_err',
    '_usd_floor',
    '_parse_verified',
    '_parse_rental_type',
    '_parse_scan_sec',
    'STOP_SIGNALS',
    '_install_stop_handlers',
    '_restore_handlers',
    '_balance_preflight',
    '_vast_preflight',
    '_find_symbol',
    '_load_cfg',
    '_frame_rule_for',
    '_build_timing',
    '_check_photo_profile',
    '_check_profile_and_preset',
    '_style_dir',
    '_style_file_for',
    '_srt_kwargs',
    '_niche_preset_file',
    '_load_segment_cues',
    '_build_prompt_config',
    '_profile_flag',
    '_profile_nested_flag',
    '_profile_int',
    '_segments_mode',
    '_key_names_range',
    'resolve_text_family',
    '_text_chain',
    '_text_family_line',
    '_gemini_options',
    '_make_transport',
    '_make_release_store',
    '_load_srt',
    '_resolve_docker_image',
    '_check_previews',
    '_validate_i2v_params',
]

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
