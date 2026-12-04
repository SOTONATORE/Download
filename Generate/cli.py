"""Точка входа второй части: ``python -m Generate.cli <команда> [параметры]``.

Команды:
    check       проверка конфигурации и входных файлов (SRT разбирается, missing.txt существует);
    run         основной запуск генерации (оркестратор, Gemini, Vast.ai, Release);
    kill-cards  уничтожение арендованных карт по метке (шаг ``if: always()``);
    watch-heartbeat  наблюдатель heartbeat: фоновый процесс шага run (SPEC 8.3 а);
    cleanup-vast  уборка забытых карт по метке и статусу запуска (SPEC 8.3 г; cleanup_vast.yml);
    finalize-release  выдача уже готовых клипов: prompts.json и generated_links.txt (ФИНАЛ · ГЕНЕРАЦИЯ)
                (шаг ``if: always()``, в том числе после отмены запуска).

Коды завершения:
    0  успех (в том числе «генерировать нечего»);
    2  ошибка входных данных или конфигурации до любых трат (нет файла, битый SRT,
       неверный config, неверные аргументы);
    3  прочая ошибка выполнения или частичный результат.

Настройки: значения по умолчанию берутся из Generate/config.default.yaml через
Generate/core/config_loader.py (схема проверяется, см. SPEC 3). Входы workflow
(аргументы CLI) переопределяют файл и проходят ту же проверку. Секреты сюда не попадают.

Ключи читаются только внутри клиентов и нигде не печатаются (SPEC 0.1).
Из окружения читается только GEN_LOG_LEVEL (INFO или DEBUG, по умолчанию INFO);
он же передаётся карте. Репозиторий и номер запуска передаются явными параметрами
командной строки (--repo, --run-id). Стандартная библиотека, httpx и PyYAML (конфиг).
Пути не зашиты: берутся из параметров.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import os
import re
import shutil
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


def cmd_check(args: argparse.Namespace) -> int:
    """Проверяет конфигурацию, SRT и наличие missing.txt (без разбора missing)."""
    # --scan-sec проверяется здесь же, до любого вызова Vast (предстартовая проверка workflow)
    _cfg, code = _load_cfg(args.config, {"scan_sec": getattr(args, "scan_sec", None)})
    if code is not None:
        return code

    i2v_mode = bool(getattr(args, "i2v_mode", False))
    photo_profile = getattr(args, "photo_profile", None) or None
    i2v_video_profile = None
    if i2v_mode:
        try:
            (
                intro_minutes,
                intro_video_percent,
                after_intro_video_percent,
                total_video_percent,
                after_half_video_percent,
                min_anim_sec,
            ) = _validate_i2v_params(args)
        except GeminiInputError as e:
            _err(str(e))
            return EXIT_INPUT
        if photo_profile is None:
            _err("Ошибка входных данных: режим --i2v-mode требует --photo-profile.")
            return EXIT_INPUT
        input_code = _check_photo_profile(photo_profile)
        if input_code is not None:
            return input_code
        i2v_video_profile = f"{photo_profile}_i2v"
        input_code = _check_profile_and_preset(i2v_video_profile, PRESET_NONE)
        if input_code is not None:
            return input_code
        try:
            i2v_type = load_profile_type(i2v_video_profile)
        except GeminiInputError as e:
            _err(f"Ошибка входных данных: {e}")
            return EXIT_INPUT
        if i2v_type != "video":
            _err(f"Ошибка входных данных: I2V-профиль «{i2v_video_profile}» имеет тип «{i2v_type}»; "
                 f"нужен профиль с type: video.")
            return EXIT_INPUT

    # семейство текстовой модели; для openrouter нужен хотя бы один ключ OPENROUTER (до любого вызова Vast)
    try:
        family_profile = i2v_video_profile if i2v_mode else (photo_profile or _cfg.model_profile)
        family = resolve_text_family(_cfg, getattr(args, "text_model", None), family_profile)
    except GeminiInputError as e:
        _err(str(e))
        return EXIT_INPUT
    if family[1] == "openrouter":
        try:
            from Generate.core.openrouter_transport import load_openrouter_keys
        except ImportError:  # плоский импорт
            from core.openrouter_transport import load_openrouter_keys  # type: ignore
        try:
            load_openrouter_keys()
        except GeminiInputError as e:
            _err(str(e))
            return EXIT_INPUT

    segments, code = _load_srt(args.srt)
    if code is not None:
        return code

    # содержимое missing.txt здесь НЕ разбирается (отдельный этап, раздел 9)
    if not os.path.isfile(args.missing):
        _err(f"Ошибка входных данных: файл missing не найден: {args.missing}")
        return EXIT_INPUT

    # превью (prompts.txt): проверяются до аренды; при «выкл» файл не читается
    code = _check_previews(getattr(args, "prompts_count", None), getattr(args, "prompts_file", ""),
                           photo_profile)
    if code is not None:
        return code

    try:
        segment_cues = _load_segment_cues(getattr(args, "cues", None), segments)
    except GeminiInputError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT

    print(f"Конфигурация в порядке: {Path(args.config or DEFAULT_CONFIG_PATH).name}")
    print(_text_family_line(_cfg, family))
    print(f"Проверка пройдена. Сегментов в SRT: {len(segments)}")
    if segment_cues is not None:
        print(f"Cues: сопоставлено сегментов {len(segment_cues)} из {len(segments)}")
    if i2v_mode:
        if total_video_percent is not None or after_half_video_percent is not None:
            parts = [f"вступление {intro_minutes:g} мин ({intro_video_percent:g}%)"]
            if total_video_percent is not None:
                parts.append(f"всего {total_video_percent:g}%")
            if after_half_video_percent is not None:
                parts.append(f"после середины {after_half_video_percent:g}%")
            parts.append(f"порог {min_anim_sec:g} с")
            print(f"Режим I2V: фото {photo_profile}, видео {i2v_video_profile}, {', '.join(parts)}")
        else:
            print(f"Режим I2V: фото {photo_profile}, видео {i2v_video_profile}, "
                  f"вступление {intro_minutes:g} мин ({intro_video_percent:g}%), "
                  f"далее {after_intro_video_percent:g}%, порог {min_anim_sec:g} с")
    if previews.count_value(getattr(args, "prompts_count", None)):
        print(f"Превью: файл промптов {args.prompts_file}, вариантов на промпт {args.prompts_count}")
    print(f"srt_hash: {srt_hash(segments)}")
    return EXIT_OK


def _print_summary(s) -> None:
    def g(name, default=0):
        return getattr(s, name, default)

    avg = float(g("avg_render_sec", 0.0))
    print("Итоги запуска:")
    print(f"  нужно сделать клипов: {g('total_needed')}")
    print(f"  готово: {g('completed')}")
    print(f"  с ошибкой: {g('failed')}")
    print(f"  не обработано: {g('pending')}")
    print(f"  уже было в Release: {g('skipped_done')}")
    print(f"  арендовано карт: {g('cards_rented')}")
    print(f"  уничтожено карт: {g('destroyed_cards')}")
    print(f"  среднее время клипа от отправки до выгрузки, с: {avg:.1f}" if avg > 0
          else "  среднее время клипа от отправки до выгрузки, с: нет данных")
    print(f"  потрачено, USD: {float(g('spent_usd', 0.0)):.2f}")
    if g("deadline_reached", False):
        print("  достигнут срок задания: новые клипы не брались")
    if g("budget_exceeded", False):
        print("  достигнут потолок расходов")
    fallback = g("fallback_photos", None) or []
    if fallback:
        print(f"  резервное фото (I2V не удалось): {len(fallback)}")
    if not g("cleanup_ok", True):
        print("  ВНИМАНИЕ: карты могли остаться арендованными, проверьте Vast.ai")


def _pilot_mode(args: argparse.Namespace) -> bool:
    """Флаг пилота ComfyUI; у старых вызовов без атрибута (тесты, прежние аргументы) — выключен."""
    return bool(getattr(args, "pilot", False))


# onstart пилота: карта скачивает pilot_start.sh из коммита, который тестируется, и запускает его с bash
PILOT_START_PATH = "Generate/worker/pilot_start.sh"
PILOT_ONSTART_LOG = "/opt/pilot/onstart.log"
_PILOT_SHA_RE = re.compile(r"[0-9a-f]{40}")
_PILOT_REPO_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def pilot_onstart_cmd(sha: str, repo: str) -> str:
    """Текст onstart пилота для --pilot-start-cmd (workflow подставляет GITHUB_SHA и REPO).

    Скрипт скачивается по raw-адресу коммита и запускается в фоне (setsid nohup bash). Вывод скачивания и скрипта
    дописывается в PILOT_ONSTART_LOG на карте. COMFYUI_ARGS в команду не попадает: он приходит в окружении карты.
    Токенов и секретов в тексте нет. Приватный репозиторий не поддерживается: токен здесь не передаётся.
    Некорректные sha или repo вызывают ValueError до аренды.
    """
    if not isinstance(sha, str) or _PILOT_SHA_RE.fullmatch(sha) is None:
        raise ValueError("коммит пилота (SHA): нужны 40 символов 0-9 и a-f")
    if not isinstance(repo, str) or _PILOT_REPO_RE.fullmatch(repo) is None:
        raise ValueError("репозиторий пилота: нужен вид владелец/имя")
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{PILOT_START_PATH}"
    return (
        f"mkdir -p /opt/pilot && curl -fsSL --max-time 60 {url} -o /opt/pilot/pilot_start.sh"
        f" >> {PILOT_ONSTART_LOG} 2>&1"
        f" && setsid nohup bash /opt/pilot/pilot_start.sh >> {PILOT_ONSTART_LOG} 2>&1 </dev/null &"
    )


def cmd_run(args: argparse.Namespace) -> int:
    """Основной запуск генерации (этапы 4-9)."""
    # None = вход не задан, образ берётся из конфига (стоковый образ, SPEC 8.4, вариант A)
    docker_image = args.docker_image
    if _pilot_mode(args) and not (docker_image or "").strip():
        _err("Ошибка входных данных: пилот ComfyUI требует явного образа (--docker-image).")
        return EXIT_INPUT
    if docker_image is not None and not _pilot_mode(args):
        try:
            docker_image = _resolve_docker_image(docker_image)
        except ValueError as e:
            _err(f"Ошибка входных данных: {e}")
            return EXIT_INPUT
    # входы workflow (None = не задано) переопределяют config.default.yaml и проверяются так же
    overrides = {
        "limit_clips": args.limit_clips,
        "max_cards": args.max_cards,
        "budget_limit_usd": args.budget_limit,
        "min_balance_usd": args.min_balance_usd,
        "model_profile": args.model_profile,
        "preset": args.preset,
        "gpu_name": args.gpu_name,
        "min_price_per_hour": args.min_price_per_hour,
        "max_price_per_hour": args.max_price_per_hour,
        "min_reliability": args.min_reliability,
        "min_inet_mbps": args.min_inet_mbps,
        "min_inet_up_mbps": args.min_inet_up_mbps,
        "max_inet_price_per_tb": args.max_inet_price_per_tb,
        "docker_image": docker_image,
        "disk_gb": args.disk_gb,
        "silent_host_timeout_min": args.silent_host_timeout_min,
        # схема конфига принимает только целые 0 и 1 (не bool): флаг переводится в 1 или 0
        "verified": None if args.verified is None else int(args.verified),
        # режим аренды: None (не задан) не переопределяет config.default.yaml
        "rental_type": args.rental_type,
        # окно сбора цен, с: None (не задано) не переопределяет config.default.yaml
        "scan_sec": getattr(args, "scan_sec", None),
    }
    cfg, code = _load_cfg(args.config, overrides)
    if code is not None:
        return code

    i2v_mode = bool(getattr(args, "i2v_mode", False))
    photo_profile = getattr(args, "photo_profile", None) or None
    i2v_video_profile = None
    intro_minutes = 3.0
    intro_video_percent = 70.0
    after_intro_video_percent = 10.0
    total_video_percent = None
    after_half_video_percent = None
    min_anim_sec = 2.5
    if i2v_mode:
        try:
            (
                intro_minutes,
                intro_video_percent,
                after_intro_video_percent,
                total_video_percent,
                after_half_video_percent,
                min_anim_sec,
            ) = _validate_i2v_params(args)
        except GeminiInputError as e:
            _err(str(e))
            return EXIT_INPUT
        if photo_profile is None:
            _err("Ошибка входных данных: режим --i2v-mode требует --photo-profile.")
            return EXIT_INPUT
        i2v_video_profile = f"{photo_profile}_i2v"

    # семейство текстовой модели: --text-model, text_model профиля или default_text_model (ошибка входа = код 2)
    try:
        family_profile = i2v_video_profile if i2v_mode else (photo_profile or cfg.model_profile)
        family = resolve_text_family(cfg, getattr(args, "text_model", None), family_profile)
    except GeminiInputError as e:
        _err(str(e))
        return EXIT_INPUT

    segments, code = _load_srt(args.srt)
    if code is not None:
        return code
    if not os.path.isfile(args.missing):
        _err(f"Ошибка входных данных: файл missing не найден: {args.missing}")
        return EXIT_INPUT
    # постоянный список плохих машин (SPEC 3, 8.2): читается один раз, до любых трат
    try:
        excluded_machines = load_bad_hosts()
    except BadHostsError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    # профиль модели и пресет: до клиентов Vast/Gemini, поиска цен и аренды (одна проверка, см. docstring)
    input_code = _check_profile_and_preset(cfg.model_profile, cfg.preset)
    if input_code is not None:
        return input_code
    # видеопрофиль должен иметь тип video: фото задаются отдельно через --photo-profile
    try:
        video_type = load_profile_type(cfg.model_profile)
    except GeminiInputError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    if video_type != "video":
        _err(f"Ошибка входных данных: видеопрофиль «{cfg.model_profile}» имеет тип «{video_type}»; "
             f"фото задаются через --photo-profile.")
        return EXIT_INPUT
    if photo_profile is not None:
        input_code = _check_photo_profile(photo_profile)
        if input_code is not None:
            return input_code
    if i2v_mode:
        input_code = _check_profile_and_preset(i2v_video_profile, cfg.preset)
        if input_code is not None:
            return input_code
        try:
            i2v_type = load_profile_type(i2v_video_profile)
        except GeminiInputError as e:
            _err(f"Ошибка входных данных: {e}")
            return EXIT_INPUT
        if i2v_type != "video":
            _err(f"Ошибка входных данных: I2V-профиль «{i2v_video_profile}» имеет тип «{i2v_type}»; "
                 f"нужен профиль с type: video.")
            return EXIT_INPUT
    # segments: all в profile.yaml ниши (фото): ошибка значения — до любых трат и аренды карт
    try:
        segments_all = photo_profile is not None and _segments_mode(photo_profile) == "all"
    except GeminiInputError as e:
        _err(str(e))
        return EXIT_INPUT

    # текущий шаг подготовки: нужен, чтобы при ошибке назвать место, не раскрывая текст чужого исключения
    stage = "таймингов и промптов"
    try:
        timing = _build_timing(cfg, cfg.model_profile)
        # сырой ответ (диагностика, только при debug.dump_raw_responses в профиле): <артефакт>/raw; без fail_fast
        # каталог больше ни для чего не используется, поэтому прочие ниши не меняются
        raw_dir = str(Path(args.artifact_dir) / "raw") if getattr(args, "artifact_dir", "") else None
        # raw_dir — только при заданном --artifact-dir: без него вызов прежний, без лишнего именованного аргумента
        raw_kw = {"raw_dir": raw_dir} if raw_dir else {}
        segment_cues = _load_segment_cues(getattr(args, "cues", None), segments)
        cues_kw = {"segment_cues": segment_cues} if segment_cues is not None else {}
        prompt_cfg = _build_prompt_config(cfg.model_profile, cfg.gemini_batch_size, cfg.preset,
                                          **raw_kw, **cues_kw, **_srt_kwargs(cfg.model_profile, args.srt))
        photo_prompt_cfg = (_build_prompt_config(photo_profile, cfg.gemini_batch_size, cfg.preset,
                                                 **raw_kw, **cues_kw, **_srt_kwargs(photo_profile, args.srt))
                            if photo_profile is not None else None)
        i2v_video_cfg = None
        i2v_timing = None
        if i2v_mode:
            i2v_timing = _build_timing(cfg, i2v_video_profile)
            i2v_video_cfg = _build_prompt_config(
                i2v_video_profile, cfg.gemini_batch_size, cfg.preset,
                **raw_kw, **cues_kw, **_srt_kwargs(i2v_video_profile, args.srt))
        # пилот: ни Gemini, ни Release не нужны (клиенты не создаются)
        stage = "текстового транспорта"
        transport = None if _pilot_mode(args) else _make_transport(cfg, family)
        stage = "хранилища Release"
        store = None if _pilot_mode(args) else _make_release_store(args.repo)
        stage = "клиента Vast"
        vast = VastClient(debug_logs=bool(getattr(args, "debug_logs", False)))
    except VastError as e:
        _err(f"Ошибка запуска: {e}")
        return EXIT_INPUT if e.exit_code == EXIT_INPUT else EXIT_RUNTIME
    except Exception as e:  # noqa: BLE001
        exit_code = EXIT_INPUT if getattr(e, "exit_code", None) == EXIT_INPUT else EXIT_RUNTIME
        if hasattr(e, "exit_code"):
            # свои ошибки проекта: текст уже безопасен (у них есть exit_code)
            _err(f"Ошибка подготовки запуска: {e}")
        else:
            # чужое исключение: тип и место; текст не печатаем, он может содержать значения ключей (SPEC 0.1)
            _err(f"Ошибка подготовки запуска ({type(e).__name__}) на этапе «{stage}».")
        return exit_code

    offer_filter = OfferFilter(
        gpu_name=cfg.gpu_name or None,
        min_price=cfg.min_price_per_hour,
        max_price=cfg.max_price_per_hour,
        min_reliability=cfg.min_reliability,
        min_inet_mbps=cfg.min_inet_mbps,
        min_inet_up_mbps=cfg.min_inet_up_mbps,
        max_inet_price_per_tb=cfg.max_inet_price_per_tb,
        interruptible=cfg.interruptible,
        verified=cfg.verified,
        # диск предложения не меньше запрошенного (disk_gb входа); пилот этим фильтром не ограничивается
        min_disk_gb=0.0 if _pilot_mode(args) else float(cfg.disk_gb),
        # версия CUDA драйвера и скорость диска из конфига (ключи min_cuda_max, min_disk_bw_mbps)
        min_cuda_max=float(cfg.min_cuda_max),
        min_disk_bw_mbps=float(cfg.min_disk_bw_mbps),
        # страны, предложения из которых исключаются (ключ exclude_countries)
        exclude_countries=list(cfg.exclude_countries),
    )

    # превью: ошибка входа до аренды карт (тот же проверяющий код, что в check)
    code = _check_previews(args.prompts_count, args.prompts_file, photo_profile)
    if code is not None:
        return code

    stop = threading.Event()
    previous_handlers = _install_stop_handlers(stop)
    try:
        # предстартовая проверка Vast API и кредита: до поиска предложений и любого вызова Gemini
        code = _vast_preflight(vast, cfg.min_balance_usd)
        if code is not None:
            return code
        summary = run_generation(
            segments,
            args.missing,
            prompt_cfg,
            timing,
            store,
            vast,
            transport,
            args.prompts_path,
            max_cards=cfg.max_cards,
            # опрос задач карты каждую секунду; Vast и heartbeat остаются на 10 с (poll_interval по умолчанию)
            task_poll_interval_sec=1.0,
            photo_profile=photo_profile,
            photo_prompt_cfg=photo_prompt_cfg,
            # список клипов из всех сегментов SRT (segments: all в profile.yaml ниши); по умолчанию — missing.txt
            segments_all=segments_all,
            # превью из prompts.txt: «выкл» = не делаются
            prompts_file=args.prompts_file or None,
            prompts_count=args.prompts_count or previews.PREVIEW_COUNT_OFF,
            budget_limit_usd=cfg.budget_limit_usd,
            limit_clips=cfg.limit_clips,
            repo=args.repo,
            run_id=args.run_id,
            # номер сборки воркера (SPEC 8.4): проверяется оркестратором до трат; пилот его не использует
            worker_build=args.worker_build,
            profile=cfg.model_profile,
            release_tag=args.release_tag,
            offer_filter=offer_filter,
            # надбавка к ставке bid из конфига (bid_margin, как MARGIN в vast_stable_run.sh)
            bid_margin=cfg.bid_margin,
            excluded_machines=excluded_machines,
            docker_image=cfg.docker_image,
            disk_gb=cfg.disk_gb,
            silent_host_timeout_min=cfg.silent_host_timeout_min,
            job_deadline_min=cfg.job_deadline_min,
            worker_idle_timeout_min=cfg.worker_idle_timeout_min,
            # мониторинг весов и готовности (SPEC 8.2): пороги из конфига, без литералов в оркестраторе
            speed_check_at_pct=cfg.speed_check_at_pct,
            progress_step_pct=cfg.progress_step_pct,
            stall_timeout_min=cfg.stall_timeout_min,
            stage_max_min=cfg.stage_max_min,
            worker_ready_timeout_min=cfg.worker_ready_timeout_min,
            task_accept_timeout_min=cfg.task_accept_timeout_min,
            heartbeat_interval_sec=cfg.heartbeat_interval_sec,
            monitor_interval_sec=cfg.monitor_interval_sec,
            min_inet_mbps=cfg.min_inet_mbps,
            # логи карты через Vast при снятии без логов воркера (SPEC 8.4): из конфига
            vast_logs_attempts=cfg.vast_logs_attempts,
            vast_logs_pause_sec=cfg.vast_logs_pause_sec,
            # окно сбора цен перед первой арендой (SPEC 8.2): значения из конфига
            scan_sec=cfg.scan_sec,
            scan_step_sec=cfg.scan_step_sec,
            # лимит запросов аренды за запуск (9е-3, max_rent_tries из конфига)
            max_rent_tries=cfg.max_rent_tries,
            # фильтр стабильности (этап 9е-2, как PARSE_RANK в vast_stable_run.sh): порог и разброс из конфига
            stable_min_price=cfg.min_price_per_hour,
            stable_max_spread=cfg.stable_max_spread,
            # файл heartbeat для наблюдателя (этап 7, SPEC 8.3 а); по умолчанию не пишется
            heartbeat_path=getattr(args, "heartbeat_path", None),
            filename_template=cfg.filename_template,
            clip_name_width=cfg.clip_name_width,
            release_asset_limit=cfg.release_asset_limit,
            gemini_options=_gemini_options(cfg, family),
            log_level=getattr(args, "log_level", "INFO"),
            stop_event=stop,
            pilot=_pilot_mode(args),
            # пустая команда не передаётся дальше (None): onstart в payload не попадает
            pilot_start_cmd=(getattr(args, "pilot_start_cmd", "") or "").strip() or None,
            # артефакт запуска (SPEC 10.4): каталог задаёт workflow; пусто = не ведётся
            artifact_dir=(getattr(args, "artifact_dir", "") or None),
            srt_path=args.srt,
            **({
                "i2v_mode": True,
                "intro_seconds": intro_minutes * 60.0,
                "intro_video_percent": intro_video_percent,
                "after_intro_video_percent": after_intro_video_percent,
                "total_video_percent": total_video_percent,
                "after_half_video_percent": after_half_video_percent,
                "min_anim_sec": min_anim_sec,
                "i2v_video_cfg": i2v_video_cfg,
                "i2v_video_profile": i2v_video_profile,
                "i2v_timing": i2v_timing,
            } if i2v_mode else {}),
        )
    except ReleaseStartError as e:
        # служебный релиз или файл запуска не загружены: остановка до трат, код 2 (SPEC 9.1, E1)
        _err(f"Ошибка выдачи в релиз: {e}")
        return EXIT_INPUT
    except GeminiInputError as e:
        # ошибка входа из оркестратора (run_id, номер сборки): код 2, текст на русском, карт не арендовано
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    finally:
        _restore_handlers(previous_handlers)
        close = getattr(vast, "close", None)
        if callable(close):
            close()

    _print_summary(summary)
    return EXIT_OK if int(getattr(summary, "exit_code", EXIT_RUNTIME)) == EXIT_OK else EXIT_RUNTIME


# проверка списка карт Vast (fix 4): пустой или сбойный список — неизвестный результат, а не «карт нет»
LIST_RETRY_ATTEMPTS = 3          # попыток получить список экземпляров (всего, включая первую)
LIST_RETRY_PAUSE_SEC = 5.0       # пауза между попытками списка, сек
LIST_UNRELIABLE_LINE = ("Список карт Vast ненадёжен (пустой или с ошибкой): наличие карт не подтверждено, "
                        "уборка не завершена.")


def _list_instances_verified(client, *, sleep=None, empty_ok=False) -> Optional[list]:
    """Список экземпляров аккаунта с повтором: [] и ошибка считаются неизвестным результатом.

    Возвращает непустой список или None, если за LIST_RETRY_ATTEMPTS попыток список не получен.
    При empty_ok=True пустой список без единой ошибки возвращается как [] (его «карт нет»
    подтверждено); ошибка в любой попытке по-прежнему даёт None.
    Текст ошибки клиента здесь не печатается. Пауза задаётся параметром sleep (для тестов).
    """
    wait = time.sleep if sleep is None else sleep
    got_error = False
    for attempt in range(1, LIST_RETRY_ATTEMPTS + 1):
        try:
            rows = client.list_instances()
        except VastError:
            rows = []
            got_error = True
        if rows:
            return list(rows)
        if attempt < LIST_RETRY_ATTEMPTS:
            wait(LIST_RETRY_PAUSE_SEC)
    if empty_ok and not got_error:
        return []
    return None


def _check_cards_by_id(client, card_ids, out) -> tuple:
    """Проверка карт по ID из артефакта, когда список Vast ненадёжен (fix 4): GET по каждому ID.

    Найденная карта уничтожается. Печатаются только номер карты и результат проверки (без адресов и ключей).
    Возвращает (уничтожены, уже не было, не удалось).
    """
    destroyed: list[int] = []
    gone: list[int] = []
    failed: list[int] = []
    for iid in card_ids:
        try:
            inst = client.get_instance(iid)
        except VastInstanceNotFound:
            gone.append(iid)
            out(f"Карта {iid}: проверка по ID: не найдена.")
            continue
        except VastError:
            failed.append(iid)
            out(f"Карта {iid}: проверка по ID не удалась.")
            continue
        out(f"Карта {iid}: проверка по ID: найдена, статус {inst.actual_status}.")
        try:
            client.destroy_instance(iid)
            destroyed.append(iid)
        except VastError:
            failed.append(iid)
            out(f"Карта {iid}: ошибка уничтожения.")
    return destroyed, gone, failed


def read_card_ids(card_dir) -> list[int]:
    """ID экземпляров из meta.json карт артефакта запуска (cards/*/meta.json, пишет оркестратор при аренде).

    Читаются только номера экземпляров: адреса, ключи и токены из этих файлов не берутся.
    Битый файл или поле без целого положительного номера пропускается.
    """
    ids: list[int] = []
    for meta in sorted(Path(card_dir).glob("cards/*/meta.json")):
        try:
            value = json.loads(meta.read_text(encoding="utf-8")).get("instance_id")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            continue
        if value not in ids:
            ids.append(value)
    return ids


def cmd_kill_cards(args: argparse.Namespace) -> int:
    """Уничтожает все карты запуска по метке (SPEC 8.3 (в)).

    Основной путь: уничтожение по метке gen-<run_id>. Резерв (при --card-dir): карты из meta.json
    артефакта запуска, которые метка не нашла; их ID записал оркестратор сразу после аренды.
    Перед уничтожением список экземпляров проверяется (fix 4): пустой или сбойный список не считается
    «карт нет»; тогда карты проверяются по ID, а без ID или при сбое проверки выход с кодом 3.
    Код 3, если хотя бы одно уничтожение не прошло (по метке или по ID).
    """
    run_id = str(getattr(args, "run_id", "") or "").strip()
    label = args.label or (f"gen-{run_id}" if run_id else "")
    if not label:
        _err("Ошибка входных данных: не задана метка (--label) и номер запуска (--run-id).")
        return EXIT_INPUT
    card_dir = str(getattr(args, "card_dir", "") or "")

    errors: list[str] = []
    by_label: list[int] = []
    by_id: list[int] = []
    already_gone: list[int] = []
    failed_ids: list[int] = []
    card_ids: list[int] = []
    list_unreliable = False
    client = None
    try:
        # отладочный журнал Vast здесь не включается (по умолчанию выключен; флага у kill-cards нет)
        client = VastClient()
        if card_dir:
            card_ids = read_card_ids(card_dir)
        listed = _list_instances_verified(client)
        if listed is None:
            # список Vast ненадёжен: карты проверяются по ID из артефакта (fix 4, 5a)
            by_id, already_gone, failed_ids = _check_cards_by_id(client, card_ids, print)
            list_unreliable = (not card_ids) or bool(failed_ids)
            if list_unreliable:
                _err(LIST_UNRELIABLE_LINE)
        else:
            try:
                by_label = list(client.destroy_by_label(label))
            except VastError as e:
                # частичный результат (VastDestroyError) сохраняем: эти карты уже уничтожены
                by_label = list(getattr(e, "destroyed_ids", []) or [])
                errors.append(str(e))

            if card_dir:
                for inst_id in (i for i in card_ids if i not in by_label):
                    try:
                        client.get_instance(inst_id)
                    except VastInstanceNotFound:
                        already_gone.append(inst_id)
                        continue
                    except VastError:
                        failed_ids.append(inst_id)
                        continue
                    try:
                        client.destroy_instance(inst_id)
                        by_id.append(inst_id)
                    except VastError as e:
                        failed_ids.append(inst_id)
                        errors.append(str(e))

            if not by_label and not by_id:
                # метка ничего не нашла: печатаем, сколько карт вообще видно аккаунту (без адресов и ключей)
                tagged = sum(1 for i in listed if (i.label or "").startswith(CARD_LABEL_PREFIXES))
                print(f"Всего экземпляров в аккаунте: {len(listed)}; с метками gen-/pilot-: {tagged}.")
    except VastError as e:
        _err(f"Не удалось уничтожить карты: {e}")
        return EXIT_RUNTIME
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    total = len(by_label) + len(by_id)
    print(f"Уничтожено карт: {total} (метка {label}).")
    if card_dir:
        print(f"Резерв по ID из артефакта: записано карт {len(card_ids)}, уничтожено по ID {len(by_id)}, "
              f"уже не было {len(already_gone)}, не удалось {len(failed_ids)}.")
    if total:
        # токен воркера создаётся в процессе run и здесь неизвестен: логи карт не запрашиваются
        print("Логи карт в этой команде не выгружаются: токен воркера есть только у процесса run.")
    for text in errors:
        _err(f"Не удалось уничтожить карты: {text}")
    if errors or failed_ids or list_unreliable:
        return EXIT_RUNTIME
    return EXIT_OK


def finished_marker_path(heartbeat_path) -> Path:
    """Метка «запуск завершён»: файл рядом с файлом heartbeat (SPEC 8.3 а)."""
    hb = Path(heartbeat_path)
    return hb.with_name(hb.name + FINISHED_SUFFIX)


def _mark_run_finished(heartbeat_path) -> None:
    """Пишет метку конца запуска при любом исходе run. Ошибка записи не фатальна:
    тогда наблюдатель выйдет по тишине файла heartbeat."""
    try:
        marker = finished_marker_path(heartbeat_path)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("finished\n", encoding="utf-8")
    except OSError:
        _err("Не удалось записать метку конца запуска для наблюдателя heartbeat.")


def _read_heartbeat_utc(path: Path) -> Optional[datetime]:
    """Время записи heartbeat (UTC) или None: файла нет, он не читается или поле utc не разобрано.

    Содержимое файла не печатается: в нём адреса и номера карт.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return datetime.strptime(str(data["utc"]), HEARTBEAT_UTC_FORMAT).replace(tzinfo=timezone.utc)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _watch_kill(run_id: str) -> int:
    """Уборка для наблюдателя: та же логика, что у kill-cards, по метке gen-<run_id>.

    Возвращает EXIT_OK, если уничтожение прошло, иначе EXIT_RUNTIME (решение владельца 18.10.2026).
    """
    code = cmd_kill_cards(argparse.Namespace(label=None, run_id=run_id))
    if code != EXIT_OK:
        log.error("Наблюдатель: уничтожение карт запуска %s не удалось (код %d). "
                  "Проверьте Vast.ai и шаг уборки.", run_id, code)
        return EXIT_RUNTIME
    return EXIT_OK


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _silence_limit_sec(path: Path, max_silence_sec: int) -> int:
    """Порог тишины для текущего обхода (исправление P4).

    Состояния карт берутся из того же файла heartbeat (поле cards[].state, его пишет оркестратор).
    Если у карты «switching» или «booting», порог не меньше WATCH_LONG_STATE_SILENCE_SEC.
    Если есть карта в обычном состоянии, порог не меньше WATCH_NORMAL_SILENCE_SEC (исправление H2).
    Файл не читается или карт с состоянием нет: прежний порог. Содержимое файла не печатается.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cards = data.get("cards", []) if isinstance(data, dict) else []
    except (OSError, ValueError):
        return max_silence_sec
    if not isinstance(cards, list):
        return max_silence_sec
    if any(isinstance(c, dict) and c.get("state") in WATCH_LONG_STATES for c in cards):
        return max(max_silence_sec, WATCH_LONG_STATE_SILENCE_SEC)
    if any(isinstance(c, dict) and c.get("state") is not None for c in cards):  # исправление H2: обычное состояние
        return max(max_silence_sec, WATCH_NORMAL_SILENCE_SEC)
    return max_silence_sec


def watch_heartbeat(run_id: str, heartbeat: Path, *, max_silence_sec: int, check_every_sec: int,
                    first_limit_sec: int = WATCH_FIRST_HEARTBEAT_LIMIT_SEC,
                    kill=None, clock=time.monotonic, sleep=time.sleep,
                    utc_now=_utc_now) -> int:
    """Цикл наблюдателя (SPEC 8.3 а). Часы, сон и уборка передаются параметрами (для тестов).

    Порядок в каждом обходе:
      - есть метка конца запуска: выход с кодом 0, карты не трогаются;
      - файл heartbeat читается и свежий: ждём дальше;
      - файл heartbeat старше max_silence_sec или пропал после первой записи: уборка gen-<run_id>
        (одна на эпизод тишины, без повтора в следующих обходах); после уборки наблюдатель продолжает
        работать. Повторная уборка возможна только после свежего heartbeat и новой тишины (F3);
      - первого файла ещё нет: ждём не дольше first_limit_sec; по истечении выход с кодом 3,
        уборка не запускается (карт до первой записи нет).
    Выход по метке конца запуска: всегда код 0, в том числе после неудачной уборки (неудача видна строкой ERROR
    в журнале наблюдателя). Выход по первому-лимиту — код 3. Цикл не завершается после уборки; остановка процесса — шаг «Stop heartbeat observer».
    Ключ Vast, адреса и содержимое файла не печатаются.
    """
    run_kill = kill if kill is not None else _watch_kill
    marker = finished_marker_path(heartbeat)
    started = clock()
    seen = False
    # F3: уборка уже сделана на текущем эпизоде тишины. Сбрасывается только свежим heartbeat.
    stalled = False
    while True:
        if marker.exists():
            log.info("Метка конца запуска найдена: наблюдатель завершается, карты не трогаются.")
            return EXIT_OK
        beat = _read_heartbeat_utc(heartbeat)
        if beat is not None:
            seen = True
            silence = (utc_now() - beat).total_seconds()
            limit = _silence_limit_sec(heartbeat, max_silence_sec)  # исправление P4: для switching/booting порог длиннее
            if silence <= limit:
                if stalled:
                    stalled = False
                    log.info("heartbeat снова свежий: новая уборка возможна только после новой тишины.")
                log.info("heartbeat свежий: последняя запись %d с назад.", int(silence))
            elif not stalled:
                log.error("heartbeat не обновлялся %d с (порог %d с): уничтожаем карты запуска.",
                          int(silence), limit)
                run_kill(run_id)
                stalled = True
        elif seen:
            if not stalled:
                log.error("Файл heartbeat пропал или не читается: уничтожаем карты запуска.")
                run_kill(run_id)
                stalled = True
        else:
            waited = clock() - started
            if waited >= first_limit_sec:
                log.error("Файл heartbeat не появился за %d с: карты запуска не арендовались, "
                          "наблюдатель завершается с кодом 3.", first_limit_sec)
                return EXIT_RUNTIME
            log.info("Файла heartbeat ещё нет (ждём не дольше %d с): карты запуска не арендовались.",
                     first_limit_sec)
        sleep(check_every_sec)


def cmd_watch_heartbeat(args: argparse.Namespace) -> int:
    """Наблюдатель heartbeat (SPEC 8.3 а): фоновый процесс шага run в generate.yml.

    Коды выхода: 0 — метка конца запуска (неудачная уборка видна в журнале наблюдателя как ERROR); 3 — первый
    файл heartbeat не появился за WATCH_FIRST_HEARTBEAT_LIMIT_SEC; 2 — неверные аргументы.
    Уборка по тишине сама наблюдателя не завершает (F3).
    """
    if not args.run_id:
        _err("Ошибка входных данных: наблюдателю нужен номер запуска (--run-id).")
        return EXIT_INPUT
    if not args.heartbeat_path:
        _err("Ошибка входных данных: наблюдателю нужен путь файла heartbeat (--heartbeat-path).")
        return EXIT_INPUT
    if args.max_silence_sec <= 0 or args.check_every_sec <= 0:
        _err("Ошибка входных данных: пороги наблюдателя должны быть больше нуля.")
        return EXIT_INPUT

    log.info("Наблюдатель heartbeat запущен: запуск %s, порог тишины %d с, проверка каждые %d с.",
             args.run_id, args.max_silence_sec, args.check_every_sec)
    return watch_heartbeat(args.run_id, Path(args.heartbeat_path),
                           max_silence_sec=args.max_silence_sec,
                           check_every_sec=args.check_every_sec)


# ---------------------------------------------------------------- уборка по расписанию (SPEC 8.3 г)

def parse_card_label(label: Optional[str]) -> Optional[str]:
    """Номер запуска из метки карты: gen-<номер>, testwf-<номер> или pilot-<что угодно>. None, если метка не разобрана."""
    text = label or ""
    m = GEN_LABEL_RE.fullmatch(text) or TESTWF_LABEL_RE.fullmatch(text) or PILOT_LABEL_RE.fullmatch(text)
    return m.group(1) if m else None


def classify_run_status(status: Optional[str]) -> str:
    """'finished' (completed или missing), 'active' (идёт или в очереди) или 'unknown' (статус не прочитан).

    missing (запуска нет, HTTP 404) считается завершённым: карта уничтожается независимо от возраста.
    """
    if status in ("completed", "missing"):
        return "finished"
    if status in ACTIVE_RUN_STATUSES:
        return "active"
    return "unknown"


def card_age_sec(inst, now: float) -> Optional[float]:
    """Возраст карты, сек, по полю start_date ответа Vast; None, если поля нет или оно не читается."""
    try:
        start = float(inst.raw.get("start_date"))
    except (AttributeError, TypeError, ValueError):
        return None
    return max(0.0, now - start)


def decide_card(label: Optional[str], run_status: Optional[str],
                age_sec: Optional[float]) -> tuple[bool, str]:
    """Решение по карте: (уничтожить, причина). Чистая функция, без обращения к сети (SPEC 8.3 г).

    Порядок: метка не разобрана -> уничтожить; запуск завершён -> уничтожить;
    возраст больше MAX_AGE_SEC -> уничтожить; запуск идёт -> оставить;
    статус не прочитан -> оставить до следующей проверки.
    """
    run_id = parse_card_label(label)
    if run_id is None:
        return True, "метка не разобрана"
    if run_status == "missing":
        return True, f"запуск {run_id} не найден (считается завершённым)"
    state = classify_run_status(run_status)
    if state == "finished":
        return True, f"запуск {run_id} завершён"
    if age_sec is not None and age_sec > MAX_AGE_SEC:
        return True, f"карта старше {MAX_AGE_SEC // 3600} ч (предел по возрасту)"
    if state == "active":
        return False, f"запуск {run_id} ещё выполняется"
    return False, f"статус запуска {run_id} не прочитан"


def gh_run_status(repo: str, run_id: str, runner=None) -> Optional[str]:
    """Статус запуска GitHub Actions через gh.

    Возвращает статус из ответа gh, 'missing' (запуска нет: в ошибке gh есть «HTTP 404» или «not found»)
    или None (статус не прочитан: другая ошибка gh, таймаут, нет поля).

    gh запускается через GhCommandRunner (core/release_adapter.py): окружение только PATH, HOME, GH_TOKEN.
    Текст ошибок gh не печатается; для решения используется только признак 404 / not found.
    """
    call = runner if runner is not None else GhCommandRunner(timeout=GH_STATUS_TIMEOUT_SEC)
    try:
        data = json.loads(call(["run", "view", run_id, "--repo", repo, "--json", "status,conclusion"]))
    except GeminiRuntimeError as exc:
        # Признак отсутствующего запуска ищется в тексте stderr gh (GhCommandRunner кладёт его в сообщение).
        # Зависим только от строк «HTTP 404» и «not found» (без учёта регистра). Если gh напишет для
        # несуществующего запуска что-то другое, результат будет «неизвестно», карта останется до 6 часов:
        # это безопасная сторона, карта не уничтожается по ошибочному признаку.
        text = str(exc).lower()
        if "http 404" in text or "not found" in text:
            return "missing"
        return None
    except (GeminiInputError, ValueError, AttributeError):
        return None
    status = data.get("status") if isinstance(data, dict) else None
    return status if isinstance(status, str) else None


@dataclass
class CleanupResult:
    kept: int = 0
    destroyed: int = 0
    failed: int = 0
    unclassified: int = 0
    unreliable: bool = False  # список Vast пуст или сбойный и карты не подтверждены (fix 4)

    @property
    def exit_code(self) -> int:
        """0, если все уничтожения прошли или уничтожать нечего; 3 при неудаче, карте без номера или ненадёжном списке."""
        return EXIT_RUNTIME if (self.failed or self.unclassified or self.unreliable) else EXIT_OK

    def summary_lines(self) -> list[str]:
        return [
            "## Уборка карт Vast",
            f"- Оставлено (запуск идёт или статус не прочитан): {self.kept}",
            f"- Уничтожено карт: {self.destroyed}",
            f"- Ошибок уничтожения: {self.failed}",
            f"- Карт без номера, не обработано: {self.unclassified}",
        ]


def cleanup_cards(client, *, run_status_fn: Callable[[str], Optional[str]], now: float,
                  out: Callable[[str], None] = print, card_ids: tuple = (), sleep=None) -> CleanupResult:
    """Уборка карт с метками gen-* и pilot-* (SPEC 8.3 г). Остальные карты аккаунта не трогаются.

    run_status_fn(run_id) возвращает статус запуска или None. Решение по каждой карте печатается
    с номером карты (не адресом) и причиной. Пустой или сбойный список Vast (fix 4) не считается
    «карт нет»: повтор списка, затем проверка по card_ids (GET по ID); без ID или при сбое — код 3.
    """
    result = CleanupResult()
    # Пустой список без единой ошибки и без ID карт из артефакта — «карт нет», код 0.
    # Если ID есть, пустой список по-прежнему ненадёжен: проверка по ID и код 3 (как раньше).
    listed = _list_instances_verified(client, sleep=sleep, empty_ok=not card_ids)
    if listed is None:
        if not card_ids:
            out(LIST_UNRELIABLE_LINE)
            result.unreliable = True
            return result
        destroyed, _gone, failed = _check_cards_by_id(client, card_ids, out)
        result.destroyed += len(destroyed)
        result.failed += len(failed)
        if failed:
            out(LIST_UNRELIABLE_LINE)
            result.unreliable = True
        return result
    cards = [i for i in listed if (i.label or "").startswith(CARD_LABEL_PREFIXES)]
    if not cards:
        out("Карт с метками gen-* и pilot-* нет — убирать нечего.")
    for inst in cards:
        iid = inst.instance_id
        if not iid:
            result.unclassified += 1
            out("Карта без номера в ответе Vast: уничтожить нельзя, пропущена.")
            continue
        run_id = parse_card_label(inst.label)
        run_status = run_status_fn(run_id) if run_id is not None else None
        destroy, reason = decide_card(inst.label, run_status, card_age_sec(inst, now))
        if not destroy:
            result.kept += 1
            out(f"Карта {iid}: оставлена, {reason}.")
            continue
        out(f"Карта {iid}: уничтожается, {reason}.")
        try:
            client.destroy_instance(iid)
            result.destroyed += 1
        except VastError as exc:
            result.failed += 1
            out(f"Карта {iid}: ошибка уничтожения ({type(exc).__name__}).")
    return result


def cmd_cleanup_vast(args: argparse.Namespace) -> int:
    """Уборка забытых карт (SPEC 8.3 г): вызывается из cleanup_vast.yml по расписанию и вручную."""
    if not args.repo:
        _err("Ошибка входных данных: не задан репозиторий (--repo).")
        return EXIT_INPUT
    client = None
    try:
        client = VastClient()
        result = cleanup_cards(
            client,
            run_status_fn=lambda rid: gh_run_status(args.repo, rid),
            now=time.time(),
        )
    except VastError as e:
        _err(f"Ошибка клиента Vast: {e}")
        return EXIT_INPUT if e.exit_code == EXIT_INPUT else EXIT_RUNTIME
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    lines = result.summary_lines()
    print("\n".join(lines))
    if args.summary_file:
        try:
            with open(args.summary_file, "a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        except OSError:
            _err("Не удалось записать итоги уборки в файл сводки.")
    return result.exit_code



def cmd_finalize_release(args: argparse.Namespace) -> int:
    """Доводит выдачу до конца: prompts.json, отчёты и generated_links.txt в ФИНАЛ · ГЕНЕРАЦИЯ.

    Тот же финал, что у запуска (final-gen-<hash16>, стадия 6): хэш берётся из --srt.
    Финал не создаётся заново, если он уже есть (ReleaseUploader.prepare() его продолжает).
    Безопасна при повторном запуске: если финала ещё нет, завершается с кодом 0.
    """
    cfg, code = _load_cfg(args.config, {"model_profile": args.model_profile})
    if code is not None:
        return code

    segments, code = _load_srt(args.srt)
    if code is not None:
        return code

    try:
        tag = final_tag("gen", srt_hash(segments))
        store = _make_release_store(args.repo)
        if not store.find_releases(tag):
            print(f"Релиз {tag} ещё не создан: финализировать нечего.")
            return EXIT_OK

        uploader = ReleaseUploader(store, segments, cfg.model_profile,
                                   release_asset_limit=cfg.release_asset_limit,
                                   filename_template=cfg.filename_template,
                                   repo=args.repo)
        uploader.prepare()
        clips = len(uploader.done)

        optimized_srt_path = (
            args.srt
            if os.path.basename(str(args.srt)) == OPTIMIZED_SRT_FILENAME and os.path.isfile(args.srt)
            else None
        )
        with tempfile.TemporaryDirectory() as tmp:
            pub = RunPublisher(uploader, args.repo, tmp)
            pub.finish(prompts_path=args.prompts_path, optimized_srt_path=optimized_srt_path)
    except Exception as e:  # noqa: BLE001
        # текст берём только у своих ошибок проекта (у них есть exit_code); иначе только тип
        if hasattr(e, "exit_code"):
            _err(f"Не удалось завершить выдачу клипов: {e}")
        else:
            _err(f"Не удалось завершить выдачу клипов ({type(e).__name__}).")
        return EXIT_RUNTIME

    prompts_uploaded = PROMPTS_FILENAME in pub.uploaded
    links_uploaded = LINKS_FILENAME in pub.uploaded
    optimized_srt_uploaded = OPTIMIZED_SRT_FILENAME in pub.uploaded
    if not os.path.isfile(args.prompts_path):
        print(f"Файл промптов не найден ({args.prompts_path}): он не загружен.")
    print("Выдача клипов завершена.")
    print(f"  релиз: {tag}")
    print(f"  клипов в частях: {clips}")
    print(f"  prompts.json загружен: {'да' if prompts_uploaded else 'нет'}")
    print(f"  generated_links.txt загружен: {'да' if links_uploaded else 'нет'}")
    if optimized_srt_path is not None:
        print(f"  {OPTIMIZED_SRT_FILENAME} загружен: {'да' if optimized_srt_uploaded else 'нет'}")
    for name in pub.failures:
        _err(f"Не удалось загрузить {name}.")
    return EXIT_RUNTIME if pub.failures else EXIT_OK


# --- проверка промптов (workflow verify_prompts) -----------------------------
# Подготовка промптов как в cmd_run, но без Vast, релиза и воркера: тот же build_prompts,
# то же распределение (plan_split), те же профили и тайминг (_build_timing, _build_prompt_config).

VERIFY_REWORK_RE = re.compile(r"Prompt for segment_index (\d+):")


class _ReworkCounter:
    """Прозрачная обёртка транспорта: запоминает номера, которые переписывал шаг 6 (find_problems).

    Повтор шага 6 отправляется с текстом «Prompt for segment_index N: ...». Обёртка только читает
    запрос; ответ и поведение конвейера не меняются.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.rework_nums: set = set()

    @property
    def provider(self) -> str:
        # провайдер читается у внутреннего транспорта; без атрибута — gemini, как в gemini_orchestrator
        return getattr(self._inner, "provider", "gemini")

    def __getattr__(self, name):
        # прочие атрибуты (active_model и т.п.) берём у внутреннего транспорта; _inner задан в __init__
        if name == "_inner" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._inner, name)

    def generate_json(self, model, system, user, schema, reasoning_effort=None) -> str:
        # в пакете исправления строк «Prompt for segment_index N:» несколько: учитываются все номера
        for m in VERIFY_REWORK_RE.finditer(user or ""):
            self.rework_nums.add(int(m.group(1)))
        if reasoning_effort is None:
            # без параметра вызов такой же, как раньше
            return self._inner.generate_json(model, system, user, schema)
        # reasoning_effort уходит внутреннему транспорту только если он его объявляет (Gemini не объявляет)
        import inspect  # локально: модуль нужен только здесь
        try:
            accepts = "reasoning_effort" in inspect.signature(self._inner.generate_json).parameters
        except (TypeError, ValueError):
            accepts = False
        if accepts:
            return self._inner.generate_json(model, system, user, schema, reasoning_effort=reasoning_effort)
        if not getattr(self, "_reasoning_warned", False):
            self._reasoning_warned = True  # предупреждение один раз на обёртку
            log.warning("Транспорт не принимает reasoning_effort: запрос идёт с настройками по умолчанию.")
        return self._inner.generate_json(model, system, user, schema)


@dataclass
class PreparedPrompts:
    state: dict            # содержимое prompts.json после генерации
    missing: list          # номера, которые проверялись (после лимита), по возрастанию
    video_nums: list
    photo_nums: list
    ready_video: int
    ready_photo: int
    rework_video: int
    rework_photo: int
    failures: list         # (номер, тип, причина) для промптов, которые не готовы
    problems: list         # строки о нарушениях; при любой строке job завершается с кодом 1
    report_md: str         # отчёт на русском для report.md и сводки


def _failure_reason(num: int, entry, errors: list) -> str:
    if isinstance(entry, dict) and entry.get("error"):
        return str(entry["error"])
    for text in errors:
        if f"Сегмент {num}:" in text:
            return text
    if not isinstance(entry, dict):
        return "нет записи в prompts.json"
    if not str(entry.get("prompt", "")).strip():
        return "промпт пуст"
    return f"статус «{entry.get('status')}»"


def _type_counts(label: str, nums: list, prompts: dict, expected_frames: dict, photo: bool,
                 relaxed=frozenset(), max_characters=None, rules=None) -> tuple:
    """Для одного вида: готовые, нарушения слов и маркеров, нарушения содержания кадра, нарушения num_frames, не готовые."""
    from Generate.core.prompt_check import (CONTENT_CODES, PROBLEM_DANGLING_TEXT, PROBLEM_FORBIDDEN_SHOT_TYPE,
                                            PROBLEM_LEFTOVER_MARKER, find_problems, problem_code, problem_ru)
    from Generate.core.prompt_pipeline import PHOTO_NUM_FRAMES, _prompt_ready

    ready = forbidden = leftover = content = frames_bad = 0
    not_ready: list = []
    problems: list = []
    media = "image" if photo else "video"
    for n in nums:
        entry = prompts.get(str(n))
        if not _prompt_ready(entry):
            not_ready.append(n)
            continue
        ready += 1
        for p in find_problems(entry["prompt"], media, relaxed, max_characters, rules):
            code = problem_code(p)
            if code == PROBLEM_FORBIDDEN_SHOT_TYPE:
                forbidden += 1
                problems.append(f"{label} клип {n}: {problem_ru(p)}")
            elif code == PROBLEM_LEFTOVER_MARKER:
                leftover += 1
                problems.append(f"{label} клип {n}: {problem_ru(p)}")
            elif code in CONTENT_CODES:
                content += 1
                problems.append(f"{label} клип {n}: {problem_ru(p)}")
            elif code == PROBLEM_DANGLING_TEXT:
                # незаконченный текст в кадре: отдельная строка отчёта (только при dangling_text_check)
                fragment = p.partition(": ")[2]
                problems.append(f"Незаконченный текст в кадре: {label} клип {n}, фрагмент «{fragment}»")
        want = PHOTO_NUM_FRAMES if photo else expected_frames.get(n)
        if entry.get("num_frames") != want:
            frames_bad += 1
            problems.append(f"{label} клип {n}: num_frames {entry.get('num_frames')!r}, по правилу {want!r}")
    return ready, forbidden, leftover, content, frames_bad, not_ready, problems


def _review_reasons(prompts: dict, nums) -> dict:
    """Причины отправки на проверку: {причина: [номера клипов]} по полю error записей клипов nums.

    error делится по «; »: каждая причина считается один раз на клип. Пустой error — «причина не указана».
    Записи, которые не словари, пропускаются. Номера по возрастанию, причины по убыванию числа клипов.
    """
    found: dict = {}
    for n in sorted(set(nums)):
        entry = prompts.get(str(n)) if isinstance(prompts, dict) else None
        if not isinstance(entry, dict):
            continue
        parts = [x.strip() for x in str(entry.get("error") or "").split("; ")]
        reasons = [x for x in dict.fromkeys(parts) if x] or ["причина не указана"]
        for reason in reasons:
            found.setdefault(reason, []).append(n)
    return dict(sorted(found.items(), key=lambda item: (-len(item[1]), item[0])))


def _verify_report(prep_args: dict, counts: dict, failures: list) -> str:
    v, ph = counts["video"], counts["photo"]
    if prep_args.get("i2v_mode"):
        tot = prep_args.get("total_video_percent")
        ah = prep_args.get("after_half_video_percent")
        if tot is not None or ah is not None:
            parts = [f"вступление {prep_args['intro_minutes']:g} мин: {prep_args['intro_video_percent']:g}%"]
            if tot is not None:
                parts.append(f"всего {tot:g}%")
            if ah is not None:
                parts.append(f"после середины {ah:g}%")
            parts.append(f"порог {prep_args['min_anim_sec']:g} с")
            i2v_line = [f"- Режим I2V: включён ({', '.join(parts)})"]
        else:
            i2v_line = [
                f"- Режим I2V: включён (вступление {prep_args['intro_minutes']:g} мин: "
                f"{prep_args['intro_video_percent']:g}%, далее {prep_args['after_intro_video_percent']:g}%, "
                f"порог {prep_args['min_anim_sec']:g} с)"
            ]
    else:
        i2v_line = []
    lines = [
        "## Проверка Gemini: отчёт",
        "",
        f"- Видео-профиль: {prep_args['video_profile'] if prep_args['video_model'] != 'none' else 'выключен'}",
        f"- Фото-профиль: {prep_args['photo_profile'] or 'выключен'}",
        *i2v_line,
        f"- Проверено сегментов: {len(prep_args['missing'])}",
        f"- Видео-сегментов: {len(counts['video_nums'])}, фото-сегментов: {len(counts['photo_nums'])}",
        f"- Готово промптов: видео {v['ready']}, фото {ph['ready']}",
        f"- Переписано проверкой (запрещённые типы кадра и маркеры): видео {v['rework']}, фото {ph['rework']}",
        f"- Не готово промптов: {len(failures)}",
        f"- На проверку (флаг needs_review, текст не прошёл проверку или исправления кончились): "
        f"видео {len(v['flagged'])}, фото {len(ph['flagged'])}"
        + (f"; видео клипы: {v['flagged']}" if v["flagged"] else "")
        + (f"; фото клипы: {ph['flagged']}" if ph["flagged"] else ""),
        "",
        "### Проверка запрещённых слов и маркеров",
        f"- Видео: запрещённых типов кадра {v['forbidden']}, незаполненных маркеров {v['leftover']}",
        f"- Фото: запрещённых типов кадра {ph['forbidden']}, незаполненных маркеров {ph['leftover']}",
        "",
        "### Проверка содержания кадра (дети, толпа, мелкие предметы, речь, руки у огня, битвы, оружие, лица, внешность)",
        f"- Видео: нарушений содержания {v['content']}",
        f"- Фото: нарушений содержания {ph['content']}",
        "",
        "### Проверка num_frames",
        f"- Видео: несовпадений с правилом кадров профиля {v['frames_bad']}",
        f"- Фото: несовпадений с num_frames = {ph['frames_rule']}: {ph['frames_bad']}",
    ]
    if "review_reasons" in counts:
        # причины из prompts.json (error): без них отчёт не показывает, почему клипы на проверке
        lines += ["", "### Причины отправки на проверку (needs_review)"]
        reasons = counts["review_reasons"]
        if not reasons:
            lines.append("- клипов на проверке нет")
        for reason, nums in reasons.items():
            lines.append(f"- {reason}: клипов {len(nums)}, номера: {', '.join(str(n) for n in nums)}")
    if failures:
        lines += ["", "### Не готовые промпты", "", "| Клип | Тип | Причина |", "|---|---|---|"]
        lines += [f"| {n} | {kind} | {reason} |" for n, kind, reason in failures]
    return "\n".join(lines) + "\n"


def limit_by_type(video_nums, photo_nums, limit) -> list:
    """Лимит проверки по типам: ceil(limit/2) видео и floor(limit/2) фото, каждый вид по порядку номеров.

    limit <= 0 = все номера. Если одного из видов нет, берутся первые limit номеров другого вида.
    Результат объединяется по порядку номеров (в SRT номера идут по времени).
    """
    video = sorted(video_nums)
    photo = sorted(photo_nums)
    if limit <= 0:
        return sorted(video + photo)
    if not photo:
        return video[:limit]
    if not video:
        return photo[:limit]
    return sorted(video[: math.ceil(limit / 2)] + photo[: limit // 2])


def _log_text_cards_count(nums, prompts, refs_enabled: bool) -> None:
    """Считает клипы с текстовой карточкой (ref_2) среди номеров nums и пишет строку в журнал.

    Норма: не больше 1 на 5 клипов (округление вверх), то есть 5 на 25. Превышение даёт предупреждение.
    Только журнал: на ход прогона счёт не влияет; сбой разбора записи не должен ронять проверку.
    refs_enabled False (профиль без референсов): ничего не пишется, ref_2 не считается.
    """
    if not refs_enabled:
        return
    total = len(nums)
    if total == 0:
        return
    count = 0
    for n in nums:
        entry = prompts.get(str(n)) if isinstance(prompts, dict) else None
        extra = entry.get("extra") if isinstance(entry, dict) else None
        refs = extra.get("refs") if isinstance(extra, dict) else None
        if isinstance(refs, (list, tuple)) and 2 in refs:
            count += 1
    limit = math.ceil(total / 5)
    line = (f"Текстовые карточки (ref_2): {count} из {total} клипов, "
            f"норма не больше {limit} на {total} клипов.")
    if count > limit:
        log.warning("Предупреждение. %s Текстовых карточек больше нормы.", line)
    else:
        log.info(line)


def _i2v_video_prompts_view(prompts: dict, video_nums: list) -> dict:
    """Проекция I2V-полей записи prompts.json (video_*) на стандартные ключи проверки."""
    view: dict = {}
    for n in video_nums:
        entry = prompts.get(str(n))
        if not isinstance(entry, dict):
            continue
        view[str(n)] = {
            "status": entry.get("video_status"),
            "prompt": entry.get("video_prompt", ""),
            "num_frames": entry.get("video_num_frames"),
            "needs_review": bool(entry.get("video_needs_review")),
            "error": entry.get("video_error", ""),
        }
    return view


def _merge_review_reasons(photo_prompts: dict, flag_photo: list,
                          video_prompts: dict, flag_video: list) -> dict:
    """Объединяет причины отправки на проверку (фото и видео) без дублей номеров."""
    merged: dict = {}
    for reason, nums in _review_reasons(photo_prompts, flag_photo).items():
        merged[reason] = list(nums)
    for reason, nums in _review_reasons(video_prompts, flag_video).items():
        merged[reason] = sorted(set(merged.get(reason, [])) | set(nums))
    return dict(sorted(merged.items(), key=lambda item: (-len(item[1]), item[0])))


def prepare_prompts_only(args: argparse.Namespace) -> PreparedPrompts:
    """Подготовка промптов как у cmd_run до поиска карт: профили, пресет, распределение, промпты, проверка.

    Не создаёт клиентов Vast и релиза, не арендует карты. Входы (args):
      srt, missing, prompts_path, artifact_dir (пусто = распределение только в журнале),
      video_model (ltx25 или none; none = видео выключено), video_profile (профиль видео для cfg),
      photo_profile (None = фото выключено), video_percent, intro_seconds, limit_clips, preset,
      i2v_mode, intro_minutes, intro_video_percent, after_intro_video_percent, min_anim_sec.
    Бросает GeminiInputError с текстом на русском при неверном входе.
    """
    from Generate.core import orchestrator as orch_mod
    from Generate.core import prompt_pipeline as pp
    from Generate.core.prompt_pipeline import PHOTO_NUM_FRAMES
    from Generate.core.timing import compute_timings

    i2v_mode = bool(getattr(args, "i2v_mode", False))
    video_model = args.video_model
    photo_profile = args.photo_profile or None
    fail_fast = bool(getattr(args, "fail_fast", False))
    raw_dir = str(Path(args.artifact_dir) / "raw") if args.artifact_dir else None

    if i2v_mode:
        if photo_profile is None:
            raise GeminiInputError("Ошибка входных данных: режим --i2v-mode требует --photo-profile.")
        (
            intro_minutes,
            intro_video_percent,
            after_intro_video_percent,
            total_video_percent,
            after_half_video_percent,
            min_anim_sec,
        ) = _validate_i2v_params(args)
        video_profile = f"{photo_profile}_i2v"
        if _check_photo_profile(photo_profile) is not None:
            raise GeminiInputError("Ошибка входных данных: профиль фото не прошёл проверку (см. сообщение выше).")
        if _check_profile_and_preset(video_profile, args.preset) is not None:
            raise GeminiInputError("Ошибка входных данных: I2V-профиль или пресет не прошли проверку (см. сообщение выше).")
        if load_profile_type(video_profile) != "video":
            raise GeminiInputError(f"Ошибка входных данных: I2V-профиль «{video_profile}» не имеет типа video.")

        cfg, code = _load_cfg(None, {"limit_clips": args.limit_clips, "model_profile": video_profile,
                                     "preset": args.preset})
        if code is not None:
            raise GeminiInputError("Ошибка входных данных: конфигурация не загружена (см. сообщение выше).")
        segments = parse_srt(args.srt)
        segments_all = _segments_mode(photo_profile) == "all"
        missing = list(orch_mod.wanted_segment_numbers(segments, args.missing, segments_all))
        if not missing:
            raise GeminiInputError("нет клипов для проверки: в missing нет номеров.")
        if cfg.limit_clips > 0:
            missing = missing[: cfg.limit_clips]

        timing = _build_timing(cfg, video_profile)
        segment_cues = _load_segment_cues(getattr(args, "cues", None), segments)
        cues_kw = {"segment_cues": segment_cues} if segment_cues is not None else {}
        video_cfg = _build_prompt_config(video_profile, cfg.gemini_batch_size, cfg.preset,
                                          fail_fast=fail_fast, raw_dir=raw_dir,
                                          **cues_kw, **_srt_kwargs(video_profile, args.srt))
        photo_cfg = _build_prompt_config(photo_profile, cfg.gemini_batch_size, cfg.preset,
                                          fail_fast=fail_fast, raw_dir=raw_dir,
                                          **cues_kw, **_srt_kwargs(photo_profile, args.srt))
        family = resolve_text_family(cfg, getattr(args, "text_model", None), video_profile)
        counting = _ReworkCounter(_make_transport(cfg, family))
        gemini_options = _gemini_options(cfg, family)
        dist_path = Path(args.artifact_dir) / orch_mod.DISTRIBUTION_FILENAME if args.artifact_dir else None

        run = pp.build_i2v_prompts(
            missing,
            segments=segments,
            photo_cfg=photo_cfg,
            photo_profile=photo_profile,
            video_cfg=video_cfg,
            video_profile=video_profile,
            timing=timing,
            transport=counting,
            gemini_options=gemini_options,
            prompts_path=args.prompts_path,
            distribution_path=dist_path,
            intro_seconds=intro_minutes * 60.0,
            intro_video_percent=intro_video_percent,
            after_intro_video_percent=after_intro_video_percent,
            total_video_percent=total_video_percent,
            after_half_video_percent=after_half_video_percent,
            min_anim_sec=min_anim_sec,
            score_workers=orch_mod._value_workers(counting, gemini_options),
            **cues_kw,
        )
        expected_frames = {}
        if timing is not None:
            try:
                expected_frames = {t.num: t.num_frames for t in compute_timings(
                    segments, timing.fps, timing.frame_rule, timing.clip_min_sec, timing.clip_max_sec,
                    timing.gpu_max_sec, timing.tail_pad_sec)}
            except ValueError as e:
                raise GeminiInputError(f"Ошибка параметров тайминга: {e}") from None

        prompts = run.state.get("prompts", {})
        refs_on = profile_refs_enabled(video_profile) or profile_refs_enabled(photo_profile)
        _log_text_cards_count(missing, prompts, refs_on)
        photo_list = list(missing)
        video_nums = [n for n in missing if isinstance(prompts.get(str(n)), dict) and prompts[str(n)].get("i2v") is True]
        video_prompts = _i2v_video_prompts_view(prompts, video_nums)

        keys = ("ready", "forbidden", "leftover", "content", "frames_bad", "not_ready", "problems")
        v = dict(zip(keys, _type_counts("видео", video_nums, video_prompts, expected_frames, photo=False,
                                        relaxed=video_cfg.relaxed_rules,
                                        max_characters=getattr(video_cfg, "max_characters", None),
                                        rules=getattr(video_cfg, "rules", None))))
        p = dict(zip(keys, _type_counts("фото", photo_list, prompts, expected_frames, photo=True,
                                        relaxed=photo_cfg.relaxed_rules,
                                        max_characters=getattr(photo_cfg, "max_characters", None),
                                        rules=getattr(photo_cfg, "rules", None))))
        failures = ([(n, "видео", _failure_reason(n, video_prompts.get(str(n)), run.errors)) for n in v["not_ready"]]
                    + [(n, "фото", _failure_reason(n, prompts.get(str(n)), run.errors)) for n in p["not_ready"]])
        failures.sort(key=lambda row: row[0])
        rework_video = len(counting.rework_nums & set(video_nums))
        rework_photo = len(counting.rework_nums & set(photo_list))
        flag_video = [n for n in video_nums if (video_prompts.get(str(n)) or {}).get("needs_review")]
        flag_photo = [n for n in photo_list if (prompts.get(str(n)) or {}).get("needs_review")]
        counts = {
            "video_nums": video_nums, "photo_nums": photo_list,
            "video": {"ready": v["ready"], "forbidden": v["forbidden"], "leftover": v["leftover"],
                      "content": v["content"], "frames_bad": v["frames_bad"], "rework": rework_video,
                      "flagged": flag_video},
            "photo": {"ready": p["ready"], "forbidden": p["forbidden"], "leftover": p["leftover"],
                      "content": p["content"], "frames_bad": p["frames_bad"], "rework": rework_photo,
                      "frames_rule": PHOTO_NUM_FRAMES, "flagged": flag_photo},
            "review_reasons": _merge_review_reasons(prompts, flag_photo, video_prompts, flag_video),
        }
        prep_args = {
            "video_model": video_profile, "video_profile": video_profile,
            "photo_profile": photo_profile, "missing": missing,
            "i2v_mode": True, "intro_minutes": intro_minutes,
            "intro_video_percent": intro_video_percent,
            "after_intro_video_percent": after_intro_video_percent,
            "total_video_percent": total_video_percent,
            "after_half_video_percent": after_half_video_percent,
            "min_anim_sec": min_anim_sec,
        }
        problems = (v["problems"] + p["problems"] + [f"клип {n}: промпт не готов" for n, _, _ in failures]
                    + [f"видео клип {n}: на проверку" for n in flag_video]
                    + [f"фото клип {n}: на проверку" for n in flag_photo])
        report = _verify_report(prep_args, counts, failures)
        return PreparedPrompts(
            state=run.state, missing=missing, video_nums=video_nums, photo_nums=photo_list,
            ready_video=v["ready"], ready_photo=p["ready"], rework_video=rework_video, rework_photo=rework_photo,
            failures=failures, problems=problems, report_md=report)

    if video_model == "none" and photo_profile is None:
        raise GeminiInputError("Ошибка входных данных: видео и фото выключены, проверять нечего.")
    if _check_profile_and_preset(args.video_profile, args.preset) is not None:
        raise GeminiInputError("Ошибка входных данных: профиль или пресет не прошли проверку (см. сообщение выше).")
    if load_profile_type(args.video_profile) != "video":
        raise GeminiInputError(f"Ошибка входных данных: видеопрофиль «{args.video_profile}» не имеет типа video.")
    if photo_profile is not None and _check_photo_profile(photo_profile) is not None:
        raise GeminiInputError("Ошибка входных данных: профиль фото не прошёл проверку (см. сообщение выше).")

    cfg, code = _load_cfg(None, {"limit_clips": args.limit_clips, "model_profile": args.video_profile,
                                 "preset": args.preset})
    if code is not None:
        raise GeminiInputError("Ошибка входных данных: конфигурация не загружена (см. сообщение выше).")
    segments = parse_srt(args.srt)
    # segments: all в profile.yaml ниши (фото): все номера SRT по возрастанию; иначе missing.txt, как раньше
    segments_all = photo_profile is not None and _segments_mode(photo_profile) == "all"
    missing = list(orch_mod.wanted_segment_numbers(segments, args.missing, segments_all))
    if not missing:
        raise GeminiInputError("нет клипов для проверки: в missing нет номеров.")

    timing = _build_timing(cfg, args.video_profile)
    segment_cues = _load_segment_cues(getattr(args, "cues", None), segments)
    cues_kw = {"segment_cues": segment_cues} if segment_cues is not None else {}
    # fail_fast из ns (нет атрибута — выключено); сырой ответ — в <artifact_dir>/raw, только при проблеме
    prompt_cfg = _build_prompt_config(args.video_profile, cfg.gemini_batch_size, cfg.preset,
                                      fail_fast=fail_fast, raw_dir=raw_dir,
                                      **cues_kw, **_srt_kwargs(args.video_profile, args.srt))
    photo_cfg = (_build_prompt_config(photo_profile, cfg.gemini_batch_size, cfg.preset,
                                      fail_fast=fail_fast, raw_dir=raw_dir,
                                      **cues_kw, **_srt_kwargs(photo_profile, args.srt))
                 if photo_profile is not None else None)
    family = resolve_text_family(cfg, getattr(args, "text_model", None), cfg.model_profile)
    counting = _ReworkCounter(_make_transport(cfg, family))
    gemini_options = _gemini_options(cfg, family)

    # распределение до промптов, как в _run_body: по всем номерам, потом лимит
    dist_path = Path(args.artifact_dir) / orch_mod.DISTRIBUTION_FILENAME if args.artifact_dir else None
    split = orch_mod.plan_split(
        segments, missing, video_model=video_model, video_percent=float(args.video_percent),
        intro_seconds=float(args.intro_seconds), transport=counting, gemini_options=gemini_options,
        photo_on=photo_profile is not None, distribution_path=dist_path)
    if cfg.limit_clips > 0:
        if photo_profile is not None:
            # лимит по типам после распределения: половина видео, половина фото
            missing = limit_by_type(split["video"], split["photo"], cfg.limit_clips)
        else:
            missing = missing[: cfg.limit_clips]

    # номера фото: из распределения (так задумано для проверки); см. отчёт о расхождении с генерацией
    photo_nums = set(split["photo"]) if photo_profile is not None else set()
    run = pp.build_prompts(
        missing, segments=segments, photo_nums=photo_nums, cfg=prompt_cfg, profile=args.video_profile,
        timing=timing, photo_profile=photo_profile, photo_cfg=photo_cfg, transport=counting,
        gemini_options=gemini_options, prompts_path=args.prompts_path)

    expected_frames = {}
    if timing is not None:
        try:
            expected_frames = {t.num: t.num_frames for t in compute_timings(
                segments, timing.fps, timing.frame_rule, timing.clip_min_sec, timing.clip_max_sec,
                timing.gpu_max_sec, timing.tail_pad_sec)}
        except ValueError as e:
            raise GeminiInputError(f"Ошибка параметров тайминга: {e}") from None

    prompts = run.state.get("prompts", {})
    # только проверка: счёт текстовых карточек (в refs есть 2); строка в журнале, прогон не останавливается
    # Блок 3: ref_2 считается только если профиль (видео или фото) принимает референсы
    refs_on = profile_refs_enabled(args.video_profile) or (
        photo_profile is not None and profile_refs_enabled(photo_profile))
    _log_text_cards_count(missing, prompts, refs_on)
    video_nums = [n for n in missing if n not in photo_nums]
    photo_list = [n for n in missing if n in photo_nums]
    keys = ("ready", "forbidden", "leftover", "content", "frames_bad", "not_ready", "problems")
    v = dict(zip(keys, _type_counts("видео", video_nums, prompts, expected_frames, photo=False,
                                    relaxed=prompt_cfg.relaxed_rules,
                                    max_characters=getattr(prompt_cfg, "max_characters", None),
                                    rules=getattr(prompt_cfg, "rules", None))))
    p = dict(zip(keys, _type_counts("фото", photo_list, prompts, expected_frames, photo=True,
                                    relaxed=photo_cfg.relaxed_rules if photo_cfg is not None else frozenset(),
                                    max_characters=getattr(photo_cfg, "max_characters", None)
                                    if photo_cfg is not None else None,
                                    rules=getattr(photo_cfg, "rules", None) if photo_cfg is not None else None)))
    failures = ([(n, "видео", _failure_reason(n, prompts.get(str(n)), run.errors)) for n in v["not_ready"]]
                + [(n, "фото", _failure_reason(n, prompts.get(str(n)), run.errors)) for n in p["not_ready"]])
    failures.sort(key=lambda row: row[0])
    rework_video = len(counting.rework_nums & set(video_nums))
    rework_photo = len(counting.rework_nums & set(photo_list))

    # клипы, оставшиеся на проверке (флаг needs_review в записи): их нужно смотреть вручную
    flag_video = [n for n in video_nums if (prompts.get(str(n)) or {}).get("needs_review")]
    flag_photo = [n for n in photo_list if (prompts.get(str(n)) or {}).get("needs_review")]
    counts = {
        "video_nums": video_nums, "photo_nums": photo_list,
        "video": {"ready": v["ready"], "forbidden": v["forbidden"], "leftover": v["leftover"],
                  "content": v["content"], "frames_bad": v["frames_bad"], "rework": rework_video,
                  "flagged": flag_video},
        "photo": {"ready": p["ready"], "forbidden": p["forbidden"], "leftover": p["leftover"],
                  "content": p["content"], "frames_bad": p["frames_bad"], "rework": rework_photo,
                  "frames_rule": PHOTO_NUM_FRAMES, "flagged": flag_photo},
        "review_reasons": _review_reasons(prompts, flag_video + flag_photo),
    }
    prep_args = {"video_model": video_model, "video_profile": args.video_profile,
                 "photo_profile": photo_profile, "missing": missing}
    problems = (v["problems"] + p["problems"] + [f"клип {n}: промпт не готов" for n, _, _ in failures]
                + [f"видео клип {n}: на проверку" for n in flag_video]
                + [f"фото клип {n}: на проверку" for n in flag_photo])
    report = _verify_report(prep_args, counts, failures)
    return PreparedPrompts(
        state=run.state, missing=missing, video_nums=video_nums, photo_nums=photo_list,
        ready_video=v["ready"], ready_photo=p["ready"], rework_video=rework_video, rework_photo=rework_photo,
        failures=failures, problems=problems, report_md=report)


def _add_i2v_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--i2v-mode", action="store_true", default=False,
                   help="режим частичной I2V-анимации: фото для всех сегментов + I2V-видео для выбранных")
    p.add_argument("--intro-minutes", type=float, default=3.0,
                   help="длина вступления для I2V, минут (по умолчанию 3.0)")
    p.add_argument("--intro-video-percent", type=float, default=70.0,
                   help="доля I2V-видео во вступлении, %% (по умолчанию 70.0)")
    p.add_argument("--after-intro-video-percent", type=float, default=10.0,
                   help="доля I2V-видео после вступления (устаревший псевдоним), %% (по умолчанию 10.0)")
    p.add_argument("--total-video-percent", type=float, default=20.0,
                   help="общая доля I2V-видео по ролику, %% (по умолчанию 20.0)")
    p.add_argument("--after-half-video-percent", type=float, default=5.0,
                   help="доля I2V-видео во второй половине ролика, %% (по умолчанию 5.0)")
    p.add_argument("--min-anim-sec", type=float, default=2.5,
                   help="минимальная длительность сегмента для I2V-анимации, с (по умолчанию 2.5)")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--srt", default=DEFAULT_SRT,
                        help=f"путь к файлу SRT (по умолчанию {DEFAULT_SRT})")
    common.add_argument("--missing", default=DEFAULT_MISSING,
                        help=f"путь к файлу missing (по умолчанию {DEFAULT_MISSING})")
    common.add_argument("--config", default=None,
                        help="путь к файлу конфигурации (по умолчанию Generate/config.default.yaml)")
    common.add_argument("--cues", default=None,
                        help=f"путь к файлу {DEFAULT_CUES} (подсказки монтажа); «none» = не использовать")

    parser = argparse.ArgumentParser(
        prog="python -m Generate.cli",
        description="Вторая часть: генерация клипов по SRT.",
    )
    sub = parser.add_subparsers(dest="command", metavar="команда", required=True)

    # функции берутся из модуля при каждом вызове (удобно подменять в тестах)
    check_p = sub.add_parser("check", parents=[common],
                             help="проверить конфигурацию и входные файлы")
    check_p.add_argument("--scan-sec", type=_parse_scan_sec, default=None,
                         help="окно сбора цен, с (целое > 0); пусто = из конфига")
    check_p.add_argument("--text-model", default=None,
                         help="семейство текстовой модели: gemini, gemma, nemotron (по умолчанию из конфига)")
    check_p.add_argument("--prompts-file", default="",
                         help="файл промптов для превью (prompts.txt); проверяется только при переключателе 1..4")
    check_p.add_argument("--prompts-count", default=previews.PREVIEW_COUNT_OFF,
                         choices=previews.PREVIEW_COUNT_CHOICES,
                         help="превью: вариантов на промпт (выкл, 1, 2, 3, 4)")
    check_p.add_argument("--photo-profile", default=None,
                         help="фото-профиль; пусто = фото-модель выключена (нужен для превью)")
    _add_i2v_args(check_p)
    check_p.set_defaults(func=lambda a: cmd_check(a))

    # Значения None = «не задано во входах»: берутся из конфига (см. cmd_run).
    run_p = sub.add_parser("run", parents=[common], help="основной запуск генерации")
    run_p.add_argument("--limit-clips", type=int, default=None,
                       help="0 = все номера; N > 0 = первые N (пробный прогон); по умолчанию из конфига")
    run_p.add_argument("--release-tag", default=None, help="тег Release (необязательно)")
    run_p.add_argument("--max-cards", type=int, default=None,
                       help="потолок параллельных карт; по умолчанию из конфига")
    run_p.add_argument("--budget-limit", type=float, default=None,
                       help="жёсткий потолок расходов на запуск, USD; по умолчанию из конфига")
    run_p.add_argument("--min-balance-usd", type=float, default=None,
                       help="минимальный кредит Vast.ai для старта, USD; по умолчанию из конфига")
    run_p.add_argument("--model-profile", default=None,
                       help="профиль модели; по умолчанию из конфига")
    run_p.add_argument("--preset", default="none",
                       help="пресет профиля; none = без пресета (файл пресета проверяется до аренды)")
    run_p.add_argument("--text-model", default=None,
                       help="семейство текстовой модели: gemini, gemma, nemotron (по умолчанию из конфига)")
    run_p.add_argument("--photo-profile", default=None,
                       help="профиль фото (type: image); по умолчанию фото не делаются")
    run_p.add_argument("--repo", default="",
                       help="репозиторий owner/name (передаётся явно)")
    run_p.add_argument("--run-id", default="",
                       help="номер запуска (передаётся явно)")
    run_p.add_argument("--prompts-path", default=DEFAULT_PROMPTS,
                       help=f"путь к файлу промптов (по умолчанию {DEFAULT_PROMPTS})")
    run_p.add_argument("--prompts-file", default="",
                       help="файл промптов для превью (prompts.txt); пусто = превью не делаются")
    run_p.add_argument("--prompts-count", default=previews.PREVIEW_COUNT_OFF,
                       choices=previews.PREVIEW_COUNT_CHOICES,
                       help="превью: вариантов на промпт (выкл, 1, 2, 3, 4)")
    run_p.add_argument("--gpu-name", default=None,
                       help="модель GPU для поиска; пустая строка = любая; по умолчанию из конфига")
    run_p.add_argument("--min-price-per-hour", type=float, default=None,
                       help="нижняя граница цены, USD/час; по умолчанию из конфига")
    run_p.add_argument("--max-price-per-hour", type=float, default=None,
                       help="верхняя граница цены, USD/час; по умолчанию из конфига")
    run_p.add_argument("--min-reliability", type=float, default=None,
                       help="минимальная надёжность хоста, от 0 до 1; по умолчанию из конфига")
    run_p.add_argument("--min-inet-mbps", type=float, default=None,
                       help="минимальная скорость входящего канала, Мбит/с; по умолчанию из конфига")
    run_p.add_argument("--min-inet-up-mbps", type=float, default=None,
                       help="минимальная скорость исходящего канала, Мбит/с; по умолчанию из конфига")
    run_p.add_argument("--max-inet-price-per-tb", type=float, default=None,
                       help="потолок цены трафика карты, USD за ТБ (загрузка и выгрузка); по умолчанию из конфига")
    run_p.add_argument("--docker-image", default=None,
                       help="образ Docker для карты Vast.ai; не задано = из конфига (стоковый образ)")
    run_p.add_argument("--worker-build", default="",
                       help="номер коммита сборки воркера (SHA) для оркестратора и onstart")
    run_p.add_argument("--artifact-dir", default="",
                       help="каталог артефакта запуска (SPEC 10.4); пусто = не вести")
    run_p.add_argument("--heartbeat-path", default=None,
                       help="путь файла heartbeat (JSON, для наблюдателя); по умолчанию не пишется")
    run_p.add_argument("--disk-gb", type=int, default=None,
                       help="размер диска для карты Vast.ai, ГБ; по умолчанию из конфига")
    run_p.add_argument("--silent-host-timeout-min", type=int, default=None,
                       help="таймаут первого ответа хоста, минут; по умолчанию из конфига")
    run_p.add_argument("--scan-sec", type=_parse_scan_sec, default=None,
                       help="окно сбора цен перед первой арендой, с (целое > 0); пусто = из конфига")
    run_p.add_argument("--rental-type", type=_parse_rental_type, default=None,
                       help="режим аренды карт: interruptible или on-demand (пусто = из конфига)")
    run_p.add_argument("--verified", type=_parse_verified, default=None,
                       help="только проверенные хосты Vast: 1 = да, 0 = нет; "
                            "другие значения недопустимы; без флага берётся из конфига")
    run_p.add_argument("--pilot", action="store_true", default=False,
                       help="пилот ComfyUI: одна карта, без воркера, весов и Release; метка pilot-<run-id>")
    run_p.add_argument("--pilot-start-cmd", default="",
                       help="команда старта ComfyUI в пилоте (UNVERIFIED); пусто = не передавать; пилот запускает pilot_start.sh из коммита")
    run_p.add_argument("--debug-logs", action="store_true", default=False,
                       help="сырой журнал обмена с Vast: запросы и ответы в лог, секреты маскируются")
    _add_i2v_args(run_p)
    run_p.set_defaults(func=lambda a: cmd_run(a))

    kill_p = sub.add_parser("kill-cards", help="уничтожить арендованные карты по метке")
    kill_p.add_argument("--label", default=None, help="метка карт (по умолчанию gen-<run-id>)")
    kill_p.add_argument("--run-id", default="",
                        help="номер запуска (передаётся явно)")
    kill_p.add_argument("--card-dir", default="",
                        help="каталог артефакта запуска: резерв, ID карт из cards/*/meta.json")
    kill_p.set_defaults(func=lambda a: cmd_kill_cards(a))

    watch_p = sub.add_parser("watch-heartbeat",
                             help="наблюдатель heartbeat: уничтожает карты запуска при тишине")
    watch_p.add_argument("--heartbeat-path", default="",
                         help="путь файла heartbeat (тот же, что у run)")
    watch_p.add_argument("--run-id", default="", help="номер запуска: метка карт gen-<номер>")
    watch_p.add_argument("--max-silence-sec", type=int, default=WATCH_DEFAULT_SILENCE_SEC,
                         help=f"порог тишины, с; по умолчанию {WATCH_DEFAULT_SILENCE_SEC}")
    watch_p.add_argument("--check-every-sec", type=int, default=WATCH_DEFAULT_CHECK_SEC,
                         help=f"период проверки, с; по умолчанию {WATCH_DEFAULT_CHECK_SEC}")
    watch_p.set_defaults(func=lambda a: cmd_watch_heartbeat(a))
    clean_p = sub.add_parser("cleanup-vast",
                             help="уборка забытых карт Vast по метке и статусу запуска (SPEC 8.3 г)")
    clean_p.add_argument("--repo", default="", help="репозиторий owner/name (передаётся явно)")
    clean_p.add_argument("--summary-file", default="",
                         help="файл итогов (в Actions: $GITHUB_STEP_SUMMARY); пусто = не писать")
    clean_p.set_defaults(func=lambda a: cmd_cleanup_vast(a))
    fin_p = sub.add_parser("finalize-release",
                           help="загрузить prompts.json, отчёты и generated_links.txt в ФИНАЛ · ГЕНЕРАЦИЯ")
    fin_p.add_argument("--srt", default=DEFAULT_SRT,
                       help=f"путь к файлу SRT (по умолчанию {DEFAULT_SRT})")
    fin_p.add_argument("--config", default=None,
                       help="путь к файлу конфигурации (по умолчанию Generate/config.default.yaml)")
    fin_p.add_argument("--repo", default="", help="репозиторий owner/name (передаётся явно)")
    fin_p.add_argument("--model-profile", default=None,
                       help="профиль модели; по умолчанию из конфига")
    fin_p.add_argument("--prompts-path", default=DEFAULT_PROMPTS,
                       help=f"путь к файлу промптов (по умолчанию {DEFAULT_PROMPTS})")
    fin_p.add_argument("--run-id", default="",
                       help="номер запуска (необязательно; с этапа 6 на раскладку релизов не влияет)")
    fin_p.set_defaults(func=lambda a: cmd_finalize_release(a))
    return parser


def _read_log_level() -> Optional[str]:
    """INFO или DEBUG; пусто = INFO; иное = None (значение в сообщении не печатаем, SPEC 0.1)."""
    value = os.environ.get(LOG_LEVEL_ENV, "").strip()
    if not value:
        return "INFO"
    return value if value in LOG_LEVELS else None


def main(argv: list[str] | None = None) -> int:
    """Возвращает код завершения. Трейсбеки пользователю не показываются.

    Обработчики журнала (SPEC 10): консоль на INFO всегда; файл отладочного журнала в каталоге
    артефакта (--artifact-dir) на уровне GEN_LOG_LEVEL. Настройка и снятие: core/log_setup.py.
    """
    try:
        parser = build_parser()
        try:
            args = parser.parse_args(argv)
        except SystemExit as e:  # argparse: 2 при ошибке аргументов, 0 для --help
            code = e.code
            return code if isinstance(code, int) else EXIT_INPUT
        level = _read_log_level()
        if level is None:
            _err(f"Ошибка входных данных: {LOG_LEVEL_ENV} допускает только значения INFO и DEBUG.")
            return EXIT_INPUT
        # HTTP-библиотека на DEBUG выводит детали соединений: оставляем её на WARNING
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        args.log_level = level
        handlers, note = setup_logging(level, getattr(args, "artifact_dir", "") or None)
        try:
            if note:
                _err(note)
            try:
                return int(args.func(args))
            finally:
                # метка конца запуска для наблюдателя heartbeat (SPEC 8.3 а): при любом исходе run
                heartbeat = getattr(args, "heartbeat_path", None)
                if args.command == "run" and heartbeat:
                    _mark_run_finished(heartbeat)
        finally:
            teardown_logging(handlers)
    except Exception as e:  # noqa: BLE001 - намеренно ловим всё непредвиденное
        # Печатаем только тип исключения: текст может содержать секреты (SPEC 0.1).
        _err(f"Непредвиденная ошибка выполнения ({type(e).__name__}).")
        return EXIT_RUNTIME


if __name__ == "__main__":
    # на Windows при перенаправлении вывод может быть не в UTF-8: не падаем на кириллице
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
