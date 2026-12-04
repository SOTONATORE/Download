"""Константы и регулярные выражения воркера."""
from __future__ import annotations

import os
import re
from pathlib import Path

DEFAULT_PORT = 8000
DEFAULT_IDLE_TIMEOUT_MIN = 2
DEFAULT_MAX_UNACKED = 3
# Папка вывода ComfyUI: bootstrap.sh находит ComfyUI и передаёт путь в COMFY_OUTPUT_DIR (поиск один, в bootstrap).
# Этот дефолт нужен только без переменных окружения и строится от COMFY_DIR (тоже от bootstrap).
# Папка ComfyUI по умолчанию (как у bootstrap.sh); переменная COMFY_DIR переопределяет её
DEFAULT_COMFY_DIR = "/opt/workspace-internal/ComfyUI"
DEFAULT_OUTPUT_DIR = os.path.join(os.environ.get("COMFY_DIR") or DEFAULT_COMFY_DIR, "output")
# Папка входа ComfyUI: сюда копируются референсы ниши (LoadImage читает ref_N.png из неё)
COMFY_INPUT_DIR_ENV = "COMFY_INPUT_DIR"
MAX_BODY_BYTES = 1024 * 1024
MAX_INPUT_IMAGE_BYTES = 25 * 1024 * 1024
_RE_INPUT_IMAGE = re.compile(r"clip_\d+\.png")
CHUNK_SIZE = 1024 * 1024
TOKEN_HEADER = "X-Worker-Token"

# Переключение профиля на идле карты (POST /profile, шаг W4)
# Корень репозитория Generate: папка на уровень выше worker/. Профили лежат в model_profiles/models/<имя>/, режимы в Nishes/<имя>/.
REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT_DEFAULT = REPO_ROOT / "model_profiles" / "models"
# Папки режимов (Nishes/<имя>/) ищутся после models/<имя>/; порядок тот же, что core/config_loader.profile_dir
NISHES_ROOT_DEFAULT = REPO_ROOT / "Nishes"
SWITCH_SCRIPT_DEFAULT = REPO_ROOT / "worker" / "switch_profile.sh"
WEIGHTS_PLAN_DEFAULT = REPO_ROOT / "core" / "weights_plan.py"
# Имя профиля: тот же шаблон, что PROFILE_NAME_PATTERN в core/model_constants.py. Воркер не импортирует core:
# на карте пакета core может не быть. Значения должны совпадать; test_worker_switch.py сверяет их.
PROFILE_NAME_PATTERN = r"[A-Za-z0-9_\-]+"
_RE_PROFILE_NAME = re.compile(PROFILE_NAME_PATTERN)
# Профиль по умолчанию при старте: то же значение, что в setup.sh (${MODEL_PROFILE:-ltx25}) и core/model_constants.py
DEFAULT_MODEL_PROFILE = "ltx25"
MODEL_PROFILE_ENV = "MODEL_PROFILE"
# Файлы папки профиля, без которых переключение не начинается
PROFILE_REQUIRED_FILES = ("profile.yaml", "workflow.json", "bindings.json")
SWITCH_BUSY_TEXT = "Воркер занят задачей или есть непринятые клипы: переключение модели сейчас невозможно."
SWITCH_RUNNING_TEXT = "Переключение модели уже выполняется."
SWITCH_STATES = ("idle", "switching", "ready", "failed", "refused")
# Коды выхода switch_profile.sh: 3 — отказ до каких-либо изменений (карта продолжает работать), 1 — сбой после удаления
SWITCH_EXIT_REFUSED = 3

# Логи (SPEC 8.4, 10): уровень из GEN_LOG_LEVEL, буфер для GET /logs (без вытеснения строк, этап 9в)
LOG_LEVEL_ENV = "GEN_LOG_LEVEL"
LOG_LEVELS = ("INFO", "DEBUG")
LOGS_PATH = "/logs"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
STDOUT_HANDLER_NAME = "worker-stdout"
# Файл вывода ComfyUI, который пишет setup.sh через tee (пусто = чтение не запускается)
COMFY_LOG_ENV = "COMFY_LOG_PATH"
# Версия/идентификатор сборки воркера (если задан WORKER_BUILD): первая строка вывода и GET /logs
BUILD_ENV = "WORKER_BUILD"
BUILD_UNKNOWN = "unknown"
# Заголовок ответа GET /logs: номер последней строки; передаётся обратно как since (SPEC 8.4)
LOG_NEXT_HEADER = "X-Log-Next"
# Файл готовности (SPEC 8.1): setup.sh создаёт его, когда ComfyUI отвечает; до этого /health даёт ok=false
READY_FLAG_ENV = "WORKER_READY_FLAG"
DEFAULT_READY_FLAG = "/opt/worker/worker_ready"
# Причина отказа загрузки весов (fix 2): setup.sh пишет файл «<флаг готовности>.failed», сервер его читает.
# Поле reason появляется в /health только при таком отказе; в тексте причины нет путей и адресов.
FAILED_FLAG_SUFFIX = ".failed"
# Файл «ComfyUI отвечает» (Правило A): setup.sh создаёт его на первом ответе ComfyUI; поле comfy_alive в /health
COMFY_FLAG_ENV = "WORKER_COMFY_FLAG"
DEFAULT_COMFY_FLAG = "/opt/worker/comfy_alive"
# Файл «ComfyUI умер» (Part 4): setup.sh пишет его, если процесс умер до первого ответа; поле comfy_state в /health
COMFY_DEAD_FLAG_ENV = "WORKER_COMFY_DEAD_FLAG"
DEFAULT_COMFY_DEAD_FLAG = "/opt/worker/comfy_dead"
WEIGHTS_FAILED_REASON = "weights_failed"
# Лог setup.sh и aria2 (onstart перенаправляет туда вывод bootstrap.sh): хвост идёт в буфер GET /logs (SPEC 8.1)
BOOTSTRAP_LOG_ENV = "WORKER_BOOTSTRAP_LOG"
DEFAULT_BOOTSTRAP_LOG = "/opt/worker/bootstrap.log"
# Лог ComfyUI шаблона образа (SPEC 8.5, B1, B2): путь пока не известен, первый прогон его подтвердит.
# Пустое значение = не настроено: в лог пишется одна строка, файл не читается. Путь в коде не угадывается.
TEMPLATE_COMFY_LOG_ENV = "COMFY_TEMPLATE_LOG_PATH"
TEMPLATE_COMFY_PREFIX = "[comfyui] "
TEMPLATE_COMFY_NOT_SET = ("Лог ComfyUI шаблона не задан (COMFY_TEMPLATE_LOG_PATH): "
                          "строки ComfyUI не читаются.")

# Буфер логов на диске (этап 9в2): строки в файлах-сегментах по SEGMENT_LINES строк, каталог из WORKER_LOG_DIR
SEGMENT_LINES = 10000
SEGMENT_NAME = "seg-{:06d}.log"
LOG_DIR_ENV = "WORKER_LOG_DIR"
DEFAULT_LOG_DIR = "/opt/worker/worker_logs"

_ID_RE = r"([A-Za-z0-9_-]+)"
_RE_TASK = re.compile(rf"^/task/{_ID_RE}$")
_RE_FILE = re.compile(rf"^/file/{_ID_RE}$")
_RE_ACK = re.compile(rf"^/ack/{_ID_RE}$")
_RE_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")

