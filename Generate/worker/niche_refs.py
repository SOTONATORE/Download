"""Валидация профилей, payload и копирование референсов ниши."""
from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

log = logging.getLogger("videogen.worker")

try:
    from Generate.worker.comfy_client import REF_SLOTS
except ImportError:
    from worker.comfy_client import REF_SLOTS

try:
    from .worker_constants import (
        COMFY_INPUT_DIR_ENV, DEFAULT_COMFY_DIR, MAX_INPUT_IMAGE_BYTES,
        MODELS_ROOT_DEFAULT, NISHES_ROOT_DEFAULT, PROFILE_REQUIRED_FILES,
        _RE_INPUT_IMAGE, _RE_PROFILE_NAME,
    )
except ImportError:
    from worker_constants import (
        COMFY_INPUT_DIR_ENV, DEFAULT_COMFY_DIR, MAX_INPUT_IMAGE_BYTES,
        MODELS_ROOT_DEFAULT, NISHES_ROOT_DEFAULT, PROFILE_REQUIRED_FILES,
        _RE_INPUT_IMAGE, _RE_PROFILE_NAME,
    )

class SwitchFailed(Exception):
    """Переключение профиля не удалось: текст причины на русском, без токенов и адресов с токеном."""


# --- референсы ниши (refs_enabled: true): копия в папку входа ComfyUI ---
_NICHE_REF_RX = re.compile(r"ref_(\d+)\.png")


class NicheRefsError(RuntimeError):
    """Референсы ниши не скопированы; текст по-русски пишется в журнал и в причину сбоя."""


def comfy_input_dir() -> Path:
    """Папка входа ComfyUI: COMFY_INPUT_DIR, иначе COMFY_DIR с «/input» на конце."""
    explicit = os.environ.get(COMFY_INPUT_DIR_ENV, "")
    if explicit:
        return Path(explicit)
    return Path(os.environ.get("COMFY_DIR") or DEFAULT_COMFY_DIR) / "input"


def _yaml_flag_true(path: Path, key: str) -> bool:
    """Поле верхнего уровня из profile.yaml равно true; читается строкой, без PyYAML."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    for ln in lines:
        if ln.startswith(key + ":"):
            return ln.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'") == "true"
    return False


def copy_niche_refs(refs_dir: Path, input_dir: Path) -> list:
    """Копирует refs_dir/ref_N.png в input_dir под теми же именами и сверяет размер каждого файла.

    Номера должны идти подряд с 1. Нет папки или пропуск номера — NicheRefsError по-русски.
    """
    if not refs_dir.is_dir():
        raise NicheRefsError(f"папки референсов ниши нет: {refs_dir}.")
    nums = []
    for p in refs_dir.iterdir():
        m = _NICHE_REF_RX.fullmatch(p.name)
        if m:
            nums.append(int(m.group(1)))
    nums.sort()
    if not nums or nums != list(range(1, len(nums) + 1)):
        raise NicheRefsError(f"в папке референсов ниши номера ref_N.png должны идти подряд с 1: {refs_dir}.")
    try:
        input_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise NicheRefsError(f"не создана папка входа ComfyUI {input_dir}: {type(exc).__name__}.") from None
    names = []
    for n in nums:
        name = f"ref_{n}.png"
        src, dst = refs_dir / name, input_dir / name
        try:
            shutil.copyfile(src, dst)
        except OSError as exc:
            raise NicheRefsError(f"не удалось скопировать {name} в папку ComfyUI: {type(exc).__name__}.") from None
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            raise NicheRefsError(f"размер {name} в папке ComfyUI не совпадает с источником.")
        names.append(name)
    log.info("Референсы ниши скопированы в папку ComfyUI: %d файлов, папка %s.", len(names), input_dir)
    return names


def prepare_niche_refs(profile_dir: Path, nishes_root: Path, input_dir: Path) -> list:
    """Копия референсов для ниши с refs_enabled: true. Видео, zimage_turbo и прочие профили не трогаются."""
    folder = Path(profile_dir)
    if folder.parent != Path(nishes_root) or not _yaml_flag_true(folder / "profile.yaml", "refs_enabled"):
        return []
    return copy_niche_refs(folder / "refs", Path(input_dir))


def find_profile_folder(models_root: Path, nishes_root: Path, name: str) -> Path:
    """Папка профиля: сначала models_root/<имя>, затем nishes_root/<имя>, затем для *_i2v — nishes_root/<ниша>/i2v.

    Если нет ни в одной папке, возвращается путь в models_root (проверка «не найдена» выполняется отдельно).
    """
    primary = models_root / name
    if primary.is_dir():
        return primary
    secondary = nishes_root / name
    if secondary.is_dir():
        return secondary
    if name.endswith("_i2v") and len(name) > 4:
        i2v_dir = nishes_root / name[:-4] / "i2v"
        if i2v_dir.is_dir():
            return i2v_dir
    return primary


def validate_profile_name(value: Any) -> Optional[str]:
    """Текст ошибки для имени профиля или None, если имя допустимо (проверка до любых действий)."""
    if not isinstance(value, str) or not _RE_PROFILE_NAME.fullmatch(value):
        return "Имя профиля должно содержать только латинские буквы, цифры, «_» и «-»."
    return None


def _validate_payload(data: Any) -> Tuple[int, str, int, int, Optional[Tuple[int, ...]]]:
    if not isinstance(data, dict):
        raise ValueError("Тело запроса должно быть JSON-объектом.")

    def _int(name: str, minimum: Optional[int] = None) -> int:
        value = data.get(name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Поле «{name}» должно быть целым числом.")
        if minimum is not None and value < minimum:
            raise ValueError(f"Поле «{name}» должно быть не меньше {minimum}.")
        return value

    num = _int("num")
    num_frames = _int("num_frames", 1)
    seed = _int("seed")
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Поле «prompt» должно быть непустой строкой.")
    # необязательное поле refs: номера референсов 1…REF_SLOTS; без поля workflow не меняется (старое поведение)
    refs: Optional[Tuple[int, ...]] = None
    if "refs" in data:
        raw_refs = data["refs"]
        if not isinstance(raw_refs, list):
            raise ValueError("Поле «refs» должно быть списком целых чисел.")
        for item in raw_refs:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError("Поле «refs» должно содержать только целые числа.")
            if not 1 <= item <= REF_SLOTS:
                raise ValueError(f"Номера в поле «refs» должны быть от 1 до {REF_SLOTS}.")
        if len(set(raw_refs)) != len(raw_refs):
            raise ValueError("Номера в поле «refs» не должны повторяться.")
        refs = tuple(sorted(raw_refs))
    return num, prompt, num_frames, seed, refs


def _validate_input_image(data: Any) -> Optional[str]:
    """Проверяет необязательное поле input_image в теле POST /task (вид clip_<число>.png)."""
    if not isinstance(data, dict) or "input_image" not in data or data["input_image"] is None:
        return None
    value = data["input_image"]
    if not isinstance(value, str) or not _RE_INPUT_IMAGE.fullmatch(value):
        raise ValueError("Поле «input_image» должно иметь вид clip_<число>.png.")
    return value


