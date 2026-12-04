from __future__ import annotations

import errno
import hashlib
import inspect
import json
import logging
import math
import os
import queue
import re
import secrets
import shutil
import tempfile
import threading
import time
import zipfile
from collections import deque
from datetime import datetime, timezone
from types import MappingProxyType
from dataclasses import InitVar, asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import httpx

try:
    from . import gemini_orchestrator as go
    from . import gemini_prompts as gp
    from . import weights_log as wl
    from .budget import BudgetError, BudgetTracker
    from .log_setup import (_MASK, CONSOLE_SKIP_EXTRA, INTERNAL_PORTS, KEY_EVENT_EXTRA, mask_external,
                            mask_fetched_text, mask_remote_text, secret_mask_values, set_known_secrets)
    from .log_setup import WORKER_LOG_EXTRA, print_worker_group
    from .missing import parse_missing
    from .segment_split import all_photo, select_video_segments, to_segments
    from .prompt_pipeline import (  # noqa: F401
        PHOTO_NUM_FRAMES, _prompt_ready, _video_prompt_ready, build_i2v_prompts, build_prompts,
    )
    from .video_value import SCORE_BATCH_SIZE, score_segments, write_distribution
    from .config_loader import (
        DEFAULT_MODEL_PROFILE, load_profile_requires_input_image, load_profile_seed_mode, profile_refs_enabled,
    )
    from .naming import clip_filename
    from . import previews
    from .card_roles import plan_card_roles
    from . import ssh_probe
    from .release_adapter import (  # noqa: F401
        CARD_DIAGNOSTIC_FILES, LINKS_FILENAME, PROMPTS_FILENAME, ReleaseInfo, ReleaseStore, ReleaseUploader,
    )
    from .vast_client import (  # noqa: F401
        WORKER_HTTP_PORT, GpuOffer, InstanceInfo, OfferFilter, VastClient, VastDestroyError,
        VastError, VastInstanceNotFound, VastRuntimeError, remove_instance_fields,
    )
except ImportError:  # pragma: no cover
    import gemini_orchestrator as go  # type: ignore
    import gemini_prompts as gp  # type: ignore
    import weights_log as wl  # type: ignore
    from card_roles import plan_card_roles  # type: ignore
    from budget import BudgetError, BudgetTracker  # type: ignore
    from log_setup import (_MASK, CONSOLE_SKIP_EXTRA, INTERNAL_PORTS, KEY_EVENT_EXTRA, mask_external,  # type: ignore
                           mask_fetched_text, mask_remote_text, secret_mask_values, set_known_secrets)
    from log_setup import WORKER_LOG_EXTRA, print_worker_group  # type: ignore
    from missing import parse_missing  # type: ignore
    from segment_split import all_photo, select_video_segments, to_segments  # type: ignore
    from prompt_pipeline import (  # type: ignore  # noqa: F401
        PHOTO_NUM_FRAMES, _prompt_ready, _video_prompt_ready, build_i2v_prompts, build_prompts,
    )
    from video_value import SCORE_BATCH_SIZE, score_segments, write_distribution  # type: ignore
    from config_loader import (  # type: ignore
        DEFAULT_MODEL_PROFILE, load_profile_requires_input_image, load_profile_seed_mode, profile_refs_enabled,
    )
    from naming import clip_filename  # type: ignore
    import previews  # type: ignore
    import ssh_probe  # type: ignore
    from release_adapter import (  # type: ignore  # noqa: F401
        CARD_DIAGNOSTIC_FILES, LINKS_FILENAME, PROMPTS_FILENAME, ReleaseInfo, ReleaseStore, ReleaseUploader,
    )
    from vast_client import (  # type: ignore  # noqa: F401
        WORKER_HTTP_PORT, GpuOffer, InstanceInfo, OfferFilter, VastClient, VastDestroyError,
        VastError, VastInstanceNotFound, VastRuntimeError, remove_instance_fields,
    )

try:
    from .orch_types import *  # noqa: F401,F403
except ImportError:
    from orch_types import *  # type: ignore  # noqa: F401,F403

class RunArtifact:
    """Артефакт запуска (SPEC 10.4): run/, cards/, service/, FILES.txt.

    Строки пишутся на диск по мере поступления (без накопления в памяти); каждая строка
    маскируется до записи (SPEC 0.1). Файлы открываются на дозапись, поэтому данные не теряются
    при падении процесса.
    """

    def __init__(self, root, mask: Callable[[str], str]) -> None:
        self.root = Path(root)
        self._mask = mask
        # адреса карт (IP и IP:порт), известные оркестратору; файл, где адрес остался, в архив не идёт (этап 9а)
        self._addresses: set = set()
        for sub in ("run", "cards", SERVICE_DIR):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def add_address(self, value: str) -> None:
        """Запоминает адрес карты (этап 9а). Текст, который пишется после этого, маскируется оркестратором;
        файл, записанный раньше с адресом внутри, исключается из run-logs.zip (make_bundle)."""
        if value:
            self._addresses.add(str(value))

    def _append(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(self._mask(text) + "\n")

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self._mask(text), encoding="utf-8", newline="\n")

    def card_dir(self, slot) -> Path:
        return self.root / "cards" / f"slot{slot.index}_generation{slot.generation}"

    def card_line(self, slot, line: str) -> None:
        self._append(self.card_dir(slot) / "worker_log.txt", line)

    def card_status(self, slot, text: str) -> None:
        self._append(self.card_dir(slot) / "status.txt", f"{_utc_now()} {text}")

    def card_vast_logs(self, slot, text: str) -> None:
        """Логи контейнера карты, полученные через Vast (отдельный файл рядом с worker_log.txt)."""
        self._write(self.card_dir(slot) / VAST_LOGS_FILE, text)

    def card_onstart_log(self, slot, text: str) -> None:
        """onstart.log карты пилота (копия с карты через SSH) рядом с остальными файлами карты."""
        self._write(self.card_dir(slot) / "onstart.log", text)

    def card_ssh_diag(self, slot, text: str) -> None:
        """Блок SSH-диагностики одного тика; дописывается в конец файла (маска на каждой строке, как у журнала карты)."""
        self._append(self.card_dir(slot) / SSH_DIAG_FILE, text)

    def card_meta(self, slot, data: dict) -> None:
        self._write(self.card_dir(slot) / "meta.json", json.dumps(data, ensure_ascii=False, indent=2))

    def card_instance(self, slot, raw: dict) -> None:
        # единственный писатель instance.json: поля адреса, ssh и env удаляются до записи (этап 9а);
        # поле ports сохраняется только с внутренними портами 8000 и 18188, значения «***» (SPEC 0.1)
        data = remove_instance_fields(raw)
        from .orch_pilot import _internal_ports_view
        view = _internal_ports_view(raw)
        if view is not None:
            data["ports"] = view
        self._write(self.card_dir(slot) / "instance.json",
                    json.dumps(data, ensure_ascii=False, indent=2, default=str))

    def service_copy(self, src: str, name: str) -> None:
        shutil.copyfile(src, self.root / SERVICE_DIR / name)

    def write_report(self, text: str) -> None:
        self._write(self.root / "run" / REPORT_FILENAME, text)

    def write_files_list(self) -> None:
        # Список строится обходом каталога. Единственный журнал запуска: run/debug.log (пишет cli через
        # core/log_setup.py, SPEC 10.4); run/run.log оркестратор больше не пишет (этап 7б).
        rows = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and p.name != FILES_LIST_NAME:
                rows.append(f"{p.relative_to(self.root).as_posix()}\t{p.stat().st_size}")
        self._write(self.root / FILES_LIST_NAME, "\n".join(rows) + "\n")

    def make_bundle(self, dest: str, *, for_release: bool = False) -> None:
        """Архив каталога. Файл, в котором остался адрес карты, в архив не попадает; одна строка в журнал на файл (этап 9а).

        for_release=True (SPEC 0.1, правило портов): архив для GitHub Release. Диагностика карт (ssh_diag.log,
        vast_logs.txt, worker_log.txt, instance.json) в него не входит; в каталоге артефакта она остаётся.
        """
        needles = sorted(self._addresses, key=len, reverse=True)
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.root.rglob("*")):
                if not p.is_file():
                    continue
                name = p.relative_to(self.root).as_posix()
                if for_release and _is_card_diagnostic(name):
                    continue
                if needles and _file_has_any(p, needles):
                    log.warning("Файл %s не включён в архив: в нём есть адрес карты.", name)
                    continue
                zf.write(p, name)


def _is_card_diagnostic(name: str) -> bool:
    """Файл диагностики карты по пути внутри артефакта: cards/<слот>/<имя из CARD_DIAGNOSTIC_FILES>."""
    parts = name.split("/")
    return len(parts) >= 3 and parts[0] == "cards" and parts[-1] in CARD_DIAGNOSTIC_FILES


def _read_json_dict(path) -> Optional[dict]:
    """Содержимое JSON-файла, если это словарь; при ошибке чтения или формата — None (ошибку даст load_state)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class RunPublisher:
    """Выдача служебных файлов запуска в релизы (SPEC 9.1, 9.4, 9.7; этап 6c, E1-E4).

    Общая логика для оркестратора и для `finalize-release` (F2, без дублирования).
    start(): missing.txt и prompts.json до трат; ошибка -> ReleaseStartError (код 2).
    finish(): отчёт и архив логов -> служебный релиз, prompts.json -> служебный,
    generated_links.txt -> итоговый. Ошибка одного файла: одна строка в лог с именем и причиной,
    файл попадает в failures, остальные файлы всё равно пробуются (E4).
    """

    def __init__(self, uploader, repo: str, tmp_dir: str, *, artifact: Optional[RunArtifact] = None,
                 mask: Optional[Callable[[str], str]] = None) -> None:
        self.up = uploader
        self.repo = repo
        self.tmp = tmp_dir
        self.artifact = artifact
        self._mask = mask or (lambda text: text)
        self.uploaded: list = []
        self.failures: list = []

    def _reason(self, exc: Exception) -> str:
        if isinstance(exc, (gp.GeminiInputError, gp.GeminiRuntimeError)):
            return self._mask(str(exc))
        return type(exc).__name__

    def _copy(self, src: str, name: str) -> str:
        dst = os.path.join(self.tmp, name)
        shutil.copyfile(src, dst)
        if self.artifact is not None:
            self.artifact.service_copy(dst, name)
        return dst

    def start(self, missing_path, prompts_path) -> None:
        """E1: файлы запуска в ФИНАЛ · ГЕНЕРАЦИЯ до любых трат. Первая ошибка останавливает запуск."""
        if os.path.isfile(str(missing_path)):
            dst = self._copy(str(missing_path), MISSING_FILENAME)
            self._required(lambda: self.up.upload_run_file(dst), MISSING_FILENAME)
        if os.path.isfile(str(prompts_path)):
            dst = self._copy(str(prompts_path), PROMPTS_FILENAME)
            self._required(lambda: self.up.upload_service_file(dst), PROMPTS_FILENAME)

    def _required(self, fn: Callable[[], None], name: str) -> None:
        try:
            fn()
        except Exception as exc:
            raise ReleaseStartError(
                f"Не удалось загрузить {name} в ФИНАЛ · ГЕНЕРАЦИЯ: {self._reason(exc)}. "
                "Запуск остановлен до трат.") from None
        self.uploaded.append(name)

    def _soft(self, fn: Callable[[], None], name: str) -> None:
        try:
            fn()
        except Exception as exc:
            self.failures.append(name)
            log.error("Не удалось загрузить %s: %s.", name, self._reason(exc))
            return
        self.uploaded.append(name)

    def finish(self, *, prompts_path=None, report_path=None, bundle_path=None,
               optimized_srt_path=None) -> None:
        """E2, E4: служебные файлы и отчёты в ФИНАЛ · ГЕНЕРАЦИЯ; generated_links.txt там же (стадия 6)."""
        if report_path:
            self._soft(lambda: self.up.upload_run_file(report_path), os.path.basename(report_path))
        if bundle_path:
            self._soft(lambda: self.up.upload_run_file(bundle_path), os.path.basename(bundle_path))
        if optimized_srt_path and os.path.isfile(str(optimized_srt_path)):
            dst = self._copy(str(optimized_srt_path), OPTIMIZED_SRT_FILENAME)
            self._soft(lambda: self.up.upload_run_file(dst), OPTIMIZED_SRT_FILENAME)
        if prompts_path and os.path.isfile(str(prompts_path)):
            dst = self._copy(str(prompts_path), PROMPTS_FILENAME)
            self._soft(lambda: self.up.upload_service_file(dst), PROMPTS_FILENAME)
        if not self.repo:
            log.warning("Репозиторий не задан: generated_links.txt не создан.")
        elif not (getattr(self.up, "done", None) or getattr(self.up, "asset_tags", None)):
            log.info("Нет готовых клипов: generated_links.txt не выкладывается.")  # SPEC 9.4
        else:
            dst = os.path.join(self.tmp, LINKS_FILENAME)
            Path(dst).write_text(self.up.links_text(self.repo), encoding="utf-8", newline="\n")
            self._soft(lambda: self.up.upload_service_file(dst), LINKS_FILENAME)

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
