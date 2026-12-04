"""Vast card lifecycle, heartbeat watcher, cleanup, and release finalization for Generate.cli."""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

LIST_RETRY_ATTEMPTS = 3
LIST_UNRELIABLE_LINE = "Список карт Vast ненадёжен (пустой или с ошибкой): наличие карт не подтверждено, уборка не завершена."
LIST_RETRY_PAUSE_SEC = 5.0

try:
    from .cli_config import *  # noqa: F401,F403
except ImportError:
    from cli_config import *  # type: ignore # noqa: F401,F403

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



__all__ = [
    '_list_instances_verified',
    '_check_cards_by_id',
    'read_card_ids',
    'cmd_kill_cards',
    'finished_marker_path',
    '_mark_run_finished',
    '_read_heartbeat_utc',
    '_watch_kill',
    '_utc_now',
    '_silence_limit_sec',
    'watch_heartbeat',
    'cmd_watch_heartbeat',
    'parse_card_label',
    'classify_run_status',
    'card_age_sec',
    'decide_card',
    'gh_run_status',
    'CleanupResult',
    'cleanup_cards',
    'cmd_cleanup_vast',
    'cmd_finalize_release',
    'VERIFY_REWORK_RE',
]

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
