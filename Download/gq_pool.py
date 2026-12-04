from __future__ import annotations

try:
    from .gq_config import *  # noqa: F401,F403
except ImportError:
    from gq_config import *  # noqa: F401,F403

import logging
import math
import os
import threading
import time
from collections import Counter
from functools import partial
from typing import Optional

from google import genai
from google.genai import types

try:
    from .gq_checkpoint import save_checkpoint
    from .gq_config import (
    CONTEXT_WINDOW,
        AllModelsQuotaExhaustedError,
        DEFAULT_HTTP_TIMEOUT_SECONDS,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        DailyQuotaExceededError,
        OPENROUTER_SENDS_PER_KEY_DEFAULT,
        OPENROUTER_SENDS_PER_KEY_ENV,
        POOL_MAX_WORKERS,
        POOL_RPD_LIMIT,
        POOL_RPM_LIMIT,
        POOL_TOKENS_PER_REQUEST,
        POOL_TPM_LIMIT,
        Segment,
    )
    from .gq_errors import _now_iso
    from .gq_llm import call_gemini_batch, call_openrouter_batch, pick_working_model
    from .gq_srt import Sentence, merge_segments_into_sentences
    from .gq_validate import (
        check_archive_broad_words,
        chunk_repair_indices,
        format_neighbors_context,
        validate_with_broad_guard,
    )
except ImportError:
    from gq_checkpoint import save_checkpoint
    from gq_config import (
    CONTEXT_WINDOW,
        AllModelsQuotaExhaustedError,
        DEFAULT_HTTP_TIMEOUT_SECONDS,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        DailyQuotaExceededError,
        OPENROUTER_SENDS_PER_KEY_DEFAULT,
        OPENROUTER_SENDS_PER_KEY_ENV,
        POOL_MAX_WORKERS,
        POOL_RPD_LIMIT,
        POOL_RPM_LIMIT,
        POOL_TOKENS_PER_REQUEST,
        POOL_TPM_LIMIT,
        Segment,
    )
    from gq_errors import _now_iso
    from gq_llm import call_gemini_batch, call_openrouter_batch, pick_working_model
    from gq_srt import Sentence, merge_segments_into_sentences
    from gq_validate import (
        check_archive_broad_words,
        chunk_repair_indices,
        format_neighbors_context,
        validate_with_broad_guard,
    )

# ---------------------------------------------------------------------------
# Повторный запрос REPAIR и завершение
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Общий пул ключей: параллельный запуск батчей и чанков REPAIR
# ---------------------------------------------------------------------------


def _make_client_cache(keys_pairs, http_timeout_ms: int) -> dict[str, "genai.Client"]:
    """Один genai.Client на каждый ключ пула (кэш по имени переменной, не по значению)."""
    cache: dict[str, "genai.Client"] = {}
    for name, value in keys_pairs:
        cache[name] = genai.Client(
            api_key=value,
            http_options=types.HttpOptions(timeout=http_timeout_ms),
        )
    return cache


def openrouter_sends_per_key(environ=None) -> int:
    """Отправок на ключ в окне для OpenRouter: из OPENROUTER_SENDS_PER_KEY, по умолчанию 10.

    Некорректное значение (не целое или меньше 1) - ошибка входных данных. Значение в текст ошибки не выводится.
    """
    source = os.environ if environ is None else environ
    raw = (source.get(OPENROUTER_SENDS_PER_KEY_ENV) or "").strip()
    if not raw:
        return OPENROUTER_SENDS_PER_KEY_DEFAULT
    try:
        value = int(raw)
    except ValueError:
        raise GeminiInputError(
            f"Ошибка входных данных: {OPENROUTER_SENDS_PER_KEY_ENV} должно быть целым числом.") from None
    if value < 1:
        raise GeminiInputError(f"Ошибка входных данных: {OPENROUTER_SENDS_PER_KEY_ENV} должно быть не меньше 1.")
    return value


def openrouter_thread_count(key_count: int, sends_per_key: Optional[int] = None) -> int:
    """Потоки для OpenRouter: ключи × отправок на ключ в окне, не меньше 1 (как openrouter_thread_count в Generate).

    Значение не передано: берётся OPENROUTER_SENDS_PER_KEY (по умолчанию 10).
    """
    per_key = openrouter_sends_per_key() if sends_per_key is None else max(1, int(sends_per_key))
    return max(1, key_count) * per_key


class OpenRouterLeasePool:
    """Выдаёт имена ключей OpenRouter для первого прохода без эксклюзивного замка на время запроса.

    KeyPool держит ключ занятым весь запрос, поэтому на ключ приходился бы один запрос в полёте.
    Здесь ключ выбирается по кругу среди тех, у кого суточная квота на модель не исчерпана: признак берётся
    из exhausted_pairs (ключ «имя|модель»), то есть из того же словаря, что ведёт _run_pool_tasks.
    Паузу между отправками и окно отправок на ключ соблюдает транспорт (OpenRouterSendScheduler).
    Значения ключей здесь не хранятся: lease несёт только имя переменной.
    """

    def __init__(self, key_names, exhausted_pairs: dict) -> None:
        self._names = list(key_names)
        self._exhausted = exhausted_pairs
        self._lock = threading.Lock()
        self._cursor = 0

    def acquire(self, model: str, tokens: int = 0, timeout: Optional[float] = None) -> KeyLease:
        """Возвращает lease с именем ключа, у которого суточная квота на модель ещё не исчерпана."""
        live = [n for n in self._names if f"{n}|{model}" not in self._exhausted]
        if not live:
            raise AllKeysExhaustedError("Все ключи OpenRouter исчерпали суточную квоту для этой модели.")
        with self._lock:
            name = live[self._cursor % len(live)]
            self._cursor += 1
        return KeyLease(name=name, api_key="")

    def release(self, lease: KeyLease, outcome, model: str, retry_after: Optional[float] = None) -> None:
        """Ничего не делает: паузы и блокировки ведёт транспорт, суточную квоту - exhausted_pairs."""
        return None


def _run_pool_tasks(
    pool: "KeyPool",
    clients: dict[str, "genai.Client"],
    tasks: list,
    run_one,
    lock: "threading.Lock",
    on_done,
    model_for_pool: str,
    max_workers: int,
    exhausted_pairs: Optional[dict] = None,
    on_quota=None,
    per_key_threads: int = 1,
) -> tuple[Optional[int], str]:
    """Выполняет tasks параллельно через пул ключей.

    run_one(client, model, task) -> результат; вызывается с клиентом выданного ключа.
    on_done(task, result) вызывается под общим lock (запись результатов и чекпоинт).
    Возвращает (код, модель): код None - всё выполнено; 3 - дневная квота у всех ключей;
    1 - жёсткая ошибка (новые задания не стартуют, начатые доделываются).
    Значения ключей в логах и исключениях не появляются.
    """
    from concurrent.futures import ThreadPoolExecutor

    state = {"code": None, "model": model_for_pool}
    if exhausted_pairs is None:
        exhausted_pairs = {}
    stop = threading.Event()
    pending = list(tasks)
    pending_lock = threading.Lock()

    def next_task():
        with pending_lock:
            if stop.is_set() or not pending:
                return None
            return pending.pop(0)

    def worker():
        while True:
            task = next_task()
            if task is None:
                return
            model = state["model"]
            try:
                lease: KeyLease = pool.acquire(model, tokens=POOL_TOKENS_PER_REQUEST)
            except AllKeysExhaustedError:
                # Все ключи исчерпали квоту для этой модели: возвращаем задание в начало очереди
                # и выходим; код 3 выставит основной поток.
                with pending_lock:
                    pending.insert(0, task)
                with lock:
                    state["code"] = 3 if state["code"] is None else state["code"]
                stop.set()
                return
            client = clients[lease.name]
            try:
                result = run_one(client, model, task)
                pool.release(lease, Outcome.SUCCESS, model)
                with lock:
                    on_done(task, result)
            except DailyQuotaExceededError as e:
                pool.release(lease, Outcome.DAILY_QUOTA, model)
                with lock:
                    exhausted_pairs[f"{lease.name}|{e.model}"] = _now_iso()
                    if on_quota is not None:
                        on_quota()  # сохранение чекпоинта сразу, под тем же lock
                logging.warning(
                    "Дневной лимит исчерпан для ключа %s, модель %s; ключ выведен на сутки, "
                    "остальные ключи продолжают работу.", lease.name, e.model,
                )
                # Задание не выполнено: возвращаем в очередь, другой ключ его возьмёт.
                with pending_lock:
                    pending.insert(0, task)
            except Exception as e:  # структурная/жёсткая ошибка
                pool.release(lease, Outcome.SERVER_ERROR, model)
                logging.error("Задание не обработано: %s", e)
                with lock:
                    state["code"] = 1
                stop.set()
                return

    # потоков не больше ключей × per_key_threads: у OpenRouter это отправки на ключ в окне, у Gemini по одному
    workers = max(1, min(len(clients) * max(1, per_key_threads), max_workers))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(worker) for _ in range(workers)]
        for f in futures:
            f.result()

    if state["code"] is None and pending:
        # Остались задания, но ключей нет и ошибки не было - это дневная квота всех ключей.
        state["code"] = 3
    return state["code"], state["model"]


def _run_repair_round(
    pool: "KeyPool",
    clients: dict[str, "genai.Client"],
    current_model: str,
    segments: list[Segment],
    results: dict[str, dict],
    exhausted_models: dict[str, str],
    checkpoint_path: str,
    src_hash: str,
    sources_mode: int,
    indices: list[int],
    round_num: int,
    call_batch_fn=call_gemini_batch,
    sentence_index: tuple[list[Sentence], dict[int, Sentence]] | None = None,
    max_workers: int = POOL_MAX_WORKERS,
) -> tuple[Optional[int], str]:
    """Один круг REPAIR по номерам indices (чанки по chunk_repair_indices), параллельно через пул.
    Все чанки круга выполняются до перехода к перепроверке, результаты применяются
    в порядке номеров сегментов. Возвращает (код, модель): None - круг завершён, иначе код
    возврата процесса (3 - квоты исчерпаны, 1 - ошибка вызова)."""
    seg_by_idx = {s.index: s for s in segments}
    repair_chunks = chunk_repair_indices(indices, max_size=125)
    neighbors_window = REPAIR2_CONTEXT_WINDOW if round_num == 2 else CONTEXT_WINDOW

    # Подготовка всех чанков заранее (детерминированно, по порядку номеров).
    prepared = []
    for chunk_num, chunk_indices in enumerate(repair_chunks, start=1):
        chunk_segs = [seg_by_idx[i] for i in chunk_indices]
        first_idx, last_idx = chunk_segs[0].index, chunk_segs[-1].index
        first_pos = next(i for i, s in enumerate(segments) if s.index == first_idx)
        last_pos = next(i for i, s in enumerate(segments) if s.index == last_idx)
        ctx_before = segments[max(0, first_pos - CONTEXT_WINDOW) : first_pos]
        ctx_after = segments[last_pos + 1 : last_pos + 1 + CONTEXT_WINDOW]

        # В промпт уходят английские формулировки проблем, в лог - русские
        issues_en = validate_with_broad_guard(
            {str(i): results[str(i)] for i in chunk_indices}, sources_mode, lang="en"
        )
        chunk_repair_info = {}
        for s in chunk_segs:
            chunk_repair_info[s.index] = {
                "entry": results.get(str(s.index), {}),
                "issues": issues_en.get(str(s.index), []),
                "neighbors": format_neighbors_context(
                    s.index, segments, None, neighbors_window, with_distance=(round_num == 2),
                    sentence_index=sentence_index,
                ),
                "round": round_num,
                "mode": sources_mode,
            }
        prepared.append((chunk_num, chunk_segs, ctx_before, ctx_after, chunk_repair_info, first_idx, last_idx))

    lock = threading.Lock()

    def run_one(client, model, task):
        chunk_num, chunk_segs, ctx_before, ctx_after, info, first_idx, last_idx = task
        logging.info(
            "REPAIR круг %s/2: чанк %s/%s: %s сегментов [%s..%s] (модель: %s)",
            round_num, chunk_num, len(repair_chunks), len(chunk_segs), first_idx, last_idx, model,
        )
        return call_batch_fn(
            client, model, chunk_segs, ctx_before, ctx_after,
            mode=sources_mode, repair_info=info, sentence_index=sentence_index,
        )

    collected: dict[int, dict] = {}

    def on_done(task, repaired_batch):
        # visual_value ремонт не меняет: сохраняем прежнюю оценку
        for idx_str, new_entry in repaired_batch.items():
            old_vv = results.get(idx_str, {}).get("visual_value")
            if old_vv is not None:
                new_entry["visual_value"] = old_vv
        collected[task[0]] = repaired_batch
        results.update(repaired_batch)
        save_checkpoint(checkpoint_path, src_hash, results, exhausted_models)

    code, model_out = _run_pool_tasks(
        pool, clients, prepared, run_one, lock, on_done, current_model, max_workers,
        exhausted_pairs=exhausted_models,
        on_quota=lambda: save_checkpoint(checkpoint_path, src_hash, results, exhausted_models),
    )
    if code is not None:
        logging.error(
            "REPAIR круг %s/2 прерван (код %s). Прогресс сохранён в чекпоинте %s.",
            round_num, code, checkpoint_path,
        )
        save_checkpoint(checkpoint_path, src_hash, results, exhausted_models)
        return code, model_out
    return None, model_out


def summarize_visual_values(entries: dict[str, dict]) -> str:
    """Одна строка для лога: min / медиана / max visual_value и число сегментов в корзинах
    0-19, 20-49, 50-79, 80-100 (чтобы по прогону видеть, не ставит ли модель всем одно и то же)."""
    vals = sorted(e["visual_value"] for e in entries.values() if isinstance(e.get("visual_value"), int))
    if not vals:
        return "visual_value: нет оценок"
    n = len(vals)
    median = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    buckets = [sum(1 for v in vals if lo <= v <= hi) for lo, hi in ((0, 19), (20, 49), (50, 79), (80, 100))]
    return (
        f"visual_value: сегментов {n}, min {vals[0]}, медиана {median:g}, max {vals[-1]}; "
        f"корзины 0-19: {buckets[0]}, 20-49: {buckets[1]}, 50-79: {buckets[2]}, 80-100: {buckets[3]}"
    )


def run_repair_cycle(
    pool: "KeyPool" = None,
    clients: dict[str, "genai.Client"] = None,
    current_model: str = "",
    segments: list[Segment] = None,
    results: dict[str, dict] = None,
    exhausted_models: dict[str, str] = None,
    checkpoint_path: str = "",
    src_hash: str = "",
    sources_mode: int = SOURCES_MIX,
    strict_mode: int = 2,
    output_path: str = "",
    call_batch_fn=call_gemini_batch,
    sentence_index: tuple[list[Sentence], dict[int, Sentence]] | None = None,
    client=None,
    fallback_queue: list[str] | None = None,
) -> int:
    """Выполняет пост-проверку записей, до двух кругов исправления REPAIR через пул ключей
    (круг 2 - только для номеров, оставшихся с нарушениями после круга 1; третьего круга нет),
    логирует статистику источников и сохраняет requests.json.

    Для self-tests (без сети) поддержана прежняя форма вызова: client=... вместо pool/clients.
    Тогда строится пул из одного фиктивного ключа; fallback_queue в пуле не используется.
    """
    if pool is None:
        # Форма для self-tests: один клиент, ключ с условным именем (значение не используется).
        pool = KeyPool(
            [("TEST1", "test-only")],
            rpm_limit=10_000, tpm_limit=10**12, rpd_limit=10**9,
        )
        clients = {"TEST1": client}
    if exhausted_models is None:
        exhausted_models = {}
    # Склейка в предложения - один раз по всему списку (main передаёт готовый индекс)
    if sentence_index is None:
        sentence_index = merge_segments_into_sentences(segments)
    initial_issues = validate_with_broad_guard(results, sources_mode)
    problem_indices = sorted(int(k) for k in initial_issues.keys())
    post_issues_1: dict[str, list[str]] = {}
    post_issues_2: dict[str, list[str]] = {}
    round2_ran = False

    if problem_indices:
        logging.warning(
            "Обнаружены ошибки валидации в %s сегментах. Запускаю повторный запрос (REPAIR)...",
            len(problem_indices),
        )
        code, current_model = _run_repair_round(
            pool, clients, current_model, segments, results, exhausted_models,
            checkpoint_path, src_hash, sources_mode, problem_indices, 1, call_batch_fn,
            sentence_index,
        )
        if code is not None:
            return code

        # Перепроверка только исправленных номеров круга 1
        post_issues_1 = validate_with_broad_guard({str(i): results[str(i)] for i in problem_indices}, sources_mode)

        if post_issues_1:
            round2_indices = sorted(int(k) for k in post_issues_1.keys())
            logging.warning(
                "После круга 1 остались нарушения в %s сегментах. Запускаю круг 2 REPAIR (последний)...",
                len(round2_indices),
            )
            code, current_model = _run_repair_round(
                pool, clients, current_model, segments, results, exhausted_models,
                checkpoint_path, src_hash, sources_mode, round2_indices, 2, call_batch_fn,
                sentence_index,
            )
            if code is not None:
                return code
            round2_ran = True
            # Перепроверка только номеров круга 2
            post_issues_2 = validate_with_broad_guard({str(i): results[str(i)] for i in round2_indices}, sources_mode)

    post_issues = post_issues_2 if round2_ran else post_issues_1

    if round2_ran:
        logging.info(
            "Валидация: проблемных сегментов до повтора: %s, после круга 1: %s, после круга 2: %s",
            len(initial_issues), len(post_issues_1), len(post_issues_2),
        )
    else:
        logging.info(
            "Валидация: проблемных сегментов до повтора: %s, после круга 1: %s, круг 2 не требовался",
            len(initial_issues), len(post_issues_1),
        )

    archive_count = sum(
        1 for e in results.values()
        if e.get("sites") and e["sites"][0] in ("wikimedia", "loc", "nasa")
    )
    stock_count = sum(
        1 for e in results.values()
        if e.get("sites") and e["sites"][0] in ("pexels", "pixabay")
    )
    total_entries = len(results)
    arch_pct = (archive_count / total_entries * 100.0) if total_entries else 0.0
    stock_pct = (stock_count / total_entries * 100.0) if total_entries else 0.0
    logging.info(
        "Источники: архив %s (%.1f%%), сток %s (%.1f%%)",
        archive_count, arch_pct, stock_count, stock_pct,
    )
    logging.info("%s", summarize_visual_values(results))

    ordered = {str(k): results[str(k)] for k in sorted(int(k) for k in results.keys())}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=2)

    if post_issues:
        problem_items = sorted(post_issues.items(), key=lambda x: int(x[0]))
        for idx_str, problems in problem_items[:MAX_NORMALIZE_WARNINGS]:
            msg = f"Сегмент {idx_str}: {'; '.join(problems)}"
            if strict_mode == 1:
                logging.error("%s", msg)
            else:
                logging.warning("%s", msg)

        if len(problem_items) > MAX_NORMALIZE_WARNINGS:
            limit_msg = (
                f"Достигнут лимит отдельных сообщений ({len(problem_items)} сегментов с ошибками) - "
                f"показаны первые {MAX_NORMALIZE_WARNINGS}."
            )
            if strict_mode == 1:
                logging.error("%s", limit_msg)
            else:
                logging.warning("%s", limit_msg)

        summary_msg = (
            f"Остались нарушения валидации в {len(problem_items)} сегментах: "
            f"{sorted(int(k) for k in post_issues.keys())}"
        )
        if strict_mode == 1:
            logging.error("%s", summary_msg)
            logging.error(
                "GENQ_STRICT=1: валидация не пройдена. requests.json записан, "
                "чекпоинт НЕ удалён (%s).", checkpoint_path,
            )
            return 1
        else:
            logging.warning("%s", summary_msg)
            logging.warning(
                "GENQ_STRICT=2: есть нарушения валидации, но включён мягкий режим. "
                "requests.json записан, завершаю с кодом 0.",
            )
            if os.path.isfile(checkpoint_path):
                os.remove(checkpoint_path)
            return 0

    if os.path.isfile(checkpoint_path):
        os.remove(checkpoint_path)

    logging.info("Готово: %s сегментов записано в %s", len(ordered), output_path)
    return 0


# ---------------------------------------------------------------------------
# Разбиение на батчи и self-tests
# ---------------------------------------------------------------------------

def make_batches(
    segments: list[Segment],
    batch_size: int,
    context_window: int,
    min_last_batch_ratio: float = 0.25,
) -> list[tuple[list[Segment], list[Segment], list[Segment]]]:
    """Разбивает сегменты на батчи и добавляет к каждому контекст (соседние
    сегменты до/после), которые передаются модели, но не входят в схему ответа.

    Если последний батч получается совсем маленьким (например 1 сегмент из 1001
    при batch_size=100), сливает его с предыдущим - иначе это отдельный вызов
    Gemini с полным системным промптом ради 1-2 строк, что просто тратит бюджет."""
    n = len(segments)
    boundaries = list(range(0, n, batch_size))

    if len(boundaries) >= 2:
        last_size = n - boundaries[-1]
        min_size = max(context_window, int(batch_size * min_last_batch_ratio))
        if last_size < min_size:
            boundaries.pop()

    batches = []
    for pos, i in enumerate(boundaries):
        end = boundaries[pos + 1] if pos + 1 < len(boundaries) else n
        batch = segments[i:end]
        context_before = segments[max(0, i - context_window) : i]
        context_after = segments[end : end + context_window]
        batches.append((batch, context_before, context_after))
    return batches


