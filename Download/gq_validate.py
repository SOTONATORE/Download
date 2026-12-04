from __future__ import annotations

try:
    from .gq_config import *  # noqa: F401,F403
except ImportError:
    from gq_config import *  # noqa: F401,F403

import re

try:
    from .gq_config import (
        CONTEXT_WINDOW,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        FORBIDDEN_QUERY_RE,
        JUNK_KIND_RE,
        MEDIA_MODE_FORCED_TYPE,
        REPAIR_MAX_EXPAND_SEGMENTS,
        REQUIRED_ENTRY_KEYS,
        SOURCES_MODES,
        Segment,
    )
    from .gq_prompt import build_segment_block
    from .gq_srt import Sentence
except ImportError:
    from gq_config import (
        CONTEXT_WINDOW,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        FORBIDDEN_QUERY_RE,
        JUNK_KIND_RE,
        MEDIA_MODE_FORCED_TYPE,
        REPAIR_MAX_EXPAND_SEGMENTS,
        REQUIRED_ENTRY_KEYS,
        SOURCES_MODES,
        Segment,
    )
    from gq_prompt import build_segment_block
    from gq_srt import Sentence

# ---------------------------------------------------------------------------
# Валидация записей и подготовка повторного запроса
# ---------------------------------------------------------------------------

# Машинный код запрещённого типа кадра: по нему решается, мусорный ли сегмент (has_junk в промпте REPAIR).
FORBIDDEN_SHOT_TYPE_CODE = "forbidden_shot_type"


def _collect_entry_issues(
    entry: dict, mode: int, rx_check: re.Pattern
) -> list[tuple[str, str]]:
    """Собирает проблемы одной записи как пары (текст_ru, текст_en): русский - для лога,
    английский - для промпта REPAIR. Условия проверки заданы в одном месте."""
    archive_sites = frozenset({"wikimedia", "loc", "nasa"})
    stock_sites = frozenset({"pexels", "pixabay"})
    found_issues: list[tuple[str, str]] = []

    # 1. Запрещённые слова-типы в полях scene, query_narrow, query_medium, query_broad
    for field in ("scene", "query_narrow", "query_medium", "query_broad"):
        val = entry.get(field)
        if val and isinstance(val, str):
            found = rx_check.findall(val)
            if found:
                words_uniq = ", ".join(sorted(set(w.lower() for w in found)))
                found_issues.append((
                    f"в поле {field} запрещённый тип кадра: {words_uniq}",
                    f"{FORBIDDEN_SHOT_TYPE_CODE}: forbidden shot type '{words_uniq}' in field {field}",
                ))

    # 2. Соответствие sites режиму
    sites = entry.get("sites") or []
    if not sites:
        found_issues.append(("список sites пуст", "sites list is empty"))
    else:
        if mode == SOURCES_ARCHIVE:
            stock_present = ", ".join(x for x in sites if x in stock_sites)
            if stock_present:
                found_issues.append((
                    f"в режиме {SOURCES_ARCHIVE} (архив) недопустимы стоковые сайты: {stock_present}",
                    f"in mode {SOURCES_ARCHIVE} (archive) stock sites are not allowed: {stock_present}",
                ))
        elif mode == SOURCES_STOCK:
            arch_present = ", ".join(x for x in sites if x in archive_sites)
            if arch_present:
                found_issues.append((
                    f"в режиме {SOURCES_STOCK} (сток) недопустимы архивные сайты: {arch_present}",
                    f"in mode {SOURCES_STOCK} (stock) archive sites are not allowed: {arch_present}",
                ))

    # 3. Режим 3: is_entity != false ИЛИ entity_keywords непустой
    if mode == SOURCES_STOCK:
        is_ent = entry.get("is_entity", False)
        kw = entry.get("entity_keywords") or []
        if is_ent is not False:
            found_issues.append((
                f"в режиме {SOURCES_STOCK} (сток) is_entity должен быть false, получено: {is_ent}",
                f"in mode {SOURCES_STOCK} (stock) is_entity must be false, got: {is_ent}",
            ))
        if kw:
            found_issues.append((
                f"в режиме {SOURCES_STOCK} (сток) entity_keywords должен быть пустым, найдено: {kw}",
                f"in mode {SOURCES_STOCK} (stock) entity_keywords must be empty, found: {kw}",
            ))

    return found_issues


def validate_entries(
    entries: dict[str, dict],
    mode: int,
    junk_re: Optional[re.Pattern] = None,
    lang: str = "ru",
) -> dict[str, list[str]]:
    """Пост-проверка записей сегментов на соблюдение ограничений режима и запрещённых типов кадра.
    Возвращает словарь {номер_сегмента: [описания_проблем]}. lang="ru" (по умолчанию) - тексты
    для лога, lang="en" - те же проблемы по-английски для промпта REPAIR."""
    rx_check = junk_re if junk_re is not None else JUNK_KIND_RE
    pos = 1 if lang == "en" else 0
    issues: dict[str, list[str]] = {}

    for idx_str, entry in entries.items():
        seg_issues = [pair[pos] for pair in _collect_entry_issues(entry, mode, rx_check)]
        if seg_issues:
            issues[idx_str] = seg_issues

    return issues


# Страховка для query_broad (этап 3в): у архивного сегмента с именем каскад при пустом архиве
# падает на query_broad, и слова portrait/man/woman/boy/girl дают студийный портрет не по теме.
# Набор слов фиксирован: формы (portraits, men, women) и составные не считаются.
BROAD_BANNED_WORDS = ("portrait", "man", "woman", "boy", "girl")
# Целое слово без учёта регистра. Слева и справа не допускаются буква/цифра/подчёркивание и дефис
# (man-made, manual, human, boyfriend не срабатывают). Апостроф (обычный и типографский) границу
# слова не нарушает: "woman's" и "woman\u2019s" - это слово woman.
BROAD_BANNED_RE = re.compile(
    r"(?<![\w-])(" + "|".join(BROAD_BANNED_WORDS) + r")(?![\w-])", re.IGNORECASE
)


def is_archive_named_entry(entry: dict) -> bool:
    """Архивный сегмент с именем: первый сайт архивный (как в _normalize_entry и в статистике
    источников: sites[0] in wikimedia/loc/nasa) И entity_keywords непустой (is_entity выводится
    из него же). Стоковый первый сайт или пустые entity_keywords - не такой сегмент."""
    sites = entry.get("sites")
    kw = entry.get("entity_keywords")
    if not isinstance(sites, list) or not sites or sites[0] not in _ARCHIVE_SITES:
        return False
    return isinstance(kw, list) and any(isinstance(k, str) and k.strip() for k in kw)


def check_archive_broad_words(entries: dict[str, dict], lang: str = "ru") -> dict[str, list[str]]:
    """Страховка кодом после ответа модели: если сегмент архивный с именем и в query_broad есть
    слово из BROAD_BANNED_WORDS, возвращает проблему (формат как у validate_entries). query_broad
    не меняется, слова не вычищаются; остальные сегменты не затрагиваются."""
    issues: dict[str, list[str]] = {}
    for idx_str, entry in entries.items():
        if not is_archive_named_entry(entry):
            continue
        broad = entry.get("query_broad")
        if not isinstance(broad, str) or not broad:
            continue
        found = sorted({m.group(1).lower() for m in BROAD_BANNED_RE.finditer(broad)})
        if not found:
            continue
        words = ", ".join(found)
        if lang == "en":
            issues[idx_str] = [
                f"query_broad contains the word '{words}', which is not allowed in query_broad of an "
                f"archive segment with a named entity; rewrite query_broad without any of: "
                f"{', '.join(BROAD_BANNED_WORDS)}"
            ]
        else:
            issues[idx_str] = [
                f"в query_broad архивного сегмента с именем запрещённое слово: {words}"
            ]
    return issues


def validate_with_broad_guard(
    entries: dict[str, dict], mode: int, junk_re: Optional[re.Pattern] = None, lang: str = "ru",
) -> dict[str, list[str]]:
    """validate_entries + check_archive_broad_words в один словарь {номер: [проблемы]}.
    Сегмент с обеими причинами попадает один раз (причины склеиваются), поэтому в REPAIR он
    не дублируется."""
    issues = validate_entries(entries, mode, junk_re, lang)
    for idx_str, extra in check_archive_broad_words(entries, lang).items():
        issues.setdefault(idx_str, []).extend(extra)
    return issues


def chunk_repair_indices(indices: list[int], max_size: int = 125) -> list[list[int]]:
    """Разбивает список индексов для повторного запроса (REPAIR) поровну:
    при n <= 125 - один запрос, иначе k = ceil(n/125) запросов по ~n/k."""
    n = len(indices)
    if n == 0:
        return []
    if n <= max_size:
        return [indices]
    k = math.ceil(n / max_size)
    chunk_size = math.ceil(n / k)
    chunks = []
    for i in range(0, n, chunk_size):
        chunks.append(indices[i : i + chunk_size])
    return chunks


def _neighbor_window(
    pos: int,
    segments: list[Segment],
    window: int,
    sentence_index: tuple[list[Sentence], dict[int, Sentence]] | None,
    target_idx: int = 0,
) -> tuple[list[Segment], list[Segment]]:
    """Окно соседей вокруг позиции pos: сегменты в радиусе +-window, расширенные в обе стороны до
    границ целых предложений (по sentence_index: первый сегмент предложения для левого края,
    последний - для правого). Добавлено не более REPAIR_MAX_EXPAND_SEGMENTS сегментов на сторону;
    при срабатывании лимита окно режется по нему и пишется предупреждение. Без sentence_index
    расширения нет (прежнее поведение). Возвращает (before, after) в хронологическом порядке."""
    start = max(0, pos - window)
    end = min(len(segments), pos + 1 + window)  # не включительно
    if sentence_index is not None:
        _, by_segment = sentence_index
        pos_of = {sg.index: i for i, sg in enumerate(segments)}
        if start < pos:
            sen = by_segment.get(segments[start].index)
            first = pos_of.get(sen.seg_indices[0]) if sen else None
            if first is not None and first < start:
                new_start = max(first, start - REPAIR_MAX_EXPAND_SEGMENTS)
                if new_start > first:
                    logging.warning(
                        "REPAIR: окно соседей сегмента %s слева обрезано по лимиту расширения (%s сегментов), "
                        "предложение не доведено до начала.", target_idx, REPAIR_MAX_EXPAND_SEGMENTS,
                    )
                start = new_start
        if end - 1 > pos:
            sen = by_segment.get(segments[end - 1].index)
            last = pos_of.get(sen.seg_indices[-1]) if sen else None
            if last is not None and last > end - 1:
                new_last = min(last, end - 1 + REPAIR_MAX_EXPAND_SEGMENTS)
                if new_last < last:
                    logging.warning(
                        "REPAIR: окно соседей сегмента %s справа обрезано по лимиту расширения (%s сегментов), "
                        "предложение не доведено до конца.", target_idx, REPAIR_MAX_EXPAND_SEGMENTS,
                    )
                end = new_last + 1
    return segments[start:pos], segments[pos + 1 : end]


def format_neighbors_context(
    target_idx: int,
    segments: list[Segment],
    results: Optional[dict[str, dict]] = None,
    window: int = CONTEXT_WINDOW,
    with_distance: bool = False,
    sentence_index: tuple[list[Sentence], dict[int, Sentence]] | None = None,
) -> str:
    """Форматирует контекст соседей +-window для блока REPAIR. Источник - ТОЛЬКО текст SRT:
    scene и любые значения из results не показываются (параметр results оставлен ради
    совместимости вызовов и не используется). with_distance=False (круг 1): блоки Context
    BEFORE / AFTER. with_distance=True (круг 2): компактный список, ближайшие первыми, у каждого
    соседа пометка distance N; дальние соседи идут как фон.
    sentence_index (по всему списку сегментов): окно +-window расширяется до границ целых
    предложений (см. _neighbor_window); distance считается от проверяемого сегмента, в том числе
    для добавленных. Без sentence_index окно строго +-window, как раньше."""
    pos = None
    for i, s in enumerate(segments):
        if s.index == target_idx:
            pos = i
            break
    if pos is None:
        return "(no neighbor context available)"

    def _txt(s: Segment) -> str:
        return " ".join((s.text or "").split()) or "(empty)"

    before, after = _neighbor_window(pos, segments, window, sentence_index, target_idx)

    lines = []
    if with_distance:
        # before[-d] - сосед слева на расстоянии d, after[d-1] - сосед справа на расстоянии d
        for d in range(1, max(len(before), len(after)) + 1):
            if d <= len(before):
                s = before[-d]
                lines.append(f"  distance {d} | before [{s.index}]: {_txt(s)}")
            if d <= len(after):
                s = after[d - 1]
                lines.append(f"  distance {d} | after [{s.index}]: {_txt(s)}")
        if lines:
            lines.insert(
                0,
                f"Neighbors by distance (nearest first; distance 1-{CONTEXT_WINDOW} is the immediate "
                f"surroundings, farther ones are background):",
            )
    else:
        if before:
            lines.append("Context BEFORE:")
            for s in before:
                lines.append(f"  [{s.index}] Text: {_txt(s)}")
        if after:
            lines.append("Context AFTER:")
            for s in after:
                lines.append(f"  [{s.index}] Text: {_txt(s)}")
    return "\n".join(lines) if lines else "(no neighbors)"


