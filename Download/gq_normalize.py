from __future__ import annotations

try:
    from .gq_config import *  # noqa: F401,F403
except ImportError:
    from gq_config import *  # noqa: F401,F403

import logging
import re

try:
    from .gq_config import (
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        EDGE_STRIP_CHARS,
        FORBIDDEN_QUERY_RE,
        JUNK_KIND_RE,
        LEADING_STOP_WORDS,
        MAX_NORMALIZE_WARNINGS,
        MEDIA_MODE_FORCED_TYPE,
        SITES,
        SOURCES_MODES,
        TRAILING_STOP_WORDS,
    )
except ImportError:
    from gq_config import (
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        EDGE_STRIP_CHARS,
        FORBIDDEN_QUERY_RE,
        JUNK_KIND_RE,
        LEADING_STOP_WORDS,
        MAX_NORMALIZE_WARNINGS,
        MEDIA_MODE_FORCED_TYPE,
        SITES,
        SOURCES_MODES,
        TRAILING_STOP_WORDS,
    )

# ---------------------------------------------------------------------------
# Нормализация записей ответа модели
# ---------------------------------------------------------------------------

# Остаток лимита отдельных warning (список - чтобы менять без global).
_normalize_warn_left = [MAX_NORMALIZE_WARNINGS]


def _warn_limited(msg: str, *args) -> None:
    """Warning с общим потолком на запуск, чтобы на 1000+ сегментов лог не заспамился."""
    if _normalize_warn_left[0] <= 0:
        return
    _normalize_warn_left[0] -= 1
    logging.warning(msg, *args)
    if _normalize_warn_left[0] == 0:
        logging.warning(
            "Достигнут лимит отдельных предупреждений нормализации (%s) - дальше только "
            "итоговые счётчики по батчам.", MAX_NORMALIZE_WARNINGS,
        )


def _trim_query_edges(text: str) -> str:
    """Чистит края запроса после вырезания наполнителей.

    В цикле до стабильного результата: обрезает пробелы и ",;:.-" по краям, убирает
    первое слово из LEADING_STOP_WORDS и последнее из TRAILING_STOP_WORDS (без учёта
    регистра). Регистр остальных слов не меняется; результат может стать пустым."""
    # внутри запроса: пробел перед запятой и двойные запятые ("crowd , , street")
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r",(?:\s*,)+", ",", text)
    while True:
        prev = text
        text = text.strip(EDGE_STRIP_CHARS)
        words = text.split(" ")
        if words and words[0].lower() in LEADING_STOP_WORDS:
            words = words[1:]
        if words and words[-1].lower() in TRAILING_STOP_WORDS:
            words = words[:-1]
        text = " ".join(words)
        if text == prev:
            return text


def _strip_forbidden(text: str) -> str:
    """Вырезает слова-наполнители, схлопывает пробелы, обрезает края.

    Если что-то реально вырезано, дополнительно чистит края от висящих предлогов и
    знаков препинания ("footage of crowd" -> "crowd"). Если ничего не вырезано,
    запрос не трогается, кроме схлопывания пробелов (чтобы не портить нормальные)."""
    cut, n_cut = FORBIDDEN_QUERY_RE.subn(" ", text)
    cut = re.sub(r"\s+", " ", cut).strip()
    return _trim_query_edges(cut) if n_cut else cut


# "historic" как наполнитель ("historic palace" -> "palace"). Одиночное слово, не входит в
# FORBIDDEN_QUERY_PHRASES: "historic district" допустимо, если эта пара слов есть в тексте
# сегмента (часть названия). "historical" не затрагивается (граница слова).
_HISTORIC_RE = re.compile(r"\bhistoric\b(?:[\s-]+(?P<next>[^\W\d_]+))?", re.IGNORECASE)


def strip_historic_filler(query: str, segment_text: Optional[str] = None) -> tuple[str, int]:
    """Вырезает слово "historic" из запроса, кроме случая, когда пара "historic <слово>"
    дословно есть в тексте сегмента (без учёта регистра). segment_text=None - режутся все.
    Возвращает (запрос, сколько вхождений вырезано)."""
    if not query:
        return query, 0
    text_l = segment_text.lower() if segment_text else ""
    n_cut = 0

    def _repl(m: re.Match) -> str:
        nonlocal n_cut
        nxt = m.group("next")
        if nxt and re.search(r"\bhistoric[\s-]+" + re.escape(nxt.lower()) + r"\b", text_l):
            return m.group(0)
        n_cut += 1
        return (nxt or "") if nxt else " "

    out = _HISTORIC_RE.sub(_repl, query)
    if not n_cut:
        return query, 0
    out = re.sub(r"\s+", " ", out).strip()
    return _trim_query_edges(out), n_cut


# Годы в запросах: Wikimedia/LOC требуют все слова сразу, выдуманный год даёт пустую выдачу.
# Год допустим, только если он назван в тексте (субтитрах) этого же сегмента.
_YEAR_PAT = r"(?:1[0-9]{3}|20[0-9]{2})"
# Вводные слова перед годом режутся вместе с ним (\"early 1900s\", \"circa 1900\", \"in 1920\").
_YEAR_LEAD_WORDS = (
    "circa", "ca", "around", "about", "early", "late", "mid",
    "in", "from", "since", "until", "by", "before", "after", "during", "between",
)
_YEAR_RE = re.compile(
    r"(?P<pre>(?:\b(?:" + "|".join(_YEAR_LEAD_WORDS) + r")\.?\s+)?)"
    r"(?:"
    # диапазон: 1914-1918 / 1914 - 1918 / 1914-18
    r"(?P<ra>\b" + _YEAR_PAT + r")(?:\s*[-\u2013\u2014]\s*(?P<rb>" + _YEAR_PAT + r")\b|[-\u2013\u2014](?P<rc>\d{2})\b)"
    r"|(?P<dec>\b" + _YEAR_PAT + r")s\b"        # десятилетие: 1920s
    r"|(?P<yr>\b" + _YEAR_PAT + r"\b)"          # одиночный год
    r")",
    re.IGNORECASE,
)
_TEXT_YEAR_RE = re.compile(r"(?<!\d)" + _YEAR_PAT + r"(?!\d)")


def strip_unsupported_years(query: str, segment_text: Optional[str] = None) -> tuple[str, int]:
    """Вырезает из запроса годы (1900), десятилетия (1920s) и диапазоны (1914-1918),
    которых нет в тексте сегмента. Возвращает (очищенный_запрос, сколько_вырезано).

    Год остаётся, только если это же число есть в segment_text. Диапазон остаётся, только
    если в тексте есть оба конца; иначе режется целиком. Десятилетие 1920s проверяется по
    числу 1920. segment_text=None (или пустой) - в тексте лет нет, режутся все. Один
    вырезанный год/десятилетие/диапазон считается за 1. Если что-то вырезано, края чистит
    _trim_query_edges (\"Treaty of Sevres in 1920\" -> \"Treaty of Sevres\"); если нет -
    запрос возвращается как есть."""
    known = set(_TEXT_YEAR_RE.findall(segment_text)) if segment_text else set()
    n_cut = 0

    def _repl(m: re.Match) -> str:
        nonlocal n_cut
        if m.group("ra"):
            end = m.group("rb") or (m.group("ra")[:2] + m.group("rc"))
            keep = m.group("ra") in known and end in known
        else:
            keep = (m.group("dec") or m.group("yr")) in known
        if keep:
            return m.group(0)
        n_cut += 1
        return " "

    cut = _YEAR_RE.sub(_repl, query)
    if not n_cut:
        return query, 0
    cut = re.sub(r"\(\s*\)|\[\s*\]", " ", cut)  # опустевшие скобки: \"Vienna (1900)\"
    cut = re.sub(r"\s+", " ", cut).strip()
    return _trim_query_edges(cut), n_cut


# Общие слова, которые сами по себе не имя собственное (fallback_entity_keywords).
_GENERIC_CAPS_WORDS = frozenset({
    "the", "a", "an", "old", "new", "city", "royal", "ancient", "modern", "great", "grand",
    "national", "imperial", "historic", "historical", "medieval", "classic",
    "central", "main", "public", "traditional", "european", "asian", "inner", "outer",
})


# Маленькие служебные слова, которые не рвут имя в середине ("Treaty of Sevres").
_NAME_CONNECTORS = frozenset({"of", "de", "von", "van", "the"})

# Архивные источники: для них fallback работает и при is_entity=false от Gemini.
_ARCHIVE_SITES = frozenset({"wikimedia", "loc", "nasa"})


def fallback_entity_keywords(query: str) -> list[str]:
    """Имена собственные из query_medium без сети (когда Gemini сказал is_entity=true, или
    is_entity=false при архивном первом сайте, но дал пустой entity_keywords).

    Берутся слова с заглавной буквы, кроме общих (The, Old, City, Royal...); соседние такие
    слова склеиваются в одно имя (\"Topkapi Palace\"). Строчные of / de / von / van / the между
    заглавными словами не рвут цепочку (\"Treaty of Sevres\"); в начале и в конце цепочки они
    не включаются. Общее слово или знак препинания разрывают цепочку. Запрос делится на части
    по запятой и точке с запятой. Первое слово части заглавное по правилам письма, поэтому
    цепочка, начинающаяся с него, считается именем, только если в ней 2+ слов или она
    занимает всю часть (\"Vienna\", \"Mehmed VI\", \"Vienna, Istanbul\"); одиночное первое слово
    части, где есть другие слова (\"Vienna street, Istanbul\"), пропускается.
    Нет имён - пустой список."""
    tokens = (query or "").split()
    n_tok = len(tokens)
    # Границы частей запроса: часть закрывает токен с запятой / точкой с запятой на конце
    # (отдельный токен-разделитель закрывает предыдущую часть).
    part_last = [False] * n_tok
    for i, tok in enumerate(tokens):
        core = tok.rstrip(",;:.")
        if "," in tok[len(core):] or ";" in tok[len(core):]:
            part_last[i] = True
            if not core and i > 0:
                part_last[i - 1] = True
    part_last = [last or i == n_tok - 1 for i, last in enumerate(part_last)]
    names: list[str] = []
    run: list[str] = []
    pending: list[str] = []  # служебные слова после run, ещё не подтверждённые заглавным словом
    run_start = -1
    run_end = -1

    def _flush() -> None:
        nonlocal run, pending, run_start, run_end
        if run:
            at_part_start = run_start == 0 or part_last[run_start - 1]
            whole_part = at_part_start and part_last[run_end]
            skip = at_part_start and len(run) < 2 and not whole_part
            if not skip:
                name = " ".join(run)
                if name.casefold() not in {n.casefold() for n in names}:
                    names.append(name)
        run, pending, run_start, run_end = [], [], -1, -1

    for i, tok in enumerate(tokens):
        word = tok.strip(EDGE_STRIP_CHARS + "()[]\"'")
        ends_run = tok != tok.rstrip(",;:.")  # знак препинания после слова закрывает цепочку
        is_cap = (
            bool(word) and word[0].isupper() and word.casefold() not in _GENERIC_CAPS_WORDS
        )
        if is_cap:
            if not run:
                run_start = i
            run.extend(pending)
            pending = []
            run.append(word)
            run_end = i
            if ends_run:
                _flush()
        elif run and word in _NAME_CONNECTORS and not ends_run:
            pending.append(word)
        else:
            _flush()
    _flush()
    return names


def _clean_keywords(raw) -> list[str]:
    """strip, без нестрок/пустых/дублей (дубли - без учёта регистра, остаётся первое
    написание); регистр самих элементов сохраняется."""
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for kw in raw:
        if not isinstance(kw, str):
            continue
        kw = kw.strip()
        if kw and kw.casefold() not in seen:
            seen.add(kw.casefold())
            out.append(kw)
    return out


def _parse_visual_value(raw, seg_index: int) -> tuple[int, bool]:
    """Разбор visual_value: целое (int, не bool; float допустим только с целым значением).
    Возвращает (значение, зажато_ли). Нечисловое, None, bool, строка, дробное - ValueError, чтобы
    сработал повтор батча (как у других невалидных полей); молча ничего не подставляется.
    Вне 0-100 - зажим в этот диапазон (причина копится в stats как visual_value_clamped)."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Сегмент {seg_index}: visual_value должно быть целым числом, получено {raw!r}")
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError(f"Сегмент {seg_index}: visual_value должно быть целым, получено {raw!r}")
        raw = int(raw)
    clamped = min(100, max(0, raw))
    return clamped, clamped != raw


def _normalize_entry(
    item: dict, seg_index: int, stats: Optional[Counter] = None,
    segment_text: Optional[str] = None, media_mode: int = DEFAULT_MEDIA_MODE,
) -> dict:
    """Детерминированно проверяет и чинит запись сегмента (без новых вызовов Gemini).

    Структурно битая запись (не объект / нет обязательных ключей / нецелое visual_value) - ValueError, чтобы
    сработали ретраи батча. Остальное чинится на месте; причины правок копятся в stats
    (Counter): по каждой причине - число записей, плюс "_entries" - сколько записей
    исправлено хотя бы раз. Замечания без правки идут в stats с префиксом "note:".

    segment_text - субтитры этого сегмента: годы в запросах остаются, только если названы
    в нём (None - вырезаются все). Число вырезанных годов копится в stats["_years_cut"].

    is_entity всегда выводится: bool(entity_keywords после чистки); значение от Gemini
    игнорируется. Пустой список при is_entity=true от Gemini -> fallback_entity_keywords
    по query_medium; то же при is_entity=false, если первый сайт архивный
    (wikimedia / loc / nasa), для стоковых сегментов - как раньше. Случаи, когда итог != ответу Gemini, копятся в stats["_entity_derived"]."""
    if not isinstance(item, dict):
        raise ValueError(f"Сегмент {seg_index}: запись ответа не объект: {str(item)[:200]}")
    missing = [k for k in REQUIRED_ENTRY_KEYS if k not in item]
    if missing:
        raise ValueError(f"Сегмент {seg_index}: в записи нет обязательных полей {missing}")

    fixes: list[str] = []
    notes: list[str] = []

    # visual_value: обязательное целое; нечисловое -> ValueError (повтор батча), вне 0-100 -> зажим
    visual_value, vv_clamped = _parse_visual_value(item["visual_value"], seg_index)
    if vv_clamped:
        fixes.append("visual_value_clamped")
        _warn_limited("Сегмент %s: visual_value %r вне 0-100 - зажал до %s.",
                      seg_index, item["visual_value"], visual_value)

    # sites: только значения из SITES, без дублей, порядок сохраняется
    raw_sites = item["sites"] if isinstance(item["sites"], list) else []
    sites: list[str] = []
    for site in raw_sites:
        if site in SITES and site not in sites:
            sites.append(site)
    if not sites:
        sites = ["pexels", "pixabay"]
        fixes.append("sites_empty")
        _warn_limited("Сегмент %s: пустой/невалидный sites %r - поставил %s.", seg_index, item["sites"], sites)
    elif sites != raw_sites:
        fixes.append("sites_cleaned")

    # запросы: вырезаем слова-наполнители
    scene = item["scene"].strip() if isinstance(item["scene"], str) else ""
    queries: dict[str, Optional[str]] = {}
    years_cut = 0
    for key in ("query_narrow", "query_medium", "query_broad"):
        raw = item[key]
        if raw is None and key == "query_broad":
            queries[key] = None
            continue
        if not isinstance(raw, str):
            raw = ""
        if FORBIDDEN_QUERY_RE.search(raw):
            fixes.append("forbidden_words_removed")
        cleaned, n_hist = strip_historic_filler(_strip_forbidden(raw), segment_text)
        if n_hist:
            fixes.append("historic_removed")
        cleaned, n_years = strip_unsupported_years(cleaned, segment_text)
        if n_years:
            years_cut += n_years
            fixes.append("unsupported_years_removed")
        queries[key] = cleaned

    narrow, medium, broad = queries["query_narrow"], queries["query_medium"], queries["query_broad"]
    if not narrow or not medium:
        if not narrow and not medium:
            narrow, n_hist = strip_historic_filler(_strip_forbidden(scene), segment_text)
            if n_hist:
                fixes.append("historic_removed")
            narrow, n_years = strip_unsupported_years(narrow, segment_text)
            medium = narrow
            years_cut += n_years
            if not narrow:
                raise ValueError(f"Сегмент {seg_index}: пусты query_narrow, query_medium и scene")
        elif not narrow:
            narrow = medium
        else:
            medium = narrow
        fixes.append("narrow_medium_empty")
        _warn_limited("Сегмент %s: пустой query_narrow/query_medium - подставил замену.", seg_index)
    if broad is not None and not broad:
        broad = None
        fixes.append("broad_emptied")

    # entity_keywords - главное поле; is_entity выводится из него (ответ Gemini игнорируется)
    gemini_is_entity = item["is_entity"]
    raw_keywords = item["entity_keywords"]
    keywords = _clean_keywords(raw_keywords)
    if keywords != raw_keywords:
        fixes.append("keywords_cleaned")
    if not keywords and (gemini_is_entity is True or sites[0] in _ARCHIVE_SITES):
        keywords = fallback_entity_keywords(medium)
        if keywords:
            fixes.append("keywords_fallback")
    is_entity = bool(keywords)
    entity_derived = is_entity is not gemini_is_entity

    # type: режимы 2/3 (MEDIA_MODE) принудительно задают тип независимо от ответа Gemini
    # (единственное место); режим 1 - как раньше: валидация и запасная ветка.
    if media_mode in MEDIA_MODE_FORCED_TYPE:
        seg_type = MEDIA_MODE_FORCED_TYPE[media_mode]
    else:
        seg_type = item["type"]
        if seg_type not in ("image", "video"):
            _warn_limited("Сегмент %s: недопустимый type %r - поставил 'video'.", seg_index, seg_type)
            seg_type = "video"
            fixes.append("type_fixed")

    if stats is not None:
        for reason in set(fixes):
            stats[reason] += 1
        for note in set(notes):
            stats[note] += 1
        if fixes:
            stats["_entries"] += 1
        if years_cut:
            stats["_years_cut"] += years_cut
        if entity_derived:
            stats["_entity_derived"] += 1

    return {
        "scene": scene,
        "sites": sites,
        "query_narrow": narrow,
        "query_medium": medium,
        "query_broad": broad,
        "type": seg_type,
        "is_entity": is_entity,
        "entity_keywords": keywords,
        "visual_value": visual_value,
    }


