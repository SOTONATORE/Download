from __future__ import annotations

import json
import os
import sys
from unittest.mock import patch

try:
    from .gq_checkpoint import checkpoint_path_for, load_checkpoint, save_checkpoint
    from .gq_config import (
        AllModelsQuotaExhaustedError,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        DailyQuotaExceededError,
        OPENROUTER_RESPONSE_SCHEMA,
        Segment,
        build_system_instruction,
        intro_seconds_from_env,
        is_intro_segment,
        parse_media_mode,
        parse_sources_mode,
        parse_strict_mode,
        segment_start_seconds,
    )
    from .gq_errors import _extract_retry_delay_seconds, _extract_status_code, _is_daily_quota_error
    from .gq_llm import call_openrouter_batch, pick_working_model, schema_preflight_check
    from .gq_normalize import (
        _clean_keywords,
        _normalize_entry,
        _parse_visual_value,
        _trim_query_edges,
        fallback_entity_keywords,
        strip_historic_filler,
        strip_unsupported_years,
    )
    from .gq_pool import OpenRouterLeasePool, make_batches, openrouter_sends_per_key, openrouter_thread_count, run_repair_cycle
    from .gq_prompt import build_prompt, build_segment_block
    from .gq_srt import _ends_sentence, merge_segments_into_sentences, parse_srt, source_hash
    from .gq_validate import (
        check_archive_broad_words,
        chunk_repair_indices,
        format_neighbors_context,
        is_archive_named_entry,
        validate_entries,
        validate_with_broad_guard,
    )
except ImportError:
    from gq_checkpoint import checkpoint_path_for, load_checkpoint, save_checkpoint
    from gq_config import (
        AllModelsQuotaExhaustedError,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        DailyQuotaExceededError,
        OPENROUTER_RESPONSE_SCHEMA,
        Segment,
        build_system_instruction,
        intro_seconds_from_env,
        is_intro_segment,
        parse_media_mode,
        parse_sources_mode,
        parse_strict_mode,
        segment_start_seconds,
    )
    from gq_errors import _extract_retry_delay_seconds, _extract_status_code, _is_daily_quota_error
    from gq_llm import call_openrouter_batch, pick_working_model, schema_preflight_check
    from gq_normalize import (
        _clean_keywords,
        _normalize_entry,
        _parse_visual_value,
        _trim_query_edges,
        fallback_entity_keywords,
        strip_historic_filler,
        strip_unsupported_years,
    )
    from gq_pool import OpenRouterLeasePool, make_batches, openrouter_sends_per_key, openrouter_thread_count, run_repair_cycle
    from gq_prompt import build_prompt, build_segment_block
    from gq_srt import _ends_sentence, merge_segments_into_sentences, parse_srt, source_hash
    from gq_validate import (
        check_archive_broad_words,
        chunk_repair_indices,
        format_neighbors_context,
        is_archive_named_entry,
        validate_entries,
        validate_with_broad_guard,
    )

def run_self_tests() -> int:
    """Self-tests без сети: python generate_queries.py --self-test. 0 - все прошли, 1 - есть падения."""
    failures: list[str] = []

    def check(name: str, got, want) -> None:
        ok = got == want
        print(("PASS" if ok else "FAIL") + f"  {name}" + ("" if ok else f"\n      got:  {got!r}\n      want: {want!r}"))
        if not ok:
            failures.append(name)

    def entry(**over) -> dict:
        base = {
            "scene": "A view.", "sites": ["pexels"], "query_narrow": "Topkapi Palace gate",
            "query_medium": "Topkapi Palace", "query_broad": "palace", "type": "image",
            "is_entity": False, "entity_keywords": [], "visual_value": 50,
        }
        base.update(over)
        return base

    saved_warn = _normalize_warn_left[0]
    _normalize_warn_left[0] = 0  # тесты не должны тратить лимит warning
    try:
        # --- годы (E1) ---
        check("years: год не из текста вырезается",
              strip_unsupported_years("Treaty of Sevres in 1920"), ("Treaty of Sevres", 1))
        check("years: год из текста остаётся",
              strip_unsupported_years("Treaty of Sevres 1920", "в 1920 году"), ("Treaty of Sevres 1920", 0))
        check("years: диапазон без текста",
              strip_unsupported_years("trenches 1914-1918"), ("trenches", 1))
        check("years: десятилетие и скобки",
              strip_unsupported_years("Vienna (1900) street early 1920s"), ("Vienna street", 2))
        st: Counter = Counter()
        e = _normalize_entry(entry(query_medium="Vienna 1900", query_narrow="Vienna 1900",
                                   entity_keywords=["Vienna"]), 1, st, None)
        check("years: _normalize_entry режет год и считает", (e["query_medium"], st["_years_cut"]), ("Vienna", 2))

        # --- is_entity / entity_keywords (E2) ---
        st = Counter()
        e = _normalize_entry(entry(is_entity=False, entity_keywords=["Istanbul", "Стамбул"]), 1, st)
        check("ключевые слова есть, Gemini=false -> true",
              (e["is_entity"], e["entity_keywords"], st["_entity_derived"]),
              (True, ["Istanbul", "Стамбул"], 1))

        st = Counter()
        e = _normalize_entry(entry(is_entity=True, entity_keywords=[], query_medium="Topkapi Palace"), 2, st)
        check("пустой список, Gemini=true, medium 'Topkapi Palace' -> fallback",
              (e["is_entity"], e["entity_keywords"], st["_entity_derived"]),
              (True, ["Topkapi Palace"], 0))

        st = Counter()
        e = _normalize_entry(entry(is_entity=True, entity_keywords=[], query_narrow="royal throne room",
                                   query_medium="royal throne room"), 3, st)
        check("пустой список, Gemini=true, 'royal throne room' -> false",
              (e["is_entity"], e["entity_keywords"], st["_entity_derived"]), (False, [], 1))

        st = Counter()
        e = _normalize_entry(entry(is_entity=True, entity_keywords=["  Vienna ", "", "  ", "Вена", "vienna", "Вена", "NATO"]), 4, st)
        check("дубли/пустые чистятся, регистр сохраняется",
              (e["entity_keywords"], e["is_entity"]), (["Vienna", "Вена", "NATO"], True))

        e = _normalize_entry(entry(is_entity=True, entity_keywords=["Vienna"]), 5, Counter())
        check("is_entity=true и список непуст -> без изменений",
              (e["is_entity"], e["entity_keywords"]), (True, ["Vienna"]))

        e = _normalize_entry(entry(is_entity=False, entity_keywords=[], query_medium="crowd street"), 6, Counter())
        check("false и пустой список -> false", (e["is_entity"], e["entity_keywords"]), (False, []))

        # --- fallback_entity_keywords ---
        check("fallback: склейка соседних", fallback_entity_keywords("Topkapi Palace"), ["Topkapi Palace"])
        check("fallback: общие слова пропускаются", fallback_entity_keywords("The Old City Istanbul skyline"), ["Istanbul"])
        check("fallback: одиночное первое слово пропускается", fallback_entity_keywords("Street in Vienna"), ["Vienna"])
        check("fallback: два имени", fallback_entity_keywords("Sultan Abdulmecid II and Istanbul"), ["Sultan Abdulmecid II", "Istanbul"])
        check("fallback: нет имён", fallback_entity_keywords("royal throne room"), [])
        check("fallback: пусто", fallback_entity_keywords(""), [])
        check("fallback: одиночное слово-запрос", fallback_entity_keywords("Vienna"), ["Vienna"])
        check("fallback: одиночное слово-запрос 2", fallback_entity_keywords("Istanbul"), ["Istanbul"])
        check("fallback: Treaty of Sevres", fallback_entity_keywords("Treaty of Sevres"), ["Treaty of Sevres"])
        check("fallback: Battle of Vienna", fallback_entity_keywords("Battle of Vienna"), ["Battle of Vienna"])
        check("fallback: Duke of Wellington", fallback_entity_keywords("Duke of Wellington"), ["Duke of Wellington"])
        check("fallback: Vienna street -> []", fallback_entity_keywords("Vienna street"), [])
        check("fallback: Mehmed VI", fallback_entity_keywords("Mehmed VI"), ["Mehmed VI"])
        check("fallback: Topkapi Palace", fallback_entity_keywords("Topkapi Palace"), ["Topkapi Palace"])
        check("fallback: предлог в конце не включается", fallback_entity_keywords("Treaty of"), [])
        check("fallback: предлог в начале не включается", fallback_entity_keywords("the Sevres treaty gate"), ["Sevres"])
        check("fallback: части через запятую", fallback_entity_keywords("Vienna, Istanbul"), ["Vienna", "Istanbul"])
        check("fallback: части через ;", fallback_entity_keywords("Vienna; Treaty of Sevres"), ["Vienna", "Treaty of Sevres"])
        check("fallback: часть с другими словами", fallback_entity_keywords("Vienna street, Istanbul"), ["Istanbul"])
        check("fallback: первое слово части + имя", fallback_entity_keywords("Street in Vienna, Istanbul"), ["Vienna", "Istanbul"])
        e = _normalize_entry(entry(is_entity=False, entity_keywords=[], sites=["wikimedia", "pexels"],
                                   query_medium="Topkapi Palace"), 7, Counter())
        check("архивный сегмент, is_entity=false, пусто -> true",
              (e["is_entity"], e["entity_keywords"]), (True, ["Topkapi Palace"]))
        e = _normalize_entry(entry(is_entity=False, entity_keywords=[], sites=["pexels", "wikimedia"],
                                   query_medium="Topkapi Palace"), 8, Counter())
        check("стоковый первый сайт, is_entity=false -> false",
              (e["is_entity"], e["entity_keywords"]), (False, []))

        # --- _trim_query_edges (13; восстановлены по докстрингу, см. допущения) ---
        for i, (src, want) in enumerate([
            ("of crowd", "crowd"), ("  crowd  ", "crowd"), (", crowd ;", "crowd"),
            ("crowd of", "crowd"), ("crowd the", "crowd"), ("the Hague", "the Hague"),
            ("The Beatles", "The Beatles"), ("of and in", ""), ("crowd , , street", "crowd, street"),
            ("In The Crowd", "The Crowd"), ("crowd, street.", "crowd, street"),
            ("", ""), ("Treaty of Sevres", "Treaty of Sevres"),
        ], 1):
            check(f"trim {i}: {src!r}", _trim_query_edges(src), want)

        # --- historic (E3) ---
        check("historic: palace", strip_historic_filler("historic palace"), ("palace", 1))
        check("historic: city gate", strip_historic_filler("historic city gate"), ("city gate", 1))
        check("historic: в середине, регистр", strip_historic_filler("Vienna Historic skyline"), ("Vienna skyline", 1))
        check("historic: district нет в тексте -> режется",
              strip_historic_filler("historic district Vienna", "Мы гуляли по Вене"), ("district Vienna", 1))
        check("historic: district есть в тексте -> остаётся",
              strip_historic_filler("historic district Vienna", "the Historic District of Vienna"),
              ("historic district Vienna", 0))
        check("historic: palace не из текста, а district из текста",
              strip_historic_filler("historic palace", "historic district"), ("palace", 1))
        check("historic: historical не трогается", strip_historic_filler("historical palace"), ("historical palace", 0))
        check("historic: без вхождений", strip_historic_filler("Topkapi Palace"), ("Topkapi Palace", 0))
        check("historic: запрос только из слова", strip_historic_filler("historic"), ("", 1))
        st = Counter()
        e = _normalize_entry(entry(query_narrow="historic city gate", query_medium="historic palace",
                                   query_broad="historic palace"), 9, st, None)
        check("historic: _normalize_entry чистит и считает",
              (e["query_narrow"], e["query_medium"], e["query_broad"], st["historic_removed"]),
              ("city gate", "palace", "palace", 1))

        # --- сквозь call_gemini_batch: строка "Нормализация батча" и лимит warning (E3) ---
        import types as _t
        payload = [dict(entry(query_medium="historic palace 1900", query_narrow="historic palace 1900",
                              is_entity=False, entity_keywords=["Vienna"], sites=["bogus"],
                              type="weird"), segment_index=i) for i in range(1, 31)]
        fake = _t.SimpleNamespace(models=_t.SimpleNamespace(
            generate_content=lambda **kw: _t.SimpleNamespace(text=json.dumps(payload))))
        segs = [Segment(i, "0", "1", "text") for i in range(1, 31)]

        class _Cap(logging.Handler):
            def __init__(self):
                super().__init__()
                self.recs = []

            def emit(self, rec):
                self.recs.append((rec.levelno, rec.getMessage()))

        cap = _Cap()
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(cap)
        root.setLevel(logging.INFO)
        _normalize_warn_left[0] = MAX_NORMALIZE_WARNINGS  # реальный счётчик для этого теста
        try:
            call_gemini_batch(fake, "m", segs)
        finally:
            root.removeHandler(cap)
            root.setLevel(old_level)
            _normalize_warn_left[0] = 0
        norm = [m for lv, m in cap.recs if m.startswith("Нормализация батча")]
        check("лог: одна строка нормализации", len(norm), 1)
        line = norm[0] if norm else ""
        check("лог: оба новых счётчика",
              ("вырезано годов: 60" in line, "is_entity выведен из ключевых слов: 30" in line), (True, True))
        check("лог: прежний формат", line.startswith("Нормализация батча [1..30]: исправлено записей 30 из 30, вырезано годов:"), True)
        check("лог: причины (в т.ч. historic_removed)",
              ("; причины: " in line, "historic_removed=30" in line, "sites_empty=30" in line), (True, True, True))
        warns = [m for lv, m in cap.recs if lv == logging.WARNING]
        n_limit_notes = sum(m.startswith("Достигнут лимит") for m in warns)
        check("лимит: отдельных warning ровно MAX_NORMALIZE_WARNINGS",
              len(warns) - n_limit_notes, MAX_NORMALIZE_WARNINGS)
        check("лимит: одно итоговое уведомление о лимите", n_limit_notes, 1)

        # ===================================================================
        # Новые тесты: JUNK_KIND_RE, validate_entries, REPAIR, чанки, режимы
        # ===================================================================

        # 1. JUNK_KIND_RE: границы слов и множественное число
        check("junk_re: documentary не совпадает", bool(JUNK_KIND_RE.search("a documentary film")), False)
        check("junk_re: documentation не совпадает", bool(JUNK_KIND_RE.search("ancient documentation")), False)
        check("junk_re: Maps совпадает", bool(JUNK_KIND_RE.search("Historic Maps of Europe")), True)
        check("junk_re: map в единственном числе", bool(JUNK_KIND_RE.search("a road map")), True)
        check("junk_re: calendar совпадает", bool(JUNK_KIND_RE.search("calendar page")), True)
        check("junk_re: calendars совпадает", bool(JUNK_KIND_RE.search("wall calendars")), True)
        check("junk_re: coat of arms совпадает", bool(JUNK_KIND_RE.search("royal coat of arms")), True)
        check("junk_re: coats of arms совпадает", bool(JUNK_KIND_RE.search("several coats of arms")), True)
        check("junk_re: ID card совпадает", bool(JUNK_KIND_RE.search("driver ID card")), True)
        check("junk_re: ID cards совпадает", bool(JUNK_KIND_RE.search("two id cards")), True)
        check("junk_re: passport совпадает", bool(JUNK_KIND_RE.search("open passport")), True)
        check("junk_re: passports совпадает", bool(JUNK_KIND_RE.search("foreign passports")), True)

        # 2. Динамическая сборка JUNK_KIND_RE и промпта из JUNK_KIND_WORDS (правка 2)
        test_junk_words = JUNK_KIND_WORDS + ("poster",)
        test_re = build_junk_kind_re(test_junk_words)
        test_prompt = build_system_instruction(SOURCES_MIX, junk_words=test_junk_words)
        check("динамический junk: poster найден в test_re", bool(test_re.search("vintage posters on wall")), True)
        check("динамический junk: poster отсутствует в штатном JUNK_KIND_RE", bool(JUNK_KIND_RE.search("vintage posters on wall")), False)
        check("динамический junk: poster присутствует в test_prompt", "poster" in test_prompt, True)

        # 3. validate_entries: проверка полей и слов-типов
        v_entries = {
            "101": entry(scene="A map of London", sites=["pexels"]),
            "102": entry(query_narrow="calendar 1920", sites=["pexels"]),
            "103": entry(query_medium="coat of arms", sites=["pexels"]),
            "104": entry(query_broad="passports", sites=["pexels"]),
            "105": entry(scene="Clean street", query_narrow="street", query_medium="street", query_broad="street"),
        }
        v_res = validate_entries(v_entries, mode=SOURCES_MIX)
        check("validate: 101 scene map", "101" in v_res and any("scene" in s and "map" in s for s in v_res["101"]), True)
        check("validate: 102 query_narrow calendar", "102" in v_res and any("query_narrow" in s and "calendar" in s for s in v_res["102"]), True)
        check("validate: 103 query_medium coat of arms", "103" in v_res and any("query_medium" in s and "coat of arms" in s for s in v_res["103"]), True)
        check("validate: 104 query_broad passports", "104" in v_res and any("query_broad" in s and "passports" in s for s in v_res["104"]), True)
        check("validate: 105 без ошибок", "105" in v_res, False)

        # 4. validate_entries: соответствие sites режимам архив и сток
        v_sites = {
            "201": entry(sites=["pexels", "wikimedia"]),
            "202": entry(sites=["wikimedia", "loc"]),
            "203": entry(sites=["wikimedia", "pexels"]),
            "204": entry(sites=["pexels", "pixabay"]),
            "205": entry(sites=[]),
        }
        res_arch = validate_entries(v_sites, mode=SOURCES_ARCHIVE)
        check("validate режим архив: pexels запрещён", "201" in res_arch and any(f"режиме {SOURCES_ARCHIVE}" in s for s in res_arch["201"]), True)
        check("validate режим архив: wikimedia разрешён", "202" in res_arch, False)
        check("validate список sites пуст", "205" in res_arch and any("список sites пуст" in s for s in res_arch["205"]), True)

        res_stock = validate_entries(v_sites, mode=SOURCES_STOCK)
        check("validate режим сток: wikimedia запрещён", "203" in res_stock and any(f"режиме {SOURCES_STOCK}" in s for s in res_stock["203"]), True)
        check("validate режим сток: pexels разрешён", "204" in res_stock, False)

        # 5. validate_entries: режим 3 и entity_keywords / is_entity (правка 1)
        v_mode3 = {
            "301": entry(sites=["pexels"], is_entity=False, entity_keywords=[]),
            "302": entry(sites=["pexels"], is_entity=False, entity_keywords=["Paris"]),
            "303": entry(sites=["pexels"], is_entity=True, entity_keywords=[]),
            "304": entry(sites=["pexels"], is_entity=True, entity_keywords=["London"]),
        }
        res_m3_ent = validate_entries(v_mode3, mode=SOURCES_STOCK)
        check("validate режим 3: is_entity=false и keywords=[] -> OK", "301" in res_m3_ent, False)
        check("validate режим 3: keywords непустой -> нарушение", "302" in res_m3_ent and any("entity_keywords" in s for s in res_m3_ent["302"]), True)
        check("validate режим 3: is_entity=true при пустом keywords -> нарушение (правка 1)",
              "303" in res_m3_ent and any("is_entity" in s for s in res_m3_ent["303"]), True)
        check("validate режим 3: оба поля нарушены", "304" in res_m3_ent and len(res_m3_ent["304"]) >= 2, True)

        # 6. chunk_repair_indices: разбиение проблемных номеров
        check("чанки: 10 номеров -> 1 запрос", [len(c) for c in chunk_repair_indices(list(range(10)))], [10])
        check("чанки: 125 номеров -> 1 запрос", [len(c) for c in chunk_repair_indices(list(range(125)))], [125])
        check("чанки: 126 номеров -> 2 запроса по 63", [len(c) for c in chunk_repair_indices(list(range(126)))], [63, 63])
        check("чанки: 230 номеров -> 2 запроса по 115", [len(c) for c in chunk_repair_indices(list(range(230)))], [115, 115])
        check("чанки: 300 номеров -> 3 запроса по 100", [len(c) for c in chunk_repair_indices(list(range(300)))], [100, 100, 100])
        check("чанки: пустой список", chunk_repair_indices([]), [])

        # 7. build_system_instruction для каждого режима
        p_mix = build_system_instruction(SOURCES_MIX)
        p_arch = build_system_instruction(SOURCES_ARCHIVE)
        p_stock = build_system_instruction(SOURCES_STOCK)
        _blk_mix = f"MODE {SOURCES_MIX}: MIXED ARCHIVE AND STOCK"
        _blk_arch = f"MODE {SOURCES_ARCHIVE}: ARCHIVE ONLY"
        _blk_stock = f"MODE {SOURCES_STOCK}: STOCK ONLY"
        check("промпт микс: блок микса и только он", (_blk_mix in p_mix, _blk_arch in p_mix, _blk_stock in p_mix), (True, False, False))
        check("промпт архив: блок архива и только он", (_blk_mix in p_arch, _blk_arch in p_arch, _blk_stock in p_arch), (False, True, False))
        check("промпт сток: блок стока и только он", (_blk_mix in p_stock, _blk_arch in p_stock, _blk_stock in p_stock), (False, False, True))
        check("промпт: режим по умолчанию даёт блок микса", build_system_instruction(), p_mix)
        check("промпт: SYSTEM_INSTRUCTION (по умолчанию) = микс", SYSTEM_INSTRUCTION, p_mix)
        check("промпт: неизвестный режим -> запасной блок микса", build_system_instruction(99), p_mix)
        check("промпт: константы режимов (микс 1, архив 2, сток 3), умолчание = микс",
              (SOURCES_MIX, SOURCES_ARCHIVE, SOURCES_STOCK, DEFAULT_SOURCES_MODE), (1, 2, 3, SOURCES_MIX))
        check("промпт архив: в тексте нет упоминаний режима микса/стока",
              ("Mode %d" % SOURCES_STOCK in p_arch, "Mode %d" % SOURCES_MIX in p_arch), (False, False))
        check("промпт микс/сток: ссылка 'unless running in Mode' ведёт на архив",
              all(f"(unless running in Mode {SOURCES_ARCHIVE})." in x for x in (p_mix, p_arch, p_stock)), True)
        check("промпт архив: содержит запрещённые слова", "calendar" in p_arch and "map" in p_arch, True)

        # 7а. Этап 3а: формулировки про контекст соответствуют реальному формату сегмента,
        # в правилах нет конкретных примеров с именами, сюжетами и предметами
        for md, pm in ((SOURCES_MIX, p_mix), (SOURCES_ARCHIVE, p_arch), (SOURCES_STOCK, p_stock)):
            check(f"этап 3а режим {md}: нет устаревших упоминаний чанк-блоков и 'narration text'",
                  [x for x in ("### Context BEFORE", "### Context AFTER", "Context BEFORE/AFTER",
                               "Context BEFORE\" / \"Context AFTER", "Context AFTER sections",
                               "narration text", "Narration text") if x in pm], [])
            check(f"этап 3а режим {md}: описаны строки Sentence / Before / After и маркеры >> <<",
                  all(x in pm for x in ("Sentence", "Before (context only)", "After (context only)", ">>", "<<")), True)
            check(f"этап 3а режим {md}: Neighbors - подписи круга 1 и список по расстоянию круга 2",
                  all(x in pm for x in ("Neighbors (context)", "\"Context BEFORE:\"", "\"Context AFTER:\"", "by distance")), True)
            banned = ["Topkapi", "Mehmed", "Vienna", "Вена", "Топкап", "Дворец", "Villa Magnolia", "San Remo",
                      "Ertu", "Siege of", "old harbor", "wooden desk", "winding", "with pines", "mountains",
                      "Islam", "caliph", "sultan", "monarchy", "palace", "courtyard",
                      "stock market", "video game", "video call", "vintage car",
                      "economy", "factory", "cargo port", "banknotes"]
            pm_low = pm.lower()
            check(f"этап 3а режим {md}: нет имён и сюжетных примеров",
                  [w for w in banned if w.lower() in pm_low], [])
        # те же запретные подстроки - в тексте всех description SEGMENT_ENTRY_SCHEMA
        _descs = [pr.description or "" for pr in SEGMENT_ENTRY_SCHEMA.properties.values()]
        _descs += [pr.items.description or "" for pr in SEGMENT_ENTRY_SCHEMA.properties.values() if pr.items is not None]
        _descs_low = " ".join(_descs).lower()
        check("этап 3а: нет имён и сюжетных примеров в description схемы",
              [w for w in banned if w.lower() in _descs_low], [])
        check("этап 3а: description схемы не пустые у scene/query_narrow (тест не пустой)",
              len(_descs_low) > 200, True)
        # подписи в тексте промпта совпадают с реальным выводом format_neighbors_context
        _nb_t = [Segment(index=i, start="0", end="1", text=f"T{i}") for i in range(1, 6)]
        _nb1 = format_neighbors_context(3, _nb_t, None, 1)
        _nb2 = format_neighbors_context(3, _nb_t, None, 1, with_distance=True)
        check("этап 3а: подписи Neighbors из промпта есть в реальном выводе",
              "Context BEFORE:" in _nb1 and "Context AFTER:" in _nb1 and "Neighbors by distance" in _nb2, True)
        # REPAIR-правило: нет 'narration text', есть ссылка на реальные источники контекста
        _rp = build_prompt(
            [_nb_t[2]],
            repair_info={3: {"entry": {}, "issues": ["forbidden_shot_type: forbidden shot type 'map' in field scene"], "neighbors": "NB", "round": 1, "mode": SOURCES_MIX}},
        )
        check("этап 3а: REPAIR-правило без 'narration text', со ссылкой на Sentence/Neighbors",
              ("narration text" in _rp, "Sentence, Before, After lines and the Neighbors block" in _rp), (False, False))
        # этап 3б (изменён прежний тест: старая ссылка на After/Neighbors как источник сцены заменена лесенкой)
        check("этап 3б: REPAIR круг 1 и 2 ссылаются на лесенку и запрет After, старой формулировки нет",
              [("SOURCE LADDER" in x and "NEVER a source for the scene" in x and "using only the words of this segment and the context" not in x)
               for x in (_rp, build_prompt([_nb_t[2]], repair_info={3: {"entry": {}, "issues": ["forbidden_shot_type: forbidden shot type 'map' in field scene"], "neighbors": "NB", "round": 2, "mode": SOURCES_ARCHIVE}}))], [True, True])

        # 7б. VARIETY: пункт в промпте всех режимов, без людей и имён, на своём месте
        for md, pm in ((SOURCES_MIX, p_mix), (SOURCES_ARCHIVE, p_arch), (SOURCES_STOCK, p_stock)):
            check(f"VARIETY режим {md}: строка 'VARIETY:' ровно один раз", pm.count("VARIETY:"), 1)
            v_start = pm.index("VARIETY: ") + len("VARIETY: ")
            v_item = pm[v_start:pm.index("\n", v_start)]
            v_low = v_item.lower()
            check(f"VARIETY режим {md}: нет people / crowd / reaction",
                  [w for w in ("people", "crowd", "reaction") if w in v_low], [])
            v_caps = []
            for v_sent in re.split(r"(?<=[.;])\s+", v_item):
                for v_word in v_sent.split()[1:]:
                    v_clean = v_word.strip(".,;:()\"'")
                    # ALL-CAPS (MUST) - модальность, а не имя собственное
                    if v_clean[:1].isupper() and not v_clean.isupper():
                        v_caps.append(v_clean)
            check(f"VARIETY режим {md}: нет слов с заглавной (имён собственных)", v_caps, [])
            check(f"VARIETY режим {md}: после 'Do not invent scene details', до 'Always include silent/empty'",
                  pm.index("Do not invent scene details") < pm.index("VARIETY:") < pm.index("Always include silent/empty"), True)


        # 3б: новые правила во всех трёх режимах
        _KEY3B = {'rule1': 'fragments of continuous speech', 'ladder': 'SOURCE LADDER', 'a': 'a) if the words of the segment name something a camera can film', 'b': 'b) otherwise take the place and situation from the whole sentence', 'c': 'c) if the sentence gives too little', 'd_after': 'NEVER a source for the scene', 'e': 'scene is still REQUIRED for every segment in every mode, including REPAIR', 'variety': 'another aspect of the same place or event', 'symbol': 'Do not replace an idea with an object that symbolizes it', 'broad': 'not a portrait of a person', 'broad_soft': 'prefer the setting or place over a portrait of a person'}
        _OLD3B = ['implied by the neighboring segments', 'built from the neighbors', "inferred from neighboring segments' context", 'from the nearest neighbor segments', "segment's narration", '(wide shot, medium shot, close-up, detail)', '2 segments before and 2 segments after', 'derive a general visual theme', 'a static portrait']
        for md, pm in ((SOURCES_MIX, p_mix), (SOURCES_ARCHIVE, p_arch), (SOURCES_STOCK, p_stock)):
            for kn, kv in _KEY3B.items():
                check(f"этап 3б режим {md}: ключевая фраза '{kn}'", kv in pm, True)
            _va = pm.index("VARIETY: ") + 9
            _vi = pm[_va:pm.index("\n", _va)].lower()
            check(f"этап 3б режим {md}: VARIETY без close-up/close up/wide shot/medium shot/detail",
                  re.findall(r"close-up|close up|wide shot|medium shot|\bdetail\b", _vi), [])
            check(f"этап 3б режим {md}: старых формулировок A1-A7 нет", [o for o in _OLD3B if o in pm], [])
            check(f"этап 3б режим {md}: лесенка в тексте один раз", pm.count("SOURCE LADDER (the same"), 1)
            _nw = []
            for _ln in pm[pm.index("SOURCE LADDER (the same"):pm.index("2. sites")].split("\n"):
                for _sent in re.split(r"(?<=[.;:])\s+", _ln):
                    for _w in _sent.split()[1:]:
                        _c = _w.strip(".,;:()\"'")
                        if _c[:1].isupper() and not _c.isupper() and _c not in ("Sentence", "Before", "After"):
                            _nw.append(_c)
            check(f"этап 3б режим {md}: в блоке лесенки нет слов с заглавной (кроме названий строк)", _nw, [])

        # 8. build_prompt: блок REPAIR и соседи
        seg_rep = Segment(42, "00:01:00,000", "00:01:05,000", "Reviewing war maps")
        rep_data = {
            42: {
                "entry": entry(scene="Looking at a map of battles", query_narrow="battle map"),
                "issues": ["forbidden_shot_type: forbidden shot type 'map' in field scene"],
                "neighbors": "  [41] Text: Before\n  [43] Text: After",
            }
        }
        rep_prompt = build_prompt([seg_rep], repair_info=rep_data)
        check("prompt REPAIR: заголовок режима", "REPAIR MODE" in rep_prompt, True)
        check("prompt REPAIR: мусорный сегмент без предыдущей сцены", "Looking at a map of battles" in rep_prompt, False)
        check("prompt REPAIR: содержит проблему", "forbidden shot type 'map' in field scene" in rep_prompt, True)
        check("prompt REPAIR: содержит соседей (текст SRT)", "[41] Text: Before" in rep_prompt, True)

        # 8а. validate_entries(lang="en") и lang по умолчанию
        en_in = {
            "1": entry(scene="A calendar page", sites=["pexels"]),
            "2": entry(sites=["pexels"]),
            "3": entry(sites=["wikimedia"], is_entity=True, entity_keywords=["Rome"]),
            "4": entry(sites=[]),
        }
        en_arch = validate_entries(en_in, mode=SOURCES_ARCHIVE, lang="en")
        en_stock = validate_entries(en_in, mode=SOURCES_STOCK, lang="en")
        ru_arch = validate_entries(en_in, mode=SOURCES_ARCHIVE)
        check("validate en: слово-тип", "forbidden shot type 'calendar' in field scene" in en_arch["1"], True)
        check("validate en: режим архив", f"in mode {SOURCES_ARCHIVE} (archive) stock sites are not allowed: pexels" in en_arch["2"], True)
        check("validate en: режим сток архивные сайты",
              f"in mode {SOURCES_STOCK} (stock) archive sites are not allowed: wikimedia" in en_stock["3"], True)
        check("validate en: режим сток is_entity", f"in mode {SOURCES_STOCK} (stock) is_entity must be false, got: True" in en_stock["3"], True)
        check("validate en: режим сток entity_keywords",
              f"in mode {SOURCES_STOCK} (stock) entity_keywords must be empty, found: ['Rome']" in en_stock["3"], True)
        check("validate en: пустой sites", "sites list is empty" in en_arch["4"], True)
        check("validate ru по умолчанию: слово-тип", "в поле scene запрещённый тип кадра: calendar" in ru_arch["1"], True)
        check("validate ru по умолчанию: режим архив",
              f"в режиме {SOURCES_ARCHIVE} (архив) недопустимы стоковые сайты: pexels" in ru_arch["2"], True)
        check("validate ru по умолчанию: пустой sites", "список sites пуст" in ru_arch["4"], True)
        check("validate: ru и en дают одинаковые номера и число проблем",
              {k: len(v) for k, v in en_stock.items()}, {k: len(v) for k, v in validate_entries(en_in, mode=SOURCES_STOCK).items()})

        # 8б. build_prompt REPAIR: правила, английские проблемы, скрытие прежнего кадра
        seg_a = Segment(57, "00:02:00,000", "00:02:03,000", "In 1920 everything changed")
        seg_b = Segment(58, "00:02:03,000", "00:02:06,000", "The market opened")
        old_a = entry(scene="A historic calendar page", query_narrow="calendar sheet wood",
                      query_medium="calendar sheet", query_broad="calendar")
        old_b = entry(scene="Busy bazaar stalls", sites=["wikimedia"], query_narrow="bazaar stalls old",
                      query_medium="bazaar stalls", query_broad="bazaar")
        iss_en = validate_entries({"57": old_a, "58": old_b}, mode=SOURCES_STOCK, lang="en")
        rep2 = {
            57: {"entry": old_a, "issues": iss_en["57"], "neighbors": "  [56] Text: X"},
            58: {"entry": old_b, "issues": iss_en["58"], "neighbors": "  [57] Text: Z"},
        }
        rp = build_prompt([seg_a, seg_b], repair_info=rep2)
        check("prompt REPAIR: английская проблема", "forbidden shot type 'calendar' in field scene" in rp, True)
        check("prompt REPAIR: нет русских слов проблем", "запрещённый" in rp or "недопустимы" in rp, False)
        check("prompt REPAIR: все слова JUNK_KIND_WORDS", all(w in rp for w in JUNK_KIND_WORDS), True)
        check("prompt REPAIR: фраза про near-synonyms", "near-synonyms" in rp, True)
        check("prompt REPAIR: мусорный сегмент без старой scene", "A historic calendar page" in rp, False)
        check("prompt REPAIR: мусорный сегмент без старых query",
              "calendar sheet wood" in rp or "Previous query_broad: calendar" in rp, False)
        check("prompt REPAIR: мусорный сегмент сохраняет текст и соседей",
              "In 1920 everything changed" in rp and "[56] Text: X" in rp, True)
        check("prompt REPAIR: сегмент только с sites сохраняет старые значения",
              "Busy bazaar stalls" in rp and "Previous query_narrow: bazaar stalls old" in rp, True)

        # 7а. Системный промпт: три вопроса, подсказка про плоские листы, слова из константы
        for md, pm in ((SOURCES_MIX, p_mix), (SOURCES_ARCHIVE, p_arch), (SOURCES_STOCK, p_stock)):
            check(f"системный промпт режим {md}: три вопроса (где / кто / что снимаемое)",
                  all(q in pm for q in ("(1) WHERE", "(2) WHO", "(3) WHAT")), True)
            check(f"системный промпт режим {md}: подсказка про плоские листы с текстом",
                  all(w in pm for w in ("paper", "parchment", "manuscript", "scroll")) and "MAIN subject" in pm, True)
            check(f"системный промпт режим {md}: все слова JUNK_KIND_WORDS из константы",
                  all(w in pm for w in JUNK_KIND_WORDS), True)
            check(f"системный промпт режим {md}: ссылка на ABSTRACT / GENERAL SEGMENTS из правила scene",
                  pm.index("ABSTRACT / GENERAL SEGMENTS") < pm.index("2. sites"), True)
        check("плоские листы не добавлены в валидатор",
              JUNK_KIND_RE.search("old paper scroll letter page parchment manuscript"), None)

        # 8в. format_neighbors_context: только текст SRT, без scene и без значений results
        nb_segs = [Segment(i, "00:00:00,000", "00:00:01,000", f"Text{i}") for i in range(1, 31)]
        nb_res = {str(i): entry(scene=f"SCENE_OF_{i}") for i in range(1, 31)}
        nb1 = format_neighbors_context(15, nb_segs, nb_res, CONTEXT_WINDOW)
        check("neighbors круг 1: текст SRT соседей", "[12] Text: Text12" in nb1 and "[18] Text: Text18" in nb1, True)
        check("neighbors круг 1: окно +-3", "[11]" not in nb1 and "[19]" not in nb1, True)
        check("neighbors круг 1: нет scene", "Scene" not in nb1 and "SCENE_OF" not in nb1, True)
        check("neighbors круг 1: блоки BEFORE/AFTER", "Context BEFORE:" in nb1 and "Context AFTER:" in nb1, True)
        check("константы окон: круг 1 = 3, круг 2 = 10", (CONTEXT_WINDOW, REPAIR2_CONTEXT_WINDOW), (3, 10))
        nb2 = format_neighbors_context(15, nb_segs, nb_res, REPAIR2_CONTEXT_WINDOW, with_distance=True)
        check("neighbors круг 2: нет scene", "Scene" not in nb2 and "SCENE_OF" not in nb2, True)
        check("neighbors круг 2: окно 10",
              "[5]" in nb2 and "[25]" in nb2 and "[4]" not in nb2 and "[26]" not in nb2 and "[15]" not in nb2, True)
        check("neighbors круг 2: ближайшие первыми",
              nb2.index("distance 1 |") < nb2.index("distance 2 |") < nb2.index("distance 10 |"), True)
        check("neighbors круг 2: пометка расстояния и текст SRT",
              "distance 1 | before [14]: Text14" in nb2 and "distance 1 | after [16]: Text16" in nb2, True)
        nb2_edge = format_neighbors_context(1, nb_segs, nb_res, REPAIR2_CONTEXT_WINDOW, with_distance=True)
        check("neighbors круг 2: край файла без before", "before" not in nb2_edge and "after [2]" in nb2_edge, True)

        # 8г. Промпт REPAIR: круг 1 и круг 2 во всех режимах источников
        seg_r2 = Segment(70, "00:03:00,000", "00:03:03,000", "The treaty was signed")
        old_r2 = entry(scene="Treaty on a desk", query_narrow="treaty document", query_medium="treaty document",
                       query_broad="document")
        nb_r2 = format_neighbors_context(15, nb_segs, nb_res, REPAIR2_CONTEXT_WINDOW, with_distance=True)
        for md in SOURCES_MODES:
            iss_r2 = validate_entries({"70": old_r2}, mode=md, lang="en")["70"]
            info1 = {70: {"entry": old_r2, "issues": iss_r2, "neighbors": nb1, "round": 1, "mode": md}}
            info2 = {70: {"entry": old_r2, "issues": iss_r2, "neighbors": nb_r2, "round": 2, "mode": md}}
            pr1 = build_prompt([seg_r2], repair_info=info1)
            pr2 = build_prompt([seg_r2], repair_info=info2)
            check(f"REPAIR круг 1 режим {md}: три вопроса и плоские листы",
                  all(q in pr1 for q in ("WHERE", "WHO", "WHAT", "scroll", "NEW scene")), True)
            check(f"REPAIR круг 1 режим {md}: нет правила круга 2", "ROUND 2" not in pr1, True)
            check(f"REPAIR круг 1 режим {md}: самопроверка в конце блока со словами из константы",
                  "SELF-CHECK" in pr1 and all(w in pr1[pr1.index("SELF-CHECK"):] for w in JUNK_KIND_WORDS), True)
            check(f"REPAIR круг 1 режим {md}: самопроверка после списка сегментов",
                  pr1.index("SELF-CHECK") > pr1.index("### Segment 70"), True)
            check(f"REPAIR круг 2 режим {md}: правило круга 2 и самопроверка", "ROUND 2 ONLY" in pr2 and "SELF-CHECK" in pr2, True)
            check(f"REPAIR круг 2 режим {md}: старая scene мусорного сегмента не показана",
                  "Treaty on a desk" not in pr2 and "Previous query" not in pr2, True)
            check(f"REPAIR круг 2 режим {md}: соседи с расстоянием, без scene",
                  "distance 1 |" in pr2 and "Scene" not in pr2, True)
            if md == SOURCES_ARCHIVE:
                check("REPAIR круг 2 режим архив: архивные sites, без инструкции про сток",
                      "Keep archival sites" in pr2 and 'sites = ["pexels", "pixabay"]' not in pr2
                      and "is_entity = false" not in pr2, True)
            else:
                check(f"REPAIR круг 2 режим {md}: sites = pexels/pixabay, пустые entity_keywords, is_entity=false",
                      'sites = ["pexels", "pixabay"]' in pr2 and "entity_keywords = []" in pr2
                      and "is_entity = false" in pr2, True)

        # 9. Повторный запрос на заглушке (REPAIR cycle):
        # а) Исправление проходит -> код 0, файл записан
        # б) Исправление не проходит, GENQ_STRICT=1 -> код 1, файл записан, чекпоинт не удалён
        # в) Исправление не проходит, GENQ_STRICT=2 -> код 0, файл записан, чекпоинт удалён
        import tempfile
        test_segs = [
            Segment(1, "00:00:00,000", "00:00:02,000", "A soldier stands guard"),
            Segment(2, "00:00:02,000", "00:00:04,000", "Map of the border"),
        ]

        with tempfile.TemporaryDirectory() as td:
            out_file = os.path.join(td, "requests.json")
            cp_file = checkpoint_path_for(out_file)

            # Кейс А: успешное исправление
            with open(cp_file, "w") as f:
                f.write("{}")
            initial_res_a = {
                "1": entry(scene="Soldier standing guard", sites=["pexels"], query_narrow="soldier guard"),
                "2": entry(scene="A military map", sites=["pexels"], query_narrow="military map"),
            }
            def mock_call_success(*args, **kwargs):
                return {
                    "2": entry(scene="A fortress wall at the border", sites=["pexels"],
                               query_narrow="fortress wall border", query_medium="fortress wall", query_broad="fortress")
                }
            code_a = run_repair_cycle(
                client=None, current_model="test-model", fallback_queue=[],
                segments=test_segs, results=initial_res_a, exhausted_models={},
                checkpoint_path=cp_file, src_hash="hash", sources_mode=SOURCES_MIX, strict_mode=1,
                output_path=out_file, call_batch_fn=mock_call_success,
            )
            check("repair mock: успех -> код 0", code_a, 0)
            check("repair mock: успех -> файл записан", os.path.isfile(out_file), True)
            check("repair mock: успех -> чекпоинт удалён", os.path.isfile(cp_file), False)
            with open(out_file) as f:
                saved_data_a = json.load(f)
            check("repair mock: успех -> сегмент 2 исправлен", "fortress wall" in saved_data_a["2"]["scene"], True)

            # Кейс Б: неуспех, strict=1 -> код 1, файл записан, чекпоинт не удалён
            with open(cp_file, "w") as f:
                f.write("{}")
            initial_res_b = {
                "1": entry(scene="Soldier standing guard", sites=["pexels"], query_narrow="soldier guard"),
                "2": entry(scene="A military map", sites=["pexels"], query_narrow="military map"),
            }
            def mock_call_fail(*args, **kwargs):
                # Модель снова вернула слово map
                return {
                    "2": entry(scene="Another strategic map", sites=["pexels"], query_narrow="strategic map")
                }
            code_b = run_repair_cycle(
                client=None, current_model="test-model", fallback_queue=[],
                segments=test_segs, results=initial_res_b, exhausted_models={},
                checkpoint_path=cp_file, src_hash="hash", sources_mode=SOURCES_MIX, strict_mode=1,
                output_path=out_file, call_batch_fn=mock_call_fail,
            )
            check("repair mock: неуспех strict=1 -> код 1", code_b, 1)
            check("repair mock: неуспех strict=1 -> файл записан", os.path.isfile(out_file), True)
            check("repair mock: неуспех strict=1 -> чекпоинт сохранён (не удалён)", os.path.isfile(cp_file), True)

            # Кейс В: неуспех, strict=2 -> код 0, файл записан, чекпоинт удалён
            code_c = run_repair_cycle(
                client=None, current_model="test-model", fallback_queue=[],
                segments=test_segs, results=initial_res_b, exhausted_models={},
                checkpoint_path=cp_file, src_hash="hash", sources_mode=SOURCES_MIX, strict_mode=2,
                output_path=out_file, call_batch_fn=mock_call_fail,
            )
            check("repair mock: неуспех strict=2 -> код 0", code_c, 0)
            check("repair mock: неуспех strict=2 -> файл записан", os.path.isfile(out_file), True)
            check("repair mock: неуспех strict=2 -> чекпоинт удалён", os.path.isfile(cp_file), False)

            # Кейс Г: в call_batch_fn уходят английские проблемы, а лог остаётся русским
            captured: dict = {}
            def mock_call_capture(*args, **kwargs):
                captured.update(kwargs.get("repair_info") or {})
                return {"2": entry(scene="Another strategic map", sites=["pexels"], query_narrow="strategic map")}
            class _ListHandler(logging.Handler):
                def __init__(self):
                    super().__init__()
                    self.msgs: list[str] = []
                def emit(self, record):
                    self.msgs.append(record.getMessage())
            lh = _ListHandler()
            logging.getLogger().addHandler(lh)
            try:
                with open(cp_file, "w") as f:
                    f.write("{}")
                run_repair_cycle(
                    client=None, current_model="test-model", fallback_queue=[],
                    segments=test_segs, results=dict(initial_res_b), exhausted_models={},
                    checkpoint_path=cp_file, src_hash="hash", sources_mode=SOURCES_MIX, strict_mode=2,
                    output_path=out_file, call_batch_fn=mock_call_capture,
                )
            finally:
                logging.getLogger().removeHandler(lh)
            check("repair mock: в call_batch_fn английские проблемы",
                  captured.get(2, {}).get("issues"), ["forbidden_shot_type: forbidden shot type 'map' in field scene",
                                                      "forbidden_shot_type: forbidden shot type 'map' in field query_narrow"])
            check("repair mock: лог по-прежнему русский (Сегмент N: ...)",
                  any(m.startswith("Сегмент 2: в поле scene запрещённый тип кадра: map") for m in lh.msgs), True)

            # Кейс Д: два круга REPAIR на заглушке (число вызовов, итоговые коды, квота и исключение)
            cyc_segs = [Segment(i, "00:00:00,000", "00:00:01,000", "Map of the border" if i == 7 else f"Narration {i}")
                        for i in range(1, 15)]

            def good_entry():
                return entry(scene="A fortress wall at the border", query_narrow="fortress wall border",
                             query_medium="fortress wall", query_broad="fortress")

            def bad_entry():
                return entry(scene="Another strategic map", query_narrow="strategic map")

            def make_results():
                r = {str(s.index): entry(scene="Calm street") for s in cyc_segs}
                r["7"] = entry(scene="A military map", query_narrow="military map")
                return r

            def make_mock(seq, calls):
                def _m(client, model, chunk, cb, ca, mode=SOURCES_MIX, repair_info=None, sentence_index=None):
                    calls.append((model, dict(repair_info or {})))
                    kind = seq[min(len(calls) - 1, len(seq) - 1)]
                    if isinstance(kind, Exception):
                        raise kind
                    return {"7": good_entry() if kind == "good" else bad_entry()}
                return _m

            def run_cyc(seq, strict=1, fallback=None, out=None):
                calls: list = []
                with open(cp_file, "w") as f:
                    f.write("{}")
                exhausted: dict = {}
                code = run_repair_cycle(
                    client=None, current_model="test-model", fallback_queue=list(fallback or []),
                    segments=cyc_segs, results=make_results(), exhausted_models=exhausted,
                    checkpoint_path=cp_file, src_hash="hash", sources_mode=SOURCES_MIX, strict_mode=strict,
                    output_path=out or out_file, call_batch_fn=make_mock(seq, calls),
                )
                return code, calls, exhausted

            root_logger = logging.getLogger()
            saved_level = root_logger.level
            root_logger.setLevel(logging.INFO)
            lh2 = _ListHandler()
            root_logger.addHandler(lh2)
            try:
                # Д1. Исправлено в круге 1 -> круг 2 не вызывается
                if os.path.isfile(out_file):
                    os.remove(out_file)
                code_d1, calls_d1, _ = run_cyc(["good"])
                check("repair 2 круга: исправлено в круге 1 -> код 0", code_d1, 0)
                check("repair 2 круга: исправлено в круге 1 -> один вызов (круг 2 не вызывался)", len(calls_d1), 1)
                check("repair 2 круга: круг 1 помечен round=1", [v["round"] for v in calls_d1[0][1].values()], [1])
                check("repair 2 круга: круг 1 -> соседи без scene и без distance",
                      "Scene" not in calls_d1[0][1][7]["neighbors"] and "distance" not in calls_d1[0][1][7]["neighbors"]
                      and "[6] Text: Narration 6" in calls_d1[0][1][7]["neighbors"], True)
                check("repair 2 круга: лог 'круг 2 не требовался'",
                      any("круг 2 не требовался" in m for m in lh2.msgs), True)

                # Д2. Исправлено в круге 2 -> код 0, файл записан, чекпоинт удалён
                lh2.msgs.clear()
                if os.path.isfile(out_file):
                    os.remove(out_file)
                code_d2, calls_d2, _ = run_cyc(["bad", "good"])
                check("repair 2 круга: исправлено в круге 2 -> код 0", code_d2, 0)
                check("repair 2 круга: исправлено в круге 2 -> два вызова", len(calls_d2), 2)
                check("repair 2 круга: исправлено в круге 2 -> файл записан", os.path.isfile(out_file), True)
                check("repair 2 круга: исправлено в круге 2 -> чекпоинт удалён", os.path.isfile(cp_file), False)
                with open(out_file) as f:
                    saved_d2 = json.load(f)
                check("repair 2 круга: сегмент 7 исправлен кругом 2", "fortress wall" in saved_d2["7"]["scene"], True)
                info_r2 = calls_d2[1][1][7]
                check("repair 2 круга: круг 2 помечен round=2", info_r2["round"], 2)
                check("repair 2 круга: круг 2 -> окно 10, ближайшие первыми, пометка distance, без scene",
                      "distance 6 | before [1]" in info_r2["neighbors"] and "distance 7 | after [14]" in info_r2["neighbors"]
                      and "distance 8 |" not in info_r2["neighbors"]
                      and info_r2["neighbors"].index("distance 1 |") < info_r2["neighbors"].index("distance 2 |")
                      and "Scene" not in info_r2["neighbors"] and "Calm street" not in info_r2["neighbors"], True)
                check("repair 2 круга: лог статистики по кругам",
                      any("после круга 1: 1, после круга 2: 0" in m for m in lh2.msgs), True)
                check("repair 2 круга: по строке REPAIR на чанк в каждом круге",
                      sum(1 for m in lh2.msgs if m.startswith("REPAIR круг 1/2: чанк 1/1: 1 сегментов [7..7]")) == 1
                      and sum(1 for m in lh2.msgs if m.startswith("REPAIR круг 2/2: чанк 1/1: 1 сегментов [7..7]")) == 1, True)
                check("repair 2 круга: строка 'Источники' осталась", any(m.startswith("Источники: архив") for m in lh2.msgs), True)

                # Д3. Не исправлено после круга 2: strict=1 -> код 1, strict=2 -> код 0; не больше двух кругов
                lh2.msgs.clear()
                code_d3, calls_d3, _ = run_cyc(["bad"], strict=1)
                check("repair 2 круга: не исправлено, strict=1 -> код 1", code_d3, 1)
                check("repair 2 круга: не исправлено -> ровно два вызова (третьего круга нет)", len(calls_d3), 2)
                check("repair 2 круга: не исправлено, strict=1 -> файл записан", os.path.isfile(out_file), True)
                check("repair 2 круга: не исправлено, strict=1 -> чекпоинт сохранён", os.path.isfile(cp_file), True)
                check("repair 2 круга: ERROR-строка с номером сегмента",
                      any(m.startswith("Сегмент 7: в поле scene запрещённый тип кадра: map") for m in lh2.msgs), True)
                code_d4, calls_d4, _ = run_cyc(["bad"], strict=2)
                check("repair 2 круга: не исправлено, strict=2 -> код 0", code_d4, 0)
                check("repair 2 круга: не исправлено, strict=2 -> два вызова", len(calls_d4), 2)
                check("repair 2 круга: не исправлено, strict=2 -> файл записан", os.path.isfile(out_file), True)
                check("repair 2 круга: не исправлено, strict=2 -> чекпоинт удалён", os.path.isfile(cp_file), False)

                # Д4. Квота во втором круге: запасная модель, затем код 3
                out_q = os.path.join(td, "out_q.json")
                code_q1, calls_q1, exh_q1 = run_cyc(
                    ["bad", DailyQuotaExceededError("test-model", "quota"), "good"], fallback=["fb-model"], out=out_q)
                check("repair круг 2: квота -> переключение на запасную модель, код 0", code_q1, 0)
                check("repair круг 2: квота -> вызовы test-model, test-model, fb-model",
                      [c[0] for c in calls_q1], ["test-model", "test-model", "fb-model"])
                check("repair круг 2: квота -> модель помечена исчерпанной", "test-model" in exh_q1, True)
                check("repair круг 2: после переключения остаётся round=2", calls_q1[2][1][7]["round"], 2)
                if os.path.isfile(out_q):
                    os.remove(out_q)
                code_q2, calls_q2, _ = run_cyc(
                    ["bad", DailyQuotaExceededError("test-model", "quota")], fallback=[], out=out_q)
                check("repair круг 2: квота без запасных моделей -> код 3", code_q2, 3)
                check("repair круг 2: код 3 -> requests.json не записан", os.path.isfile(out_q), False)
                check("repair круг 2: код 3 -> чекпоинт сохранён", os.path.isfile(cp_file), True)

                # Д5. Исключение во втором круге -> код 1, requests.json не записан, чекпоинт сохранён
                code_x, calls_x, _ = run_cyc(["bad", RuntimeError("boom")], out=out_q)
                check("repair круг 2: исключение -> код 1", code_x, 1)
                check("repair круг 2: исключение -> requests.json не записан", os.path.isfile(out_q), False)
                check("repair круг 2: исключение -> чекпоинт сохранён", os.path.isfile(cp_file), True)
                check("repair круг 2: исключение -> два вызова", len(calls_x), 2)
            finally:
                root_logger.removeHandler(lh2)
                root_logger.setLevel(saved_level)

        # 9. merge_segments_into_sentences: склейка сегментов в предложения
        def _mk(*texts: str) -> list[Segment]:
            return [Segment(i + 1, "00:00:00,000", "00:00:01,000", t) for i, t in enumerate(texts)]

        def _groups(*texts: str) -> list[list[int]]:
            return [x.seg_indices for x in merge_segments_into_sentences(_mk(*texts))[0]]

        # 9а. реальный SRT (result.srt лежит рядом со скриптом или в текущей папке)
        real_srt = next(
            (c for c in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "result.srt"), "result.srt")
             if os.path.isfile(c)),
            None,
        )
        if real_srt is None:
            print("SKIP  merge: result.srt не найден рядом со скриптом - тесты на реальном SRT пропущены")
        else:
            real_sen, real_by = merge_segments_into_sentences(parse_srt(real_srt))
            check("merge real: ровно 41 предложение", len(real_sen), 41)
            check("merge real: сегменты 100-101 склеены", real_by[100] is real_by[101], True)
            check("merge real: предложение 100-101 состоит ровно из них",
                  real_by[100].seg_indices, [100, 101])
            check("merge real: сегменты 117-124 склеены",
                  real_by[117].seg_indices, list(range(117, 125)))
            check("merge real: 125-126 склеены без финальной точки",
                  (real_by[125] is real_by[126], real_by[126].text[-1] in ".?!\u2026"), (True, False))
            check("merge real: не более 48 слов в предложении", max(x.word_count for x in real_sen) <= 48, True)
            check("merge real: не более 8 сегментов в предложении",
                  max(len(x.seg_indices) for x in real_sen) <= 8, True)
            check("merge real: каждый сегмент ровно в одном предложении",
                  sorted(i for x in real_sen for i in x.seg_indices), list(range(1, 127)))
            check("merge real: границы spans соответствуют тексту сегментов",
                  all(
                      x.text[a:b] == next(s.text for s in parse_srt(real_srt) if s.index == i)
                      for x in real_sen for i, (a, b) in x.spans.items()
                  ),
                  True)

        # 9б. многоточие
        check("merge: многоточие + строчная -> склеивает", _groups("He died there\u2026", "of a heart condition."), [[1, 2]])
        check("merge: многоточие + заглавная -> разрывает", _groups("He died there\u2026", "Of course."), [[1], [2]])
        check("merge: три точки + строчная -> склеивает", _groups("He died there...", "of a heart condition."), [[1, 2]])
        check("merge: три точки + заглавная -> разрывает", _groups("He died there...", "Of course."), [[1], [2]])
        check("merge: многоточие в самом конце -> конец", _groups("Well\u2026"), [[1]])
        check("merge: многоточие + открывающая кавычка + заглавная -> разрывает",
              _groups("He died there\u2026", "\"Of course.\""), [[1], [2]])
        check("merge: многоточие, закрывающая кавычка, строчная -> склеивает",
              _groups("He said \"wait\u2026\"", "and left."), [[1, 2]])
        check("merge: многоточие, пустой сегмент, строчная -> склеивает вместе с пустым",
              _groups("He died there\u2026", "", "of a heart condition."), [[1, 2, 3]])

        # 9в. закрывающие кавычка/скобка после знака
        for closer in ['"', "'", "\u00bb", "\u201d", "\u2019", ")", "]"]:
            for mark in [".", "?", "!", "\u2026"]:
                check(f"merge: знак {mark!r} + закрывающий {closer!r} -> конец",
                      _groups(f"He said stop{mark}{closer}", "Then left."), [[1], [2]])
        check("merge: без знака конца - склеивает", _groups("He said", "stop."), [[1, 2]])
        check("merge: запятая - не конец", _groups("He said,", "stop."), [[1, 2]])

        # 9г. пустой сегмент
        check("merge: пустой сегмент внутри предложения не ломает склейку",
              _groups("Hello there", "", "my friend."), [[1, 2, 3]])
        e_sen, e_by = merge_segments_into_sentences(_mk("Hello there", "", "my friend."))
        check("merge: пустая граница start == end, пробелов не добавляет",
              (e_sen[0].text, e_sen[0].spans[2]), ("Hello there my friend.", (11, 11)))
        check("merge: пустой сегмент между предложениями - отдельное предложение с пустым текстом",
              [(x.seg_indices, x.text) for x in merge_segments_into_sentences(_mk("One.", "", "Two."))[0]],
              [([1], "One."), ([2], ""), ([3], "Two.")])
        check("merge: пустой сегмент в начале", _groups("", "Hello."), [[1], [2]])
        check("merge: пустой сегмент в конце после конца предложения", _groups("Hello.", ""), [[1], [2]])
        check("merge: только пустые сегменты", _groups("", ""), [[1], [2]])
        check("merge: пустой список", merge_segments_into_sentences([]), ([], {}))

        # 9д. один сегмент из одного слова
        check("merge: одно слово с точкой", _groups("Sultans."), [[1]])
        check("merge: одно слово без знака", _groups("Sultans"), [[1]])
        check("merge: одно слово склеивается с соседями",
              _groups("A throne for", "Sultans", "and kings."), [[1, 2, 3]])

        # 9е. аббревиатуры и числа в конце сегмента не дают границы
        for abbr in ["Mr.", "Mrs.", "Ms.", "Dr.", "St.", "Jr.", "Sr.", "vs."]:  # "No." - отдельно, ниже
            check(f"merge: {abbr} в конце сегмента - не граница",
                  _groups(f"He met {abbr}", "Smith in town."), [[1, 2]])
            check(f"merge: {abbr} в конце сегмента + заглавная - не граница",
                  _groups(f"He met {abbr}", "Smith. He left."), [[1, 2]])
        check("merge: аббревиатура в скобках - не граница", _groups("(see Mr.)", "Smith."), [[1, 2]])
        check("merge: etc. + строчная - не граница", _groups("flags, drums, etc.", "were carried."), [[1, 2]])
        check("merge: etc. + заглавная - граница", _groups("flags, drums, etc.", "Then it ended."), [[1], [2]])
        check("merge: etc. в самом конце - граница", _groups("flags, drums, etc."), [[1]])
        check("merge: число 1.5 в конце сегмента - не граница", _groups("it grew by 1.5", "percent."), [[1, 2]])
        check("merge: число, разрезанное точкой (1. + 5) - не граница", _groups("it grew by 1.", "5 percent."), [[1, 2]])
        check("merge: год с точкой + заглавная - граница", _groups("He died in 1926.", "Turkey refused."), [[1], [2]])
        check("merge: обычное слово в нижнем регистре no. - граница", _groups("He said no.", "Then left."), [[1], [2]])
        # 9е-1. «No.»: сокращение только перед символом-цифрой
        check("merge: реплика «No.» + «Then left.» - две группы", _groups("No.", "Then left."), [[1], [2]])
        check("merge: «No.» + «5 apples.» - склеивает", _groups("No.", "5 apples."), [[1, 2]])
        check("merge: «No.» + «Five apples.» - две группы", _groups("No.", "Five apples."), [[1], [2]])
        check("merge: «He met No.» + «Smith in town.» - граница (не цифра)",
              _groups("He met No.", "Smith in town."), [[1], [2]])
        check("merge: «No.» + пустой + «5 apples.» - склеивает", _groups("No.", "", "5 apples."), [[1, 2, 3]])
        check("merge: «No.» в самом конце - граница", _groups("No."), [[1]])
        check("merge: «(No.» + «5 apples.» - склеивает", _groups("(No.", "5 apples."), [[1, 2]])

        # 9з. build_segment_block и подключение к build_prompt
        def _blk(texts, i, bw=CONTEXT_BEFORE_WORDS, aw=CONTEXT_AFTER_WORDS):
            segs = _mk(*texts)
            sen, by = merge_segments_into_sentences(segs)
            return build_segment_block(segs[i - 1], sen, by, bw, aw).split("\n")

        check("window: константы 40/25", (CONTEXT_BEFORE_WORDS, CONTEXT_AFTER_WORDS), (40, 25))
        # маркер ровно вокруг своего сегмента
        bl = _blk(["He died there", "of a heart", "condition."], 2)
        check("block: маркер вокруг текста сегмента",
              "Sentence: He died there >>of a heart<< condition." in bl, True)
        bl = _blk(["He died there", "of a heart", "condition."], 1)
        check("block: маркер на первом сегменте предложения", "Sentence: >>He died there<< of a heart condition." in bl, True)
        bl = _blk(["He died there", "of a heart", "condition."], 3)
        check("block: маркер на последнем сегменте предложения", "Sentence: He died there of a heart >>condition.<<" in bl, True)
        bl = _blk(["Hello there", "", "my friend."], 3)
        check("block: маркер при пустом сегменте внутри предложения", "Sentence: Hello there >>my friend.<<" in bl, True)
        check("block: заголовок и тайминг", (bl[0], bl[1]), ("### Segment 3", "Timing: 00:00:00,000 --> 00:00:01,000"))
        check("block: строка Text", bl[2], "Text (what this segment says): my friend.")
        # первое / последнее предложение, пустых строк нет
        bl = _blk(["One two.", "Three four.", "Five six."], 1)
        check("block: у первого предложения нет Before", [x for x in bl if x.startswith("Before")], [])
        check("block: After первого = ближайшие целые предложения",
              [x for x in bl if x.startswith("After")], ["After (context only): Three four. Five six."])
        bl = _blk(["One two.", "Three four.", "Five six."], 3)
        check("block: у последнего предложения нет After", [x for x in bl if x.startswith("After")], [])
        check("block: Before последнего в хронологическом порядке",
              [x for x in bl if x.startswith("Before")], ["Before (context only): One two. Three four."])
        check("block: пустых строк внутри блока нет", all(x.strip() for x in bl), True)
        bl = _blk(["Only one sentence here."], 1)
        check("block: единственное предложение - ни Before, ни After",
              [x for x in bl if x.startswith(("Before", "After"))], [])
        # окно набирается целыми предложениями, может превышать порог
        big = ["x " * 29 + "xx.", "tail one two three four."]   # 30 слов + 5 слов
        bl = _blk(big + ["Mid one.", "Cur seg now."], 4, bw=40)
        bb = next(x for x in bl if x.startswith("Before"))
        check("window: 'Before' переваливает за 40 целиком", len(bb.split(": ", 1)[1].split()), 30 + 5 + 2)
        bl = _blk(["a b c d e f g h i j k l m n o p q r s t u v w x y z a b c d e f g h i j k l m n o p q r s t u v w x y.",
                   "Cur seg now."], 2, bw=40)
        bb = next(x for x in bl if x.startswith("Before"))
        check("window: единственное длинное предложение берётся целиком (минимум одно)", len(bb.split(": ", 1)[1].split()), 51)
        bl = _blk(["S1 a b c d e f g h i.", "S2 a b c d e f g h i.", "S3 a b c d e f g h i.", "S4 a b c d e f g h i.",
                   "S5 a b c d e f g h i.", "Cur seg now."], 6, bw=40)
        bb = next(x for x in bl if x.startswith("Before"))
        check("window: ровно 40 слов - останавливается (S2..S5)", bb.startswith("Before (context only): S2 ") and "S1" not in bb, True)
        bl = _blk(["Cur seg now.", "A b c d e f g h i j.", "K l m n o p q r s t.", "U v w x y z a b c d.",
                   "E f g h i j k l m n.", "O p q r s t u v w x."], 1, aw=25)
        ab = next(x for x in bl if x.startswith("After"))
        check("window: After 25 слов -> три предложения (30 слов, переваливает целиком)", len(ab.split(": ", 1)[1].split()), 30)
        # пустые предложения пропускаются
        bl = _blk(["Left one.", "", "Left two.", "", "Cur seg now."], 5, bw=1)
        check("window: пустые предложения пропущены, берётся ближайшее непустое",
              [x for x in bl if x.startswith("Before")], ["Before (context only): Left two."])
        bl = _blk(["Cur seg now.", "", "", "Next one."], 1, aw=1)
        check("window: пустые предложения после - пропущены",
              [x for x in bl if x.startswith("After")], ["After (context only): Next one."])
        bl = _blk(["", "Cur seg now."], 2)
        check("window: только пустое предложение перед - Before нет", [x for x in bl if x.startswith("Before")], [])
        # Note для коротких сегментов
        for n_words, txt in [(1, "condition."), (2, "Hello there."), (3, "He left early.")]:
            bl = _blk([txt, "Some longer sentence follows here today."], 1)
            check(f"note: сегмент из {n_words} слов - есть Note", SHORT_SEGMENT_NOTE in bl, True)
        bl = _blk(["He left very early.", "Next."], 1)
        check("note: сегмент из 4 слов - нет Note", any(x.startswith("Note:") for x in bl), False)
        check("note: текст дословно",
              SHORT_SEGMENT_NOTE,
              "Note: this fragment is too short to carry a picture on its own; use the setting of the "
              "sentence unless the fragment itself names a specific place, person or object.")
        bl = _blk(["Hello there", "", "my friend."], 2)
        check("block: пустой сегмент - (silence / no text), без маркера и Note",
              (bl[2], any(">>" in x for x in bl), any(x.startswith("Note:") for x in bl)),
              ("Text (what this segment says): (silence / no text)", False, False))
        bl = _blk(["One.", "", "Two."], 2)
        check("block: пустой сегмент между предложениями - Before/After соседей",
              bl[2:], ["Text (what this segment says): (silence / no text)",
                       "Before (context only): One.", "After (context only): Two."])
        # весь блок только на английском (кроме текста сегмента) и без старых меток
        check("block: нет русских символов в служебных строках",
              not re.search("[а-яё]", "\n".join(_blk(["He left very early.", "Next."], 1)), re.I), True)

        # предложение через границу батча: целиком, принадлежит батчу своего сегмента
        bsegs = _mk("He died there", "of a heart", "condition.", "Turkey refused", "to take it.")
        b_idx = merge_segments_into_sentences(bsegs)
        bts = make_batches(bsegs, 2, CONTEXT_WINDOW, min_last_batch_ratio=0.0)
        check("batch: make_batches по-прежнему возвращает тройки",
              [(len(b), len(cb), len(ca)) for b, cb, ca in bts], [(2, 0, 3), (3, 2, 0)])  # хвост из 3 сегментов слит по правилу min_size
        p_b1 = build_prompt(bts[0][0], bts[0][1], bts[0][2], sentence_index=b_idx)
        p_b2 = build_prompt(bts[1][0], bts[1][1], bts[1][2], sentence_index=b_idx)
        check("batch: предложение через границу в первом батче - целиком, маркер на своём сегменте",
              "Sentence: He died there >>of a heart<< condition." in p_b1, True)
        check("batch: во втором батче то же предложение целиком, маркер на сегменте 3",
              "Sentence: He died there of a heart >>condition.<<" in p_b2, True)
        check("batch: сегмент принадлежит только своему батчу",
              ("### Segment 3" in p_b1, "### Segment 3" in p_b2, "### Segment 2" in p_b2), (False, True, False))
        check("batch: старых блоков Context BEFORE/AFTER в обычном режиме нет",
              ("Context BEFORE" in p_b2, "Context AFTER" in p_b2, "\nText: " in p_b2), (False, False, False))
        p_old = build_prompt(bts[1][0], bsegs[:1], bsegs[-1:], repair_info={3: {"entry": {}, "issues": ["x"]}})
        check("batch: в REPAIR-режиме блоков Context BEFORE/AFTER на уровне чанка больше нет",
              ("### Context BEFORE" in p_old, "### Context AFTER" in p_old), (False, False))
        # REPAIR по общему sentence_index: окна по предложениям, старого формата сегмента нет
        rp_ent = {3: {"entry": {"scene": "OLD_SCENE"}, "issues": ["x"], "neighbors": "NB"}}
        p_r3 = build_prompt(bts[1][0][:1], bsegs[:1], bsegs[-1:], repair_info=rp_ent, sentence_index=b_idx)
        check("repair block: предложение через границу батча целиком, маркер на сегменте 3",
              "Sentence: He died there of a heart >>condition.<<" in p_r3, True)
        check("repair block: After - следующее предложение целиком",
              "After (context only): Turkey refused to take it." in p_r3, True)
        check("repair block: нет 'Narration text:' и 'Context BEFORE/AFTER'",
              ("Narration text:" in p_r3, "Context BEFORE" in p_r3, "Context AFTER" in p_r3), (False, False, False))
        check("repair block: Note для короткого сегмента",
              SHORT_SEGMENT_NOTE in p_r3, True)
        check("repair block: Previous scene и Neighbors остались",
              ("Previous scene: OLD_SCENE" in p_r3, "Neighbors (context):\nNB" in p_r3), (True, True))
        # sentence_index доходит до call_batch_fn в обоих кругах
        _si_seen: list = []
        def _m_si(client, model, chunk, cb, ca, mode=SOURCES_MIX, repair_info=None, sentence_index=None):
            _si_seen.append(sentence_index)
            return {"1": entry(scene="Calm street", sites=["pexels"], query_narrow="calm street",
                              query_medium="street", query_broad="street")}
        _si_segs = _mk("Map of the border", "ends here.")
        _si_idx = merge_segments_into_sentences(_si_segs)
        with tempfile.TemporaryDirectory() as _td:
            _o = os.path.join(_td, "r.json")
            run_repair_cycle(
                client=None, current_model="m", fallback_queue=[], segments=_si_segs,
                results={"1": entry(scene="A map", sites=["pexels"], query_narrow="map"), "2": entry(scene="Calm street")},
                exhausted_models={}, checkpoint_path=os.path.join(_td, "c.json"), src_hash="h",
                sources_mode=SOURCES_MIX, strict_mode=2, output_path=_o, call_batch_fn=_m_si, sentence_index=_si_idx,
            )
        check("repair: sentence_index из run_repair_cycle доходит до call_batch_fn без пересчёта",
              len(_si_seen) >= 1 and all(x is _si_idx for x in _si_seen), True)

        if real_srt is not None:
            rsegs = parse_srt(real_srt)
            r_idx = merge_segments_into_sentences(rsegs)
            rb = make_batches(rsegs, DEFAULT_BATCH_SIZE, CONTEXT_WINDOW)
            pr1 = build_prompt(rb[3][0], rb[3][1], rb[3][2], sentence_index=r_idx)
            pr2 = build_prompt(rb[4][0], rb[4][1], rb[4][2], sentence_index=r_idx)
            check("real batch (размер 25): сегмент 100 в батче 4, 101 в батче 5",
                  ("### Segment 100\n" in pr1, "### Segment 101\n" in pr1, "### Segment 101\n" in pr2), (True, False, True))
            check("real batch: предложение 100-101 целиком в обоих батчах",
                  ("<<" in pr1 and r_idx[1][100].text in pr1.replace(">>", "").replace("<<", ""),
                   r_idx[1][101].text in pr2.replace(">>", "").replace("<<", "")), (True, True))
            check("real batch: в блоках нет пустых служебных строк вида 'Before (context only): '",
                  not re.search(r"(Before|After) \(context only\): *$", pr1 + pr2, re.M), True)

        # 9ж. ссылки на предложение и чистота
        l_sen, l_by = merge_segments_into_sentences(_mk("A b", "c.", "D e."))
        check("merge: by_segment ссылается на тот же объект", (l_by[1] is l_sen[0], l_by[2] is l_sen[0], l_by[3] is l_sen[1]), (True, True, True))
        check("merge: номера предложений с 1", [x.number for x in l_sen], [1, 2])
        check("merge: spans", (l_sen[0].text, l_sen[0].spans), ("A b c.", {1: (0, 3), 2: (4, 6)}))
        before = [(s.index, s.text) for s in _mk("A b", "c.")]
        merge_segments_into_sentences(_mk("A b", "c."))
        check("merge: функция не меняет сегменты", [(s.index, s.text) for s in _mk("A b", "c.")], before)

        # 9и. Окна соседей REPAIR расширяются до границ предложений
        class _WarnCap(logging.Handler):
            def __init__(self):
                super().__init__(level=logging.WARNING)
                self.msgs: list[str] = []
            def emit(self, record):
                self.msgs.append(record.getMessage())

        def _nw(segs, tgt, win, with_idx=True):
            sidx = merge_segments_into_sentences(segs) if with_idx else None
            pos = next(i for i, x in enumerate(segs) if x.index == tgt)
            b, a = _neighbor_window(pos, segs, win, sidx, tgt)
            return [x.index for x in b], [x.index for x in a]

        check("константа: REPAIR_MAX_EXPAND_SEGMENTS = 20", REPAIR_MAX_EXPAND_SEGMENTS, 20)
        # 12 сегментов, предложения: [1-4] [5-6] [7-12]
        ns = _mk("a b", "c d", "e f", "g h.", "i j", "k l.", "m n", "o p", "q r", "s t", "u v", "w x.")
        # граница радиуса уже на границе предложения: окно совпадает со старым
        old_b, old_a = _nw(ns, 7, 2, with_idx=False)
        new_b, new_a = _nw(ns, 7, 2)
        check("neighbors-window: сегмент 7, радиус 2 - слева граница совпала, окно как раньше", (old_b, new_b), ([5, 6], [5, 6]))
        check("neighbors-window: справа расширено ровно на недостающие сегменты", (old_a, new_a), ([8, 9], [8, 9, 10, 11, 12]))
        old_b, old_a = _nw(ns, 9, 1, with_idx=False)
        new_b, new_a = _nw(ns, 9, 1)
        check("neighbors-window: сегмент 9, радиус 1 - слева +1 до начала предложения 7..12",
              (old_b, new_b), ([8], [7, 8]))
        check("neighbors-window: сегмент 9, справа расширено до конца предложения",
              (old_a, new_a), ([10], [10, 11, 12]))
        old_b, old_a = _nw(ns, 3, 2, with_idx=False)
        new_b, new_a = _nw(ns, 3, 2)
        check("neighbors-window: слева край файла, справа конец предложения [1-4]",
              (old_b, new_b, old_a, new_a), ([1, 2], [1, 2], [4, 5], [4, 5, 6]))
        # окно не режет предложения: начало окна = начало предложения, конец = конец
        sen_n, by_n = merge_segments_into_sentences(ns)
        bad_cut = []
        for tgt in range(1, 13):
            for win in (1, 2, 3, 10):
                b_, a_ = _nw(ns, tgt, win)
                if b_ and by_n[b_[0]].seg_indices[0] != b_[0]:
                    bad_cut.append((tgt, win, "L"))
                if a_ and by_n[a_[-1]].seg_indices[-1] != a_[-1]:
                    bad_cut.append((tgt, win, "R"))
        check("neighbors-window: окно начинается и кончается на границах предложений", bad_cut, [])
        # формат: круг 2, distance от проверяемого сегмента, в том числе для добавленных
        nb_x = format_neighbors_context(9, ns, None, 1, with_distance=True, sentence_index=(sen_n, by_n))
        check("neighbors-window круг 2: distance 1..3, добавленные сегменты с расстоянием от сегмента 9",
              all(t in nb_x for t in ("distance 1 | before [8]: o p", "distance 2 | before [7]: m n",
                                      "distance 1 | after [10]: s t", "distance 3 | after [12]: w x.")), True)
        check("neighbors-window круг 2: нет distance 4", "distance 4" in nb_x, False)
        nb_c1 = format_neighbors_context(9, ns, None, 1, sentence_index=(sen_n, by_n))
        check("neighbors-window круг 1: блоки BEFORE/AFTER с расширением",
              "Context BEFORE:" in nb_c1 and "[7] Text: m n" in nb_c1 and "[12] Text: w x." in nb_c1, True)
        check("neighbors-window: без sentence_index - прежний вывод",
              format_neighbors_context(9, ns, None, 1) == format_neighbors_context(9, ns, None, 1, sentence_index=None)
              and "[7]" not in format_neighbors_context(9, ns, None, 1), True)
        # предохранитель: текст без пунктуации
        long_segs = _mk(*[f"w{i} x{i}" for i in range(1, 101)])
        wc = _WarnCap()
        logging.getLogger().addHandler(wc)
        try:
            lb, la = _nw(long_segs, 50, 3)
        finally:
            logging.getLogger().removeHandler(wc)
        check("лимит: на сторону добавлено не больше 20 (слева 3+20, справа 3+20)", (len(lb), len(la)), (23, 23))
        check("лимит: окно обрезано ровно по лимиту", (lb[0], la[-1]), (50 - 23, 50 + 23))
        check("лимит: предупреждение в логе (слева и справа)",
              (sum("слева" in m for m in wc.msgs), sum("справа" in m for m in wc.msgs)), (1, 1))
        # реальный SRT: лимит не срабатывает ни для одного сегмента, оба круга
        if real_srt is not None:
            wc = _WarnCap()
            logging.getLogger().addHandler(wc)
            max_add = 0
            try:
                for rs in rsegs:
                    for win in (CONTEXT_WINDOW, REPAIR2_CONTEXT_WINDOW):
                        pos_ = rs.index - rsegs[0].index
                        ob, oa = _neighbor_window(pos_, rsegs, win, None, rs.index)
                        nb_, na_ = _neighbor_window(pos_, rsegs, win, r_idx, rs.index)
                        max_add = max(max_add, len(nb_) - len(ob), len(na_) - len(oa))
            finally:
                logging.getLogger().removeHandler(wc)
            check("real SRT: предупреждений о лимите нет", wc.msgs, [])
            check("real SRT: максимальное добавление на сторону <= 20", max_add <= REPAIR_MAX_EXPAND_SEGMENTS, True)
            print(f"INFO  real SRT: максимум добавленных сегментов на сторону = {max_add}")

        # 9в. Страховка query_broad у архивного сегмента с именем (этап 3в)
        def arch(broad, **over):
            return entry(sites=["wikimedia", "loc"], is_entity=True, entity_keywords=["Mehmed VI"],
                         query_broad=broad, **over)

        def broad_repair_run(res, strict=2):
            """Прогон run_repair_cycle с заглушкой: возвращает (номера в REPAIR по кругам, repair_info кругов)."""
            segs = [Segment(i, "00:00:00,000", "00:00:01,000", f"text {i}") for i in sorted(int(k) for k in res)]
            calls: list[tuple[list[int], dict]] = []

            def mock(client, model, chunk, cb, ca, mode=SOURCES_MIX, repair_info=None, sentence_index=None):
                calls.append(([x.index for x in chunk], repair_info))
                return {str(x.index): res[str(x.index)] for x in chunk}  # модель ничего не меняет

            with tempfile.TemporaryDirectory() as td2:
                out2 = os.path.join(td2, "r.json")
                code2 = run_repair_cycle(
                    client=None, current_model="m", fallback_queue=[], segments=segs, results=dict(res),
                    exhausted_models={}, checkpoint_path=checkpoint_path_for(out2), src_hash="h",
                    sources_mode=SOURCES_MIX, strict_mode=strict, output_path=out2, call_batch_fn=mock,
                )
            return code2, calls

        for w in BROAD_BANNED_WORDS:
            res_w = {"1": arch(f"old {w} sitting"), "2": entry(), "3": arch("palace hall")}
            code_w, calls_w = broad_repair_run(res_w)
            check(f"broad: слово {w} -> в REPAIR только архивный с именем",
                  [c[0] for c in calls_w][:1], [[1]])
        not_hit = ["manual labor", "human figure", "boyfriend", "man-made lake", "portraits of kings",
                   "men at work", "women", "palace hall", "super-man", None]
        for q in not_hit:
            check(f"broad: не срабатывает на {q!r}", check_archive_broad_words({"1": arch(q)}), {})
        for q in ["woman's hat", "woman\u2019s hat", "WOMAN", "Portrait", "the Boy.", "'girl'"]:
            check(f"broad: срабатывает на {q!r}", list(check_archive_broad_words({"1": arch(q)})), ["1"])
        for src in (["pexels", "pixabay"],):
            check("broad: стоковый сегмент с запрещённым словом не затронут",
                  check_archive_broad_words({"1": entry(sites=src, is_entity=True, entity_keywords=["X"],
                                                        query_broad="man portrait")}), {})
        check("broad: архивный без имени не затронут",
              check_archive_broad_words({"1": entry(sites=["wikimedia"], query_broad="royal man")}), {})
        iss_b = check_archive_broad_words({"1": arch("a woman portrait")}, lang="en")["1"][0]
        check("broad: причина на английском с найденными словами",
              ("portrait, woman" in iss_b) and iss_b.isascii(), True)
        # причина доходит до repair_info; сегмент с двумя причинами в REPAIR один раз
        res_d = {"1": arch("man portrait", scene="A map on a desk")}
        code_d, calls_d = broad_repair_run(res_d)
        ids_d = [i for c in calls_d for i in c[0]]
        check("broad: сегмент с двумя причинами не дублируется (круг 1 и 2 по одному разу)", ids_d, [1, 1])
        iss_d = calls_d[0][1][1]["issues"]
        check("broad: в issues и junk-причина, и причина query_broad",
              (len(iss_d), any("query_broad contains" in x for x in iss_d),
               any("forbidden shot type" in x for x in iss_d)), (2, True, True))
        check("broad: без чистых сегментов REPAIR не вызывается",
              broad_repair_run({"1": arch("palace"), "2": entry()})[1], [])
        code_s1, _ = broad_repair_run({"1": arch("man")}, strict=1)
        code_s2, _ = broad_repair_run({"1": arch("man")}, strict=2)
        check("broad: после круга 2 слово осталось -> штатно strict=1 код 1, strict=2 код 0", (code_s1, code_s2), (1, 0))

        # 9г. visual_value: разбор, зажим, ошибки, ремонт, чекпоинт, лог
        import tempfile as _tf
        st_v: Counter = Counter()
        e_v = _normalize_entry(entry(visual_value=85), 1, st_v)
        check("visual_value: валидное проходит, поле последнее", (e_v["visual_value"], list(e_v)[-1]), (85, "visual_value"))
        e_v = _normalize_entry(entry(visual_value=150), 1, st_v)
        check("visual_value: 150 зажимается до 100 + причина в stats", (e_v["visual_value"], st_v["visual_value_clamped"]), (100, 1))
        check("visual_value: -5 -> 0", _normalize_entry(entry(visual_value=-5), 1)["visual_value"], 0)
        check("visual_value: 85.0 -> 85", _normalize_entry(entry(visual_value=85.0), 1)["visual_value"], 85)
        _no_vv = entry()
        del _no_vv["visual_value"]
        for label, bad in (("нет поля", _no_vv), ("None", entry(visual_value=None)), ("строка", entry(visual_value="high")),
                           ("bool", entry(visual_value=True)), ("дробное", entry(visual_value=85.5))):
            try:
                _normalize_entry(bad, 7)
                raised = False
            except ValueError:
                raised = True
            check(f"visual_value: {label} -> ValueError (повтор батча)", raised, True)
        check("visual_value: в required схемы и в REQUIRED_ENTRY_KEYS",
              ("visual_value" in SEGMENT_ENTRY_SCHEMA.required, "visual_value" in REQUIRED_ENTRY_KEYS,
               "visual_value" in SEGMENT_ENTRY_SCHEMA.property_ordering), (True, True, True))
        check("visual_value: правило в системной инструкции", "7. visual_value" in build_system_instruction(SOURCES_MIX), True)
        with _tf.TemporaryDirectory() as td_v:
            out_v = os.path.join(td_v, "r.json")
            segs_v = [Segment(1, "00:00:00,000", "00:00:01,000", "a"), Segment(2, "00:00:01,000", "00:00:02,000", "b")]
            res_v = {"1": entry(visual_value=30), "2": entry(scene="A map", query_narrow="battle map", visual_value=42)}
            prompts_v: list[str] = []

            def mock_v(client, model, chunk, cb, ca, mode=SOURCES_MIX, repair_info=None, sentence_index=None):
                prompts_v.append(build_prompt(chunk, repair_info=repair_info, sentence_index=sentence_index))
                return {"2": entry(scene="A fortress wall", query_narrow="fortress wall", visual_value=99)}

            run_repair_cycle(client=None, current_model="m", fallback_queue=[], segments=segs_v, results=res_v,
                             exhausted_models={}, checkpoint_path=checkpoint_path_for(out_v), src_hash="h",
                             sources_mode=SOURCES_MIX, strict_mode=2, output_path=out_v, call_batch_fn=mock_v)
            with open(out_v) as f_v:
                saved_v = json.load(f_v)
            check("visual_value: REPAIR не меняет прежнюю оценку", (saved_v["1"]["visual_value"], saved_v["2"]["visual_value"], "fortress" in saved_v["2"]["scene"]), (30, 42, True))
            check("visual_value: Previous visual_value в промпте REPAIR", bool(prompts_v) and "Previous visual_value: 42" in prompts_v[0], True)
            # старый чекпоинт (v2) игнорируется
            cp_v = os.path.join(td_v, "old.checkpoint.json")
            with open(cp_v, "w") as f_v:
                json.dump({"source_hash": "h", "schema_version": 2, "results": {"1": entry()}, "exhausted_models": {}}, f_v)
            check("visual_value: чекпоинт v2 без оценок не подхватывается", load_checkpoint(cp_v, "h")[0], {})
        check("visual_value: строка распределения",
              summarize_visual_values({"1": {"visual_value": 0}, "2": {"visual_value": 19}, "3": {"visual_value": 20},
                                       "4": {"visual_value": 80}, "5": {"visual_value": 100}}),
              "visual_value: сегментов 5, min 0, медиана 20, max 100; корзины 0-19: 2, 20-49: 1, 50-79: 0, 80-100: 2")

        # 10. parse_sources_mode и parse_strict_mode (валидация env и CLI)
        check("parse mode: CLI валидный (1 микс), приоритет над env", parse_sources_mode("1", "3"), SOURCES_MIX)
        check("parse mode: env валидный (3 сток)", parse_sources_mode(None, "3"), SOURCES_STOCK)
        check("parse mode: '2' -> архив", parse_sources_mode("2", None), SOURCES_ARCHIVE)
        check("parse mode: '3' -> сток", parse_sources_mode("3", None), SOURCES_STOCK)
        check("parse mode: 2 (int) из env -> архив", parse_sources_mode(None, 2), SOURCES_ARCHIVE)
        check("parse mode: невалидный -> микс", parse_sources_mode("invalid", None), SOURCES_MIX)
        check("parse mode: None -> микс", parse_sources_mode(None, None), SOURCES_MIX)
        check("parse mode: пустая строка -> микс", parse_sources_mode("", None), SOURCES_MIX)
        check("parse mode: '4' и '0' -> микс", (parse_sources_mode("4", None), parse_sources_mode("0", None)), (SOURCES_MIX, SOURCES_MIX))
        check("parse strict: CLI валидный", parse_strict_mode("2", "1"), 2)
        check("parse strict: env валидный", parse_strict_mode(None, "2"), 2)
        check("parse strict: невалидный -> дефолт 2", parse_strict_mode("bad", None), 2)
        check("parse strict: None -> дефолт 2", parse_strict_mode(None, None), 2)

        # 11. MEDIA_MODE: разбор, принудительный тип, подсказка в инструкции
        check("media_mode: None -> 1", parse_media_mode(None), 1)
        check("media_mode: пусто и пробелы -> 1", (parse_media_mode(""), parse_media_mode("  ")), (1, 1))
        check("media_mode: 1/2/3 с пробелами", [parse_media_mode(v) for v in ("1", " 2 ", "3\n")], [1, 2, 3])
        for bad_mm in ("0", "4", "video", "1.0", "1,2", "-1"):
            try:
                parse_media_mode(bad_mm)
                got_mm = "нет ошибки"
            except ValueError as e_mm:
                got_mm = "ошибка" if (repr(bad_mm) in str(e_mm) and "1" in str(e_mm)) else "плохое сообщение"
            check(f"media_mode: мусор {bad_mm!r} -> ошибка", got_mm, "ошибка")
        check("media_mode: режим 2 -> video при ответе image", _normalize_entry(entry(type="image"), 1, media_mode=2)["type"], "video")
        check("media_mode: режим 3 -> image при ответе video", _normalize_entry(entry(type="video"), 1, media_mode=3)["type"], "image")
        check("media_mode: режим 2/3 игнорируют битый type",
              (_normalize_entry(entry(type="gif"), 1, media_mode=2)["type"], _normalize_entry(entry(type="gif"), 1, media_mode=3)["type"]),
              ("video", "image"))
        st_mm = Counter()
        _normalize_entry(entry(type="gif"), 1, st_mm, media_mode=2)
        check("media_mode: режим 2 не пишет type_fixed", st_mm.get("type_fixed", 0), 0)
        check("media_mode: режим 1 оставляет ответ Gemini", _normalize_entry(entry(type="image"), 1)["type"], "image")
        check("media_mode: режим 1 битый type -> video", _normalize_entry(entry(type="gif"), 1)["type"], "video")
        base_si = build_system_instruction(SOURCES_MIX)
        check("media_mode: режим 1 не меняет инструкцию", build_system_instruction(SOURCES_MIX, media_mode=1), base_si)
        check("media_mode: подсказка только в 2/3",
              ("MOVING" in build_system_instruction(SOURCES_MIX, media_mode=2), "STILL" in build_system_instruction(SOURCES_MIX, media_mode=3),
               "MEDIA MODE" in base_si), (True, True, False))

    finally:
        _normalize_warn_left[0] = saved_warn

    print(f"\nИтого: {'все тесты прошли' if not failures else 'ПАДЕНИЯ: ' + ', '.join(failures)}")
    return 1 if failures else 0


