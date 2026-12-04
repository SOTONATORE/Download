from __future__ import annotations

try:
    from .gq_config import *  # noqa: F401,F403
except ImportError:
    from gq_config import *  # noqa: F401,F403

from typing import Optional

try:
    from .gq_config import (
        CONTEXT_AFTER_WORDS,
        CONTEXT_BEFORE_WORDS,
        CONTEXT_WINDOW,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        REPAIR2_CONTEXT_WINDOW,
        SHORT_SEGMENT_MAX_WORDS,
        SHORT_SEGMENT_NOTE,
        Segment,
        intro_seconds_from_env,
        is_intro_segment,
    )
    from .gq_srt import Sentence, merge_segments_into_sentences
except ImportError:
    from gq_config import (
        CONTEXT_AFTER_WORDS,
        CONTEXT_BEFORE_WORDS,
        CONTEXT_WINDOW,
        DEFAULT_MEDIA_MODE,
        DEFAULT_SOURCES_MODE,
        REPAIR2_CONTEXT_WINDOW,
        SHORT_SEGMENT_MAX_WORDS,
        SHORT_SEGMENT_NOTE,
        Segment,
        intro_seconds_from_env,
        is_intro_segment,
    )
    from gq_srt import Sentence, merge_segments_into_sentences

# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _collect_context_sentences(
    sentences: list[Sentence], start: int, step: int, window_words: int
) -> list[Sentence]:
    """Целые предложения от ближайшего к сегменту наружу (step -1 - назад, +1 - вперёд), пока
    сумма слов не достигнет window_words. Предложение, переваливающее за порог, берётся целиком;
    минимум одно предложение, если оно есть. Предложения с пустым текстом пропускаются.
    Возвращает предложения в порядке от ближнего к дальнему."""
    out: list[Sentence] = []
    total = 0
    i = start
    while 0 <= i < len(sentences):
        sen = sentences[i]
        i += step
        if not sen.text:
            continue
        out.append(sen)
        total += sen.word_count
        if total >= window_words:
            break
    return out


def build_segment_block(
    seg: Segment,
    sentences: list[Sentence],
    by_segment: dict[int, Sentence],
    before_words: int = CONTEXT_BEFORE_WORDS,
    after_words: int = CONTEXT_AFTER_WORDS,
) -> str:
    """Блок одного сегмента для пользовательского промпта (без хвостовой пустой строки).
    Не зависит от build_prompt - его же будет использовать REPAIR. sentences/by_segment - результат
    merge_segments_into_sentences по ВСЕМУ списку сегментов (предложение через границу батча
    берётся целиком). Пустые строки (нет Before у первого / After у последнего предложения) не
    печатаются.

    Пустой сегмент: Text = (silence / no text), без маркера >>...<<; если он стоит внутри
    непустого предложения, оно выводится в строке Sentence без маркера."""
    sen = by_segment[seg.index]
    lines = [f"### Segment {seg.index}", f"Timing: {seg.start} --> {seg.end}"]
    # Флаг вступления для модели: печатается только когда порог задан (main); self-test его не видит.
    if INTRO_SECONDS_LIMIT is not None:
        lines.append(f"is_intro: {'true' if is_intro_segment(seg, INTRO_SECONDS_LIMIT) else 'false'}")
    text = " ".join((seg.text or "").split())

    if text:
        a, b = sen.spans[seg.index]
        marked = f"{sen.text[:a]}>>{sen.text[a:b]}<<{sen.text[b:]}"
        lines.append(f"Text (what this segment says): {text}")
        lines.append(f"Sentence: {marked}")
        if len(text.split()) <= SHORT_SEGMENT_MAX_WORDS:
            lines.append(SHORT_SEGMENT_NOTE)
    else:
        lines.append("Text (what this segment says): (silence / no text)")
        if sen.text:
            lines.append(f"Sentence: {sen.text}")

    pos = sen.number - 1
    before = _collect_context_sentences(sentences, pos - 1, -1, before_words)
    after = _collect_context_sentences(sentences, pos + 1, +1, after_words)
    if before:
        lines.append("Before (context only): " + " ".join(x.text for x in reversed(before)))
    if after:
        lines.append("After (context only): " + " ".join(x.text for x in after))
    return "\n".join(lines)


def _repair_round_rule(mode: int) -> str:
    """Дополнительное правило круга 2 REPAIR (только для него), зависит от режима источников."""
    base = (
        "- ROUND 2 ONLY: if the segment is about a specific document, treaty, decree, letter, map, date or "
        "the like, and without it the text gives nothing that a camera can shoot, replace it with a "
        "generalized frame derived from the neighbors (the place and the people, no personal names). "
    )
    if mode == SOURCES_ARCHIVE:
        return base + (
            f"Keep archival sites according to the Mode {SOURCES_ARCHIVE} rules; write a generalized ARCHIVAL query for the "
            "place or era taken from the neighbors, with no personal names and no shot-type words."
        )
    return base + (
        'Set sites = ["pexels", "pixabay"], entity_keywords = [], is_entity = false.'
    )


def build_prompt(
    batch: list[Segment],
    context_before: list[Segment] | None = None,
    context_after: list[Segment] | None = None,
    repair_info: dict[int, dict] | None = None,
    sentence_index: tuple[list[Sentence], dict[int, Sentence]] | None = None,
) -> str:
    """Обычный режим: блоки сегментов строит build_segment_block по sentence_index (результат
    merge_segments_into_sentences по всему списку; без него - запасной вариант: склейка только по
    batch, для вызовов без полного списка вроде preflight). context_before/context_after больше
    не используются ни в обычном режиме, ни в REPAIR (контекст теперь внутри блока сегмента:
    Sentence / Before / After по целым предложениям); параметры оставлены ради совместимости
    сигнатуры. В REPAIR блок каждого сегмента тоже строит build_segment_block по sentence_index
    (посчитан один раз по всему списку сегментов); запасной вариант без него - склейка по batch."""
    lines: list[str] = []

    if sentence_index is None:
        sentence_index = merge_segments_into_sentences(batch)
    sentences, by_segment = sentence_index

    if repair_info:
        lines.append("### Segments that need a response (REPAIR MODE)")
        lines.append(
            "The following segments had validation issues in their previously generated data. "
            "Fix the specific issues listed for each segment."
        )
        lines.append("")
        rep_round = max((int(r.get("round", 1)) for r in repair_info.values()), default=1)
        rep_mode = next((r["mode"] for r in repair_info.values() if r.get("mode")), DEFAULT_SOURCES_MODE)
        junk_list = ", ".join(JUNK_KIND_WORDS)
        if rep_round >= 2:
            lines.append(
                "This is REPAIR ROUND 2 of 2 (the last one): the first attempt did not remove the problems below."
            )
        lines.append("REPAIR RULES:")
        lines.append(
            "- Fix ONLY the listed issues. If an issue is only about sites / entity_keywords / is_entity, "
            "keep scene and queries as they are."
        )
        lines.append(
            f"- If an issue says a shot type is forbidden ({junk_list}): do NOT edit the old queries. "
            "First write a NEW scene from scratch by answering three questions in order, taking the place, "
            "the situation and the participants by the SOURCE LADDER of the system prompt (the words of this "
            "segment, then the Sentence line, then the Before line, then a general view of the place or era); "
            "the After line and the Neighbors entries after the segment are for understanding only and are "
            "NEVER a source for the scene, and this holds wherever the rules below mention neighbors: "
            "(1) WHERE does this happen; (2) WHO is "
            "there (people by role, no personal names when the sites are stock); (3) WHAT of this can a "
            "camera film as a solid, living subject (a building, a hall, a street, a landscape, people, a "
            "vehicle, a physical object) rather than a flat sheet. Only then derive query_narrow, "
            "query_medium and query_broad from that new scene. Flat objects that carry text (paper, page, "
            "sheet, parchment, letter, manuscript, scroll) must not be the main subject of the frame. "
            "The forbidden word AND its near-synonyms or reformulations (sheet, page, leaf, illustration, "
            "print, chart-like, etc.) must not appear in scene or in any of query_narrow / query_medium / "
            "query_broad. Do not just rephrase."
        )
        lines.append("- A date or a number is NEVER shown as a calendar; geopolitics and wars are NEVER shown as a map.")
        lines.append(
            "- For an abstract segment (a date, a number, an assessment, a transition), or one whose text "
            "offers nothing to show except a forbidden shot type, use the generalized "
            "stock shot rule from the system prompt: infer the common visual theme from the neighbors and "
            "write a generic frame (no proper names)."
        )
        lines.append("- Fix sites / entity_keywords issues according to the current sources mode.")
        lines.append(
            "- visual_value: copy the 'Previous visual_value' of each segment unchanged; do NOT re-score, "
            "even when the scene is rewritten."
        )
        if rep_round >= 2:
            lines.append(_repair_round_rule(rep_mode))
        lines.append("")
        for s in batch:
            rep = repair_info.get(s.index, {})
            prev = rep.get("entry", {})
            issues_list = rep.get("issues", [])
            issues_formatted = "\n".join(f"  - {iss}" for iss in issues_list) if issues_list else "  - (no specific issues)"
            neighbors_str = rep.get("neighbors", "(no neighbor context)")

            # Заголовок, Timing, Text, Sentence с маркером, Note и Before/After - как в обычном режиме
            lines.append(build_segment_block(s, sentences, by_segment))
            # Для сегментов с мусорным словом прежний кадр не показываем: модель на нём якорится
            has_junk = any(FORBIDDEN_SHOT_TYPE_CODE in iss for iss in issues_list)
            if not has_junk:
                lines.append(f"Previous scene: {prev.get('scene', '')}")
                lines.append(f"Previous sites: {json.dumps(prev.get('sites', []))}")
                lines.append(f"Previous query_narrow: {prev.get('query_narrow', '')}")
                lines.append(f"Previous query_medium: {prev.get('query_medium', '')}")
                lines.append(f"Previous query_broad: {prev.get('query_broad', '')}")
            # visual_value показываем всегда (и для junk-сегментов): его ремонт не меняет
            lines.append(f"Previous visual_value: {prev.get('visual_value', '')}")
            lines.append("Validation issues to fix:")
            lines.append(issues_formatted)
            lines.append(f"Neighbors (context):\n{neighbors_str}")
            lines.append("Instruction: Fix ONLY the validation issues above; do NOT introduce forbidden words or sites.")
            lines.append("")
        lines.append(
            "SELF-CHECK before answering: make sure that none of scene, query_narrow, query_medium, "
            f"query_broad contains a word from this list: {', '.join(JUNK_KIND_WORDS)}, nor its forms "
            "(plural, hyphenated, compound) or paraphrases."
        )
        lines.append("")
    else:
        lines.append("### Segments that need a response")
        for s in batch:
            lines.append(build_segment_block(s, sentences, by_segment))
            lines.append("")

    return "\n".join(lines)


