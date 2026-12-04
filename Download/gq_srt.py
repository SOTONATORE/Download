from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

try:
    from .gq_config import Segment
except ImportError:
    from gq_config import Segment

# ---------------------------------------------------------------------------
# SRT parsing
# ---------------------------------------------------------------------------

SRT_BLOCK_RE = re.compile(
    r"(?P<index>\d+)\s*\n"
    r"(?P<start>\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(?P<end>\d{2}:\d{2}:\d{2}[,.]\d{3})[^\n]*\n"
    r"(?P<text>.*?)(?=\n\s*\n\d+\s*\n|\Z)",
    re.DOTALL,
)


def parse_srt(path: str) -> list[Segment]:
    with open(path, "r", encoding="utf-8-sig") as f:
        raw = f.read()

    raw = raw.replace("\r\n", "\n").strip() + "\n\n"

    segments: list[Segment] = []
    for m in SRT_BLOCK_RE.finditer(raw):
        idx = int(m.group("index"))
        text = m.group("text").strip()
        text = re.sub(r"<[^>]+>", "", text)  # убрать теги форматирования типа <i>
        text = re.sub(r"\{[^}]*\}", "", text)  # убрать ASS-теги типа {\an8}
        text = re.sub(r"\s+", " ", text).strip()
        segments.append(
            Segment(index=idx, start=m.group("start"), end=m.group("end"), text=text)
        )

    if not segments:
        raise ValueError(f"Не удалось распарсить ни одного сегмента из {path}")

    segments.sort(key=lambda s: s.index)

    seen: set[int] = set()
    duplicates: set[int] = set()
    for s in segments:
        if s.index in seen:
            duplicates.add(s.index)
        seen.add(s.index)

    if duplicates:
        raise ValueError(
            f"В SRT обнаружены дублирующиеся номера сегментов: {sorted(duplicates)}. "
            f"Похоже на повреждённый файл - генерация запросов остановлена."
        )

    expected = set(range(segments[0].index, segments[-1].index + 1))
    missing = expected - seen
    if missing:
        raise ValueError(
            f"В SRT отсутствуют номера сегментов: {sorted(missing)} (диапазон "
            f"{segments[0].index}..{segments[-1].index}, распарсено {len(segments)} из "
            f"{len(expected)}). Похоже на повреждённый/не до конца распарсенный файл - "
            f"генерация запросов остановлена, requests.json не создаётся."
        )

    return segments


def source_hash(segments: list[Segment]) -> str:
    """Хэш содержимого сегментов - чтобы не применить чекпоинт от другого SRT-файла."""
    h = hashlib.sha256()
    for s in segments:
        h.update(f"{s.index}|{s.start}|{s.end}|{s.text}".encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Склейка сегментов в предложения (только данные; в промпт и в main пока не подключена)
# ---------------------------------------------------------------------------

# Знаки, которыми может кончаться предложение (многоточие «...» из трёх точек тоже
# заканчивается на "." и отдельно распознаётся в _ends_sentence).
SENTENCE_END_CHARS = ".?!\u2026"
# Закрывающие кавычки/скобки, которые могут стоять ПОСЛЕ знака конца: He said "stop." / (so.)
SENTENCE_CLOSERS = "\"'\u00bb\u201d\u2019)]"
# Открывающие кавычки/скобки в начале следующего сегмента: их пропускаем при проверке заглавной.
SENTENCE_OPENERS = "\"'\u00ab\u201c\u2018\u201e(["
# Сокращения, после точки которых предложение НЕ заканчивается (сравнение регистрозависимое,
# чтобы "no." в конце обычной фразы осталось концом предложения). "No." остаётся в наборе, но
# _ends_sentence обрабатывает его отдельно: оно сокращение только перед цифрой.
NO_BREAK_ABBREVIATIONS = frozenset(
    {"Mr.", "Mrs.", "Ms.", "Dr.", "St.", "No.", "Jr.", "Sr.", "vs."}
)
# "etc." - особый случай: может и закончить предложение, поэтому точка после неё считается
# продолжением только если следующий сегмент начинается со строчной буквы.
LOWERCASE_CONTINUES_ABBREVIATIONS = frozenset({"etc."})


@dataclass
class Sentence:
    number: int                         # порядковый номер предложения, с 1
    seg_indices: list[int]              # Segment.index входящих сегментов, по порядку
    text: str                           # полный текст (тексты сегментов через один пробел)
    spans: dict[int, tuple[int, int]]   # Segment.index -> (start, end) внутри text; text[start:end] = текст сегмента

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def _strip_closers(text: str) -> str:
    return text.rstrip(SENTENCE_CLOSERS + " ")


def _ends_sentence(text: str, next_text: Optional[str]) -> bool:
    """Заканчивается ли предложение на этом сегменте. text - непустой нормализованный текст
    сегмента, next_text - текст следующего НЕпустого сегмента (None, если его нет)."""
    core = _strip_closers(text)
    if not core or core[-1] not in SENTENCE_END_CHARS:
        return False
    nxt = next_text.lstrip(SENTENCE_OPENERS + " ") if next_text else ""

    if core.endswith("\u2026") or core.endswith("..."):
        # Многоточие - конец только перед заглавной буквой; перед строчной (и перед цифрой,
        # знаком и т.п.) это продолжение фразы. В самом конце текста - конец.
        return next_text is None or nxt[:1].isupper()

    if core[-1] in "?!":
        return True

    # Остался случай "."
    token = core.split()[-1].lstrip(SENTENCE_OPENERS)
    if token == "No.":
        # «No.» - сокращение (номер) только перед цифрой («No.» + «5 apples.»); слово-число
        # («Five apples.») цифрой не считается, там граница; реплика «No.» - тоже граница.
        return not re.match(r"\d", nxt)
    if token in NO_BREAK_ABBREVIATIONS:
        return False
    if token in LOWERCASE_CONTINUES_ABBREVIATIONS:
        return not nxt[:1].islower()
    if re.search(r"\d\.$", token) and nxt[:1].isdigit():
        # число, разрезанное между сегментами: "1." + "5 percent"
        return False
    return True


def merge_segments_into_sentences(
    segments: list[Segment],
) -> tuple[list[Sentence], dict[int, Sentence]]:
    """Склеивает сегменты SRT в предложения. Чистая функция: без сети и без побочных эффектов,
    вызывается один раз по всему списку (до разбиения на батчи).

    Возвращает (sentences, by_segment): список предложений по порядку и словарь
    Segment.index -> Sentence, в которое входит сегмент (ссылка на тот же объект).

    Правила конца предложения см. _ends_sentence. Дополнительно:
    - последнее предложение без финального знака - тоже предложение;
    - пустой сегмент никогда не разрывает предложение: если предложение открыто, пустой
      сегмент входит в него с пустой границей (start == end, пробел в текст не добавляется);
      если открытого предложения нет (начало файла или тишина между предложениями), пустой
      сегмент образует отдельное предложение с text == \"\", чтобы не примешиваться к соседям;
    - тексты сегментов перед склейкой нормализуются (пробелы схлопываются)."""
    texts = [" ".join((s.text or "").split()) for s in segments]

    # next_nonempty[i] - текст ближайшего непустого сегмента строго после i
    next_nonempty: list[Optional[str]] = [None] * len(segments)
    upcoming: Optional[str] = None
    for i in range(len(segments) - 1, -1, -1):
        next_nonempty[i] = upcoming
        if texts[i]:
            upcoming = texts[i]

    sentences: list[Sentence] = []
    by_segment: dict[int, Sentence] = {}
    current: Optional[Sentence] = None

    for i, seg in enumerate(segments):
        t = texts[i]
        if not t:
            if current is None:
                lone = Sentence(len(sentences) + 1, [seg.index], "", {seg.index: (0, 0)})
                sentences.append(lone)
                by_segment[seg.index] = lone
            else:
                pos = len(current.text)
                current.seg_indices.append(seg.index)
                current.spans[seg.index] = (pos, pos)
                by_segment[seg.index] = current
            continue

        if current is None:
            current = Sentence(len(sentences) + 1, [], "", {})
            sentences.append(current)
        if current.text:
            current.text += " "
        start = len(current.text)
        current.text += t
        current.seg_indices.append(seg.index)
        current.spans[seg.index] = (start, len(current.text))
        by_segment[seg.index] = current

        if _ends_sentence(t, next_nonempty[i]):
            current = None

    return sentences, by_segment


