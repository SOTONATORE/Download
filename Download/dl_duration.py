import os
import json
import subprocess

try:
    from .dl_config import OUTPUT_DIR
except ImportError:
    from dl_config import OUTPUT_DIR

MIN_DURATIONS: dict[int, float] | None = None  # None - файл не загружен


class FfprobeError(RuntimeError):
    """ffprobe завершился с ошибкой (ненулевой код)."""


def _run_ffprobe(args: list[str]) -> str:
    """Единственное место запуска ffprobe (в selftest подменяется через
    _FFPROBE_RUNNER). Возвращает stdout; бросает subprocess.TimeoutExpired,
    OSError (в т.ч. FileNotFoundError) или FfprobeError."""
    res = subprocess.run(args, capture_output=True, text=True, timeout=FFPROBE_TIMEOUT_SECONDS)
    if res.returncode != 0:
        raise FfprobeError(f"код {res.returncode}: {(res.stderr or '').strip()[:200]}")
    return res.stdout


_FFPROBE_RUNNER = _run_ffprobe


def parse_ffprobe_duration(text: str) -> float | None:
    """Число секунд из вывода ffprobe или None ("N/A", пусто, мусор, nan/inf, <= 0)."""
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = float(line)
        except ValueError:
            return None
        return value if math.isfinite(value) and value > 0 else None
    return None


def duration_ok(actual: float, required: float) -> bool:
    """Строго: равно проходит, на сколько угодно меньше - нет."""
    return actual >= required


def parse_min_durations(text: str) -> dict[int, float]:
    """{"номер": секунды} -> {int: float}. ValueError с русским текстом при любой ошибке."""
    try:
        raw = json.loads(text)
    except (ValueError, TypeError) as e:
        raise ValueError(f"не удалось разобрать JSON: {e}")
    if not isinstance(raw, dict):
        raise ValueError("ожидался объект вида {\"номер сегмента\": секунды}")
    result: dict[int, float] = {}
    for key, value in raw.items():
        k = str(key).strip()
        if not k.isdigit():
            raise ValueError(f"ключ {key!r} не является номером сегмента")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"значение для сегмента {k} не число: {value!r}")
        v = float(value)
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"значение для сегмента {k} некорректно: {value!r}")
        result[int(k)] = v
    return result


def load_min_durations() -> tuple[dict[int, float] | None, str]:
    """(данные, "") или (None, причина). Источник: INPUT_MIN_DURATIONS (путь к файлу;
    если значение начинается с "{" - это сам JSON, как INPUT_LINKS несёт сам текст),
    по умолчанию min_durations.json в текущей папке (туда же скачивается search-links
    с links.txt)."""
    value = os.environ.get("INPUT_MIN_DURATIONS", "").strip()
    if value.startswith("{"):
        source, text = "INPUT_MIN_DURATIONS", value
    else:
        path = value or "min_durations.json"
        source = path
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            return None, f"файл {path} не найден или не читается ({e})"
    try:
        return parse_min_durations(text), ""
    except ValueError as e:
        return None, f"{source}: {e}"


def measure_duration(path: str) -> tuple[float | None, str]:
    """(секунды, "") или (None, причина). Сначала видеопоток, запасной вариант - контейнер."""
    probes = (
        ("видеопотока", ["-select_streams", "v:0", "-show_entries", "stream=duration"]),
        ("контейнера", ["-show_entries", "format=duration"]),
    )
    for what, extra in probes:
        args = ["ffprobe", "-v", "error", *extra, "-of", "default=nw=1:nk=1", path]
        try:
            out = _FFPROBE_RUNNER(args)
        except subprocess.TimeoutExpired:
            return None, f"ffprobe: таймаут {FFPROBE_TIMEOUT_SECONDS} с при чтении длительности {what}"
        except FileNotFoundError:
            return None, "ffprobe не найден в PATH"
        except OSError as e:
            return None, f"не удалось запустить ffprobe: {e}"
        except FfprobeError as e:
            return None, f"ffprobe завершился с ошибкой при чтении {what} ({e})"
        value = parse_ffprobe_duration(out)
        if value is not None:
            return value, ""
    return None, "ffprobe не вернул длительность ни у видеопотока, ни у контейнера"


def check_video_duration(number: int, path: str,
                         min_durations: dict[int, float] | None) -> tuple[bool, str]:
    """(прошло, причина). Не прошло = любой случай, когда нельзя доказать длительность >= нужной."""
    if min_durations is None:
        return False, "проверка длительности невозможна: min_durations.json не загружен"
    if number not in min_durations:
        return False, f"в min_durations.json нет записи для сегмента {number}"
    required = min_durations[number]
    actual, reason = measure_duration(path)
    if actual is None:
        return False, f"не удалось измерить длительность видео: {reason}"
    if not duration_ok(actual, required):
        return False, f"видео короче нужного: {actual} с < {required} с"
    return True, ""


class DurationStats:
    """Потокобезопасные счётчики: проверено / отсеяно / заменено backup."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.checked = 0
        self.rejected = 0
        self.replaced = 0
        self._rejected_numbers: set[int] = set()

    def add_check(self, number: int, ok: bool) -> None:
        with self._lock:
            self.checked += 1
            if not ok:
                self.rejected += 1
                self._rejected_numbers.add(number)

    def note_backup_success(self, number: int) -> None:
        """Backup спас номер, чей primary был отсеян проверкой длительности."""
        with self._lock:
            if number in self._rejected_numbers:
                self.replaced += 1

    def summary_line(self) -> str:
        with self._lock:
            return (f"Проверка длительности: проверено видео {self.checked}, "
                    f"отсеяно по длительности {self.rejected}, заменено backup {self.replaced}")


DURATION_STATS = DurationStats()


def _url_looks_video(url: str) -> bool:
    """Эвристика по URL (до скачивания): похоже ли, что там видео."""
    u = url.lower()
    if kind_of_ext(ext_from_name(url)) == "video":
        return True
    return (("pexels.com" in u and "/video/" in u) or ("pixabay.com" in u and "/videos/" in u)
            or "coverr.co" in u or "mixkit.co" in u)


def _stop(message: str) -> None:
    print(f"[КРИТИЧНО] {message}", file=sys.stderr)
    sys.exit(1)


def prepare_duration_check(links: dict, backup_links: dict) -> None:
    """Вызывается до скачивания. Если среди primary/backup-ссылок есть хоть одно видео -
    без min_durations.json или без ffprobe останавливаемся. Если видео не ожидается,
    файл грузится "по возможности" (на случай видео, не распознанного по URL); а если
    оно всё же скачается без данных - _attempt_download засчитает его неудачей."""
    global MIN_DURATIONS
    any_video = any(_url_looks_video(u) for u in [*links.values(), *backup_links.values()])
    data, err = load_min_durations()
    MIN_DURATIONS = data
    if not any_video:
        return
    if data is None:
        _stop(f"В списке ссылок есть видео, но min_durations.json не загружен: {err}. "
              f"Укажите путь в INPUT_MIN_DURATIONS или положите min_durations.json "
              f"рядом с links.txt (артефакт search-links).")
    if shutil.which("ffprobe") is None:
        _stop("В списке ссылок есть видео, но ffprobe не найден в PATH: "
              "установите ffmpeg (например: sudo apt-get install -y ffmpeg).")


def _is_video_file(path: str) -> bool:
    kind = kind_of_ext(ext_from_name(path))
    if kind is None:
        try:
            with open(path, "rb") as f:
                head = f.read(16)
        except OSError:
            return False
        kind = kind_of_ext(sniff_format(head) or "")
    return kind == "video"


def verify_downloaded_video(number: int) -> tuple[bool, str]:
    """Проверяет скачанные видео номера (фото пропускает, ffprobe для них не запускается).
    Короткое/непроверяемое видео удаляется. (True, "") если всё в порядке или видео нет."""
    paths = sorted(p for p in glob.glob(os.path.join(OUTPUT_DIR, f"{number}.*"))
                   if not p.endswith((".part", ".ytdl", ".temp")))
    for path in paths:
        if not _is_video_file(path):
            continue
        ok, reason = check_video_duration(number, path, MIN_DURATIONS)
        DURATION_STATS.add_check(number, ok)
        if not ok:
            for p in paths:
                try:
                    os.remove(p)
                except OSError:
                    pass
            return False, reason
        print(f"[ИНФО] {number}: длительность видео подходит "
              f"(нужно {MIN_DURATIONS[number]} с)")
    return True, ""


