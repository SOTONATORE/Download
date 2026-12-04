import os
import re
import time
import random
import threading
import subprocess
from curl_cffi import requests as cffi_requests

try:
    from .dl_config import PIXABAY_KEY, BROWSER_HEADERS, log_429_details
except ImportError:
    from dl_config import PIXABAY_KEY, BROWSER_HEADERS, log_429_details

def _extract_retry_after_seconds(resp, default_backoff: float) -> float:
    """Извлекает Retry-After (в секундах) из заголовка ответа при 429.
    Если заголовок есть и корректен, спим max(retry_after + 1.0, default_backoff),
    добавляя 1 секунду запаса от дрожания таймингов."""
    raw = resp.headers.get("Retry-After") if resp is not None else None
    if raw:
        try:
            val = float(raw)
            return max(val + 1.0, default_backoff)
        except (ValueError, TypeError):
            pass
    return default_backoff


# ---------------------------------------------------------------------------
# loc.gov: rate-limiter + "исчерпан после первого 429" + ретраи на сетевые сбои.
#
# См. реальный прогон на 108 файлах: с сегмента 27 (первый 429 от loc.gov) и до
# самого конца ВСЕ последующие обращения к loc.gov (39 штук) проваливались тем же
# 429 подряд, без единого успеха - потому что loc.gov, по официальной документации
# (https://www.loc.gov/apis/json-and-yaml/working-within-limits/), при превышении
# лимита JSON API (20 запросов/мин) банит IP на ЦЕЛЫЙ ЧАС, а не на минуту. download.py
# качает файлы последовательно, без пауз между запросами, и на каждый LOC-айтем делает
# ДВА запроса (сначала JSON-метаданные, потом сам файл) - на батче из нескольких
# десятков LOC-ссылок лимит выбивается быстро, после чего скрипт продолжает впустую
# долбиться в стену до конца прогона. Тот же принцип (rate-limiter + "не ретраить
# 429, сразу считать сайт исчерпанным") уже применён в search.py - см. его докстринг,
# "Четвёртое уточнение".
# ---------------------------------------------------------------------------

LOC_MIN_INTERVAL_SECONDS = float(os.environ.get("DOWNLOAD_LOC_MIN_INTERVAL_SECONDS", 3.2))
# 3.2с (~18.75 запросов/мин, ~6.25% запас от официального потолка 20/мин) - тот же
# пересчёт и то же обоснование округления В БОЛЬШУЮ сторону (не ровно 3.158с=5% запаса,
# чтобы дрожание таймингов не утащило фактическую частоту выше 19/мин), что и у
# SEARCH_LOC_MIN_INTERVAL_SECONDS в search.py - см. его докстринг. Раньше здесь тоже
# стояло 5.0с/~40% запаса; тронуто по итогам того же реального прогона (см. обсуждение).

# ---------------------------------------------------------------------------
# Раунд 7 (история) и Раунд 10 (Этап 2) — отмена разделения интервалов,
# единый интервал LOC от момента ЗАВЕРШЕНИЯ запроса и полная потокобезопасность.
#
# В Раунде 7 попытались разделить лимитер на metadata (3.2с) и file (0.45с) на основе
# официальной документации (20 запр/мин против 150 запр/мин для /storage-services/).
# Однако реальный прогон на 126 сегментах показал катастрофический побочный эффект:
# интервалы отсчитывались от СТАРТА каждого типа запроса. Скачивание тяжелого медиафайла
# занимало несколько секунд (> 3.2с). Когда скрипт переходил к следующему сегменту,
# лимитер метаданных смотрел на таймстемп старта прошлого JSON, видел, что прошло > 3.2с,
# и стрелял следующим JSON через 0.003 секунды после завершения загрузки картинки!
# В итоге Cloudflare на внешнем периметре loc.gov (который защищает все домены loc.gov
# суммарно по IP) зафиксировал всплеск частоты (20 запросов за 38 секунд) и забанил
# IP раннера капчей HTTP 429 ("<title>Just a moment...</title>"). Скрипт выставил
# _loc_exhausted = True, и все последующие файлы с primary на LOC упали (потеряно 8 файлов).
#
# Вторая проблема: у сегментов из параллельного пула backup мог вести на LOC (15 таких
# сегментов). При падении primary рабочий поток из пула обращался к LOC параллельно
# с основным последовательным циклом, вызывая гонки данных по таймстемпам и одновременные
# запросы к LOC.
#
# Решение Раунда 10:
#   1) Отмена разделения: единый интервал LOC_MIN_INTERVAL_SECONDS (3.2с) применяется
#      ко ВСЕМ сетевым операциям с loc.gov (и к метаданным ?fo=json, и к файлам).
#   2) Интервал отсчитывается строго от момента ЗАВЕРШЕНИЯ (finally: _loc_last_finish_ts)
#      предыдущего запроса, исключая любые нулевые паузы после долгих скачиваний.
#   3) Все операции с LOC защищены мьютексом _loc_lock (concurrency = 1 гарантирована
#      на уровне процесса, даже если фоновые потоки обращаются к backup на LOC).
#   4) При получении не-JSON ответа (HTML) детектируется капча/Cloudflare (бан), а для
#      обычных статических страниц (выставки /exhibits/, блоги) сразу генерируется
#      ошибка без 3 пустых ретраев, мгновенно переводя сегмент на backup.
# ---------------------------------------------------------------------------

# Константа сохранена для обратной совместимости, но приравнена к LOC_MIN_INTERVAL_SECONDS:
LOC_FILE_MIN_INTERVAL_SECONDS = float(
    os.environ.get("DOWNLOAD_LOC_FILE_MIN_INTERVAL_SECONDS", LOC_MIN_INTERVAL_SECONDS)
)
LOC_RETRIES = int(os.environ.get("DOWNLOAD_LOC_RETRIES", 3))

# ---------------------------------------------------------------------------
# Раунд 5 - конкурентность для НЕ-LOC скачиваний.
#
# По реальному прогону на 126 файлах: LOC (28/125 файлов) - avg 10.74с между
# скачиваниями (rate-limiter 3.2с + сама медленная сеть LOC), а ВСЁ ОСТАЛЬНОЕ
# (97/125: wikimedia avg 2.16с, pexels/pixabay avg 0.43с, видео через yt-dlp
# avg 0.80с) шло СТРОГО последовательно, хотя каждый сайт по отдельности явно
# выдерживает параллельные запросы. Раньше это был чистый sequential-цикл без
# единого потока/корутины - LOC был не единственной причиной долгого прогона,
# просто маскировал остальное.
#
# Решение: LOC остаётся полностью последовательным (не трогаем его логику
# вообще - она и так работает и завязана на глобальный rate-limiter), а всё
# остальное разбирается пулом потоков ThreadPoolExecutor, который запускается
# ОДНОВРЕМЕННО с последовательным циклом по LOC (не до и не после), чтобы время
# LOC и время всего остального перекрывались, а не суммировались - см. main().
#
# Внутри пула нужны ДВА отдельных thread-safe ограничителя, иначе параллелизм
# сам создаст новые проблемы:
#   1) Wikimedia - раньше здесь был точечный time.sleep(1.5) ПЕРЕД каждым
#      запросом ("чтобы сервера Викимедии не блочили по 429"), рассчитанный на
#      строго последовательный вызов. При параллельных потоках он ничего не
#      гарантирует: N потоков проснутся почти одновременно и всё равно ударят
#      в Wikimedia все разом. Заменён на WikimediaRateLimiter - тот же принцип,
#      что и RateLimiter в search.py (минимальный интервал между СТАРТАМИ
#      последовательных запросов), но на threading.Lock вместо asyncio.Lock.
#   2) Pexels/Pixabay - лимит у обоих ПО API-КЛЮЧУ, а не по IP/раннеру (в
#      отличие от LOC). Общий ThreadPoolExecutor по умолчанию даёт им такую же
#      конкурентность, как всем остальным (DOWNLOAD_CONCURRENCY потоков) - это
#      бьёт по одному и тому же ключу все сразу. Добавлен отдельный, более
#      узкий Semaphore именно для pexels+pixabay (не для видео/wikimedia/loc),
#      чтобы не спалить их лимит запросов даже при большом общем пуле потоков.
#
# Раунд 6 - разбор реального 429 на прогоне с ThreadPoolExecutor(max_workers=8):
# ThreadRateLimiter сам по себе оказался технически исправен (один инстанс на
# процесс, лок честно охватывает read-modify-write), но он гасил только СТАРТ
# самого первого запроса на файл (metadata api.php) - мимо него шли: а) ретраи
# на 429 внутри retry-цикла metadata-запроса (свой time.sleep + новый запрос в
# обход wait_turn), б) отдельный, вообще ничем не ограниченный второй запрос
# за самим файлом на upload.wikimedia.org и его собственный retry-цикл. Т.е.
# лимитер видел долю реального трафика к Wikimedia, а не весь. Плюс, по
# официальной документации (https://wikitech.wikimedia.org/wiki/Robot_policy),
# лимит Wikimedia для анонимов задан в первую очередь как КОНКУРЕНТНОСТЬ (не
# больше 3 одновременных запросов к API, не больше 2 - для скачивания файлов),
# а не только как частота стартов - ThreadRateLimiter конкурентность не
# ограничивал вообще: сколько потоков одновременно держат открытое соединение к
# Wikimedia, зависело только от DOWNLOAD_CONCURRENCY=8. Добавлен
# _wikimedia_semaphore на WIKIMEDIA_CONCURRENCY=2 (официальный документированный
# потолок для скачивания файлов у анонимов - взят как есть, без запаса сверху,
# в отличие от LOC, где 3.2с была оценкой с запасом от заявленного лимита
# запросов/мин), оборачивающий download_wikimedia_commons целиком (то есть
# оба запроса на один номер), плюс wait_turn() перенесён внутрь ОБОИХ
# retry-циклов, чтобы каждый фактический HTTP-запрос (включая ретраи и второй
# запрос за файлом) проходил через общий rate-limiter, а не только первая
# попытка первого запроса.
# ---------------------------------------------------------------------------

DOWNLOAD_CONCURRENCY = int(os.environ.get("DOWNLOAD_CONCURRENCY", 8))

# ---------------------------------------------------------------------------
# Раунд 7 - интервал Wikimedia вниз, тоже подтверждено официальной документацией.
#
# Официальный лимит для анонимных запросов - 5 запросов/сек (robot policy,
# https://wikitech.wikimedia.org/wiki/Robot_policy). Прежнее значение 1.5с давало
# эффективный темп всего 0.667 запр/сек - меньше 15% от разрешённого бюджета: интервал
# был подобран ещё в раунде 6 "на глаз" как консервативная защита от 429, ДО того как
# в этом же раунде 6 был отдельно добавлен _wikimedia_semaphore (WIKIMEDIA_CONCURRENCY=2) -
# т.е. конкурентность (вторая, отдельная официальная граница) уже покрыта им, а интервал
# ниже неё избыточно душил ещё и частоту стартов запросов поверх лимита конкурентности.
# 0.25с (4 запр/сек, ~20% запас от 5/сек) - та же методика округления В БОЛЬШУЮ сторону
# от точного значения (1/5=0.2с ровно), что у LOC_MIN_INTERVAL_SECONDS выше, с запасом
# ближе к верхней границе по вкладу WIKIMEDIA_CONCURRENCY=2 - несколько потоков одновременно
# ждут этот же общий ThreadRateLimiter, и любая просадка сети чуть смещает моменты wait_turn()
# у каждого, поэтому взят более широкий запас, чем можно было бы при строго одиночном потоке.
WIKIMEDIA_MIN_INTERVAL_SECONDS = float(os.environ.get("DOWNLOAD_WIKIMEDIA_MIN_INTERVAL_SECONDS", 0.25))
WIKIMEDIA_CONCURRENCY = int(os.environ.get("DOWNLOAD_WIKIMEDIA_CONCURRENCY", 2))
PEXELS_PIXABAY_CONCURRENCY = int(os.environ.get("DOWNLOAD_PEXELS_PIXABAY_CONCURRENCY", 3))


class ThreadRateLimiter:
    """Thread-safe версия RateLimiter из search.py (там - на asyncio.Lock, здесь -
    на threading.Lock, т.к. download.py синхронный и качает файлы через
    ThreadPoolExecutor, а не asyncio). Гарантирует минимальный интервал между
    НАЧАЛОМ двух последовательных запросов, общий на все потоки сразу."""

    def __init__(self, min_interval_seconds: float):
        self.min_interval = max(0.0, min_interval_seconds)
        self._lock = threading.Lock()
        self._last_start_ts = 0.0

    def wait_turn(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_start_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_start_ts = time.monotonic()


_wikimedia_rate_limiter = ThreadRateLimiter(WIKIMEDIA_MIN_INTERVAL_SECONDS)
_wikimedia_semaphore = threading.Semaphore(WIKIMEDIA_CONCURRENCY)
_pexels_pixabay_semaphore = threading.Semaphore(PEXELS_PIXABAY_CONCURRENCY)


def _pexels_pixabay_throttled(func):
    """Декоратор вместо ручного 'with _pexels_pixabay_semaphore:' внутри каждой из
    четырёх функций download_pexels_*/download_pixabay_* - не нужно переотступать
    тело функции, ограничение вешается снаружи."""
    def wrapper(*args, **kwargs):
        with _pexels_pixabay_semaphore:
            return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    return wrapper


# ---------------------------------------------------------------------------
# Лимит Pixabay API (100 запросов за 60 с на ключ): скользящее окно + общая пауза после 429.
#
# Относится ТОЛЬКО к запросам к API Pixabay (pixabay.com/api/ и /api/videos/ по id). Прямые ссылки
# (cdn.pixabay.com, is_direct_media_url) и скачивание самого файла - не API, в окне не считаются.
# Pexels не затронут.
#
# Почему не декоратор: _pexels_pixabay_throttled держит семафор на ВСЮ функцию, а ожидание места в окне
# и пауза после 429 могут длиться десятки секунд - Pexels-скачивания встали бы в очередь за Pixabay.
# Поэтому download_pixabay_* больше не обёрнуты декоратором: место в окне и общая пауза берутся ДО
# входа в семафор, а сам семафор держится только на время одного HTTP-запроса (запрос к API и,
# отдельно, скачивание файла). Пауза после 429 тоже спится вне семафора.
# ---------------------------------------------------------------------------

PIXABAY_WINDOW_SECONDS = 60.0
PIXABAY_RPM_DEFAULT = 99                    # на 1 ниже официальных 100/мин
PIXABAY_RPM_MAX = 99                        # выше - ошибка конфигурации: превышение лимита блокирует ключ на час
PIXABAY_429_MAX_RETRIES = 3                 # повторов того же запроса после 429
PIXABAY_429_FALLBACK_PAUSE_SECONDS = 61.0   # нет заголовка / значение вне 0...600
PIXABAY_429_RESET_MARGIN_SECONDS = 1.0      # запас к X-RateLimit-Reset
PIXABAY_429_RESET_MAX_SECONDS = 600.0       # Reset выше этого - мусор в заголовке


def load_pixabay_rpm(environ=None) -> int:
    """PIXABAY_REQUESTS_PER_MINUTE: пусто/не задано -> 99; не целое число, < 1 или > 99 -> ValueError
    с названием переменной и границей (вызывающий останавливает запуск)."""
    env = os.environ if environ is None else environ
    raw = env.get("PIXABAY_REQUESTS_PER_MINUTE")
    if raw is None or not raw.strip():
        return PIXABAY_RPM_DEFAULT
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(f"PIXABAY_REQUESTS_PER_MINUTE={raw!r}: ожидается целое число >= 1") from None
    if value < 1:
        raise ValueError(f"PIXABAY_REQUESTS_PER_MINUTE={raw!r}: значение должно быть не меньше 1")
    if value > PIXABAY_RPM_MAX:
        raise ValueError(f"PIXABAY_REQUESTS_PER_MINUTE={raw!r}: значение должно быть не больше {PIXABAY_RPM_MAX}")
    return value


def pixabay_reset_pause(raw) -> tuple:
    """(пауза в секундах, откуда взята) по заголовку X-RateLimit-Reset (секунды до сброса окна):
    значение + 1 с; нет заголовка / не число / вне 0...600 -> 61 с."""
    if raw is None:
        return PIXABAY_429_FALLBACK_PAUSE_SECONDS, "X-RateLimit-Reset отсутствует"
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return PIXABAY_429_FALLBACK_PAUSE_SECONDS, f"X-RateLimit-Reset={raw!r} не число"
    if not math.isfinite(v) or v < 0 or v > PIXABAY_429_RESET_MAX_SECONDS:
        return PIXABAY_429_FALLBACK_PAUSE_SECONDS, f"X-RateLimit-Reset={raw!r} вне 0...{PIXABAY_429_RESET_MAX_SECONDS:g}"
    return v + PIXABAY_429_RESET_MARGIN_SECONDS, f"X-RateLimit-Reset={raw} + {PIXABAY_429_RESET_MARGIN_SECONDS:g} с"


class ThreadSlidingWindow:
    """Не более max_requests взятий за любые window_seconds (скользящее окно), потокобезопасно.
    acquire() берёт место, а если мест нет - спит (sleep_fn, без удержания собственной блокировки)
    до освобождения и берёт его. Возвращает True, если пришлось ждать. Время и сон передаются
    снаружи (now_fn/sleep_fn) - в selftest подменяются."""

    def __init__(self, max_requests: int, window_seconds: float,
                 now_fn=time.monotonic, sleep_fn=time.sleep) -> None:
        if not isinstance(max_requests, int) or isinstance(max_requests, bool) or max_requests < 1:
            raise ValueError(f"max_requests должен быть целым >= 1, получено {max_requests!r}")
        if not window_seconds > 0:
            raise ValueError(f"window_seconds должен быть > 0, получено {window_seconds!r}")
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._now = now_fn
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._stamps: list = []

    def acquire(self) -> bool:
        waited = False
        while True:
            with self._lock:
                now = self._now()
                self._stamps = [t for t in self._stamps if t + self.window_seconds > now]
                if len(self._stamps) < self.max_requests:
                    self._stamps.append(now)
                    return waited
                wait = self._stamps[0] + self.window_seconds - now
            waited = True
            self._sleep(max(wait, 0.001))


class SharedPause:
    """Общая для всех потоков "пауза до": после 429 один раз выставляется, и ВСЕ потоки перед
    следующим запросом ждут её конца (иначе параллельные запросы получили бы 429 по очереди и
    сожгли бы свои повторы). Время и сон - снаружи."""

    def __init__(self, now_fn=time.monotonic, sleep_fn=time.sleep) -> None:
        self._now = now_fn
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._until = 0.0

    def extend(self, seconds: float) -> None:
        with self._lock:
            self._until = max(self._until, self._now() + seconds)

    def wait(self) -> float:
        """Спит, пока пауза не кончится; возвращает сколько секунд проспал (0.0 - паузы нет)."""
        slept = 0.0
        while True:
            with self._lock:
                remaining = self._until - self._now()
            if remaining <= 0:
                return slept
            self._sleep(remaining)
            slept += remaining


class PixabayApiStats:
    """Потокобезопасные счётчики для итоговой строки."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests = 0
        self.rate_limited = 0
        self.retries = 0
        self.window_waits = 0

    def add(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self, k, getattr(self, k) + v)

    def summary_line(self) -> str:
        with self._lock:
            return (f"Pixabay API: запросов {self.requests}, получено 429: {self.rate_limited}, "
                    f"повторов: {self.retries}, ожиданий места в окне: {self.window_waits}")


class PixabayApiLimiter:
    """Окно + общая пауза + счётчики. before_request() вызывается ДО входа в семафор."""

    def __init__(self, rpm: int, now_fn=time.monotonic, sleep_fn=time.sleep) -> None:
        self.window = ThreadSlidingWindow(rpm, PIXABAY_WINDOW_SECONDS, now_fn, sleep_fn)
        self.pause = SharedPause(now_fn, sleep_fn)
        self.stats = PixabayApiStats()

    def before_request(self) -> None:
        self.pause.wait()
        if self.window.acquire():
            self.stats.add(window_waits=1)
        self.pause.wait()  # 429 мог прийти, пока ждали место в окне


_pixabay_limiter = None
_pixabay_limiter_lock = threading.Lock()


def get_pixabay_limiter() -> PixabayApiLimiter:
    """Один экземпляр на все потоки. Создаётся при первом обращении из PIXABAY_REQUESTS_PER_MINUTE
    (main() вызывает его в самом начале, чтобы неверное значение остановило запуск до скачивания)."""
    global _pixabay_limiter
    with _pixabay_limiter_lock:
        if _pixabay_limiter is None:
            _pixabay_limiter = PixabayApiLimiter(load_pixabay_rpm())
        return _pixabay_limiter


def set_pixabay_limiter(limiter) -> None:
    """Подмена экземпляра (selftest)."""
    global _pixabay_limiter
    with _pixabay_limiter_lock:
        _pixabay_limiter = limiter


def pixabay_api_get(number: int, api_url: str, what: str):
    """GET к API Pixabay с окном и обработкой 429. Возвращает ответ со статусом < 400.
    429: пауза до сброса окна (X-RateLimit-Reset + 1 с, иначе 61 с) и повтор того же запроса, до
    PIXABAY_429_MAX_RETRIES повторов; пауза > DIRECT_MAX_RETRY_WAIT_SECONDS не ждётся. Повторы тоже
    берут место в окне. Окончательный провал по 429 - RuntimeError с текстом "HTTP 429 ..." (так
    classify_failure_message не запускает внешний повтор, сразу backup); остальные ошибки HTTP -
    как раньше (raise_for_status). Вне семафора спит и ждёт место; под семафором - только сам запрос."""
    limiter = get_pixabay_limiter()
    retries = 0
    while True:
        limiter.before_request()
        with _pexels_pixabay_semaphore:
            resp = cffi_requests.get(api_url, headers=BROWSER_HEADERS, impersonate="chrome", timeout=20)
        limiter.stats.add(requests=1)
        if resp.status_code != 429:
            resp.raise_for_status()
            return resp
        limiter.stats.add(rate_limited=1)
        log_429_details("Pixabay", f"API {what}, номер {number}, попытка {retries + 1}", resp)
        pause, src = pixabay_reset_pause(resp.headers.get("X-RateLimit-Reset"))
        if retries >= PIXABAY_429_MAX_RETRIES:
            raise RuntimeError(f"HTTP 429: лимит Pixabay API не сбросился после {retries} повторов")
        if pause > DIRECT_MAX_RETRY_WAIT_SECONDS:
            raise RuntimeError(
                f"HTTP 429: пауза {pause:.0f} с ({src}) больше предела "
                f"{DIRECT_MAX_RETRY_WAIT_SECONDS:.0f} с, не жду"
            )
        retries += 1
        limiter.stats.add(retries=1)
        limiter.pause.extend(pause)
        print(f"[ИНФО] Pixabay API 429 ({what}, номер {number}): общая пауза {pause:.1f} с ({src}), "
              f"повтор {retries}/{PIXABAY_429_MAX_RETRIES}")


# ---------------------------------------------------------------------------
# Прямые ссылки на файлы Pexels/Pixabay (их CDN). Такая ссылка качается сразу по
# URL: без запроса к API за метаданными и без API-ключа. Все остальные ссылки
# Pexels/Pixabay считаются страницами и идут прежним путём через API.
# Сравнивается ИМЕННО hostname целиком (не подстрока), поэтому
# "images.pexels.com.evil.com" или "evil.com/images.pexels.com/x.jpg" - не прямые.
# ---------------------------------------------------------------------------
DIRECT_MEDIA_DOMAINS = frozenset({"images.pexels.com", "videos.pexels.com", "cdn.pixabay.com"})
DIRECT_DOWNLOAD_ATTEMPTS = 3            # попыток на одну прямую ссылку при 429
DIRECT_MAX_RETRY_WAIT_SECONDS = 120.0   # Retry-After больше этого - не ждём, сразу провал (-> backup)


