import os
import tempfile
import threading
import subprocess
from curl_cffi import requests as cffi_requests

try:
    from . import dl_config as _dl_config
    from . import dl_ratelimit as _dl_ratelimit
    from . import dl_duration as _dl_duration
    from . import dl_media_io as _dl_media_io
    from . import dl_sources as _dl_sources
    from . import dl_runner as _dl_runner
    from .dl_config import *
    from .dl_ratelimit import *
    from .dl_duration import *
    from .dl_media_io import *
    from .dl_sources import *
    from .dl_runner import *
except ImportError:
    import dl_config as _dl_config
    import dl_ratelimit as _dl_ratelimit
    import dl_duration as _dl_duration
    import dl_media_io as _dl_media_io
    import dl_sources as _dl_sources
    import dl_runner as _dl_runner
    from dl_config import *
    from dl_ratelimit import *
    from dl_duration import *
    from dl_media_io import *
    from dl_sources import *
    from dl_runner import *

def _selftest() -> None:
    """python download.py --selftest - проверка чистых частей без сети и без ffprobe."""
    global MIN_DURATIONS, _FFPROBE_RUNNER, OUTPUT_DIR
    import tempfile

    # разбор вывода ffprobe
    assert parse_ffprobe_duration("12.345000\n") == 12.345
    assert parse_ffprobe_duration("5") == 5.0
    assert parse_ffprobe_duration("N/A\n") is None
    assert parse_ffprobe_duration("") is None
    assert parse_ffprobe_duration("  \n") is None
    assert parse_ffprobe_duration("garbage") is None
    assert parse_ffprobe_duration("nan") is None and parse_ffprobe_duration("inf") is None
    assert parse_ffprobe_duration("0") is None and parse_ffprobe_duration("-3") is None

    # строгое сравнение
    assert duration_ok(5.0, 5.0)
    assert duration_ok(5.001, 5.0)
    assert not duration_ok(4.999, 5.0)
    assert not duration_ok(5.0 - 1e-9, 5.0)

    # разбор min_durations.json
    assert parse_min_durations('{"1": 3.5, "12": 4}') == {1: 3.5, 12: 4.0}
    for bad in ("", "not json", "[1,2]", '{"a": 1}', '{"1": "x"}', '{"1": true}',
                '{"1": -1}', '{"1": null}', '{"1": NaN}'):
        try:
            parse_min_durations(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"должно быть ValueError: {bad!r}")

    # measure_duration с подменой запуска ffprobe
    def fake(outputs):
        calls = []
        def runner(args):
            calls.append(args)
            r = outputs[len(calls) - 1]
            if isinstance(r, Exception):
                raise r
            return r
        return runner, calls

    saved = _FFPROBE_RUNNER
    try:
        runner, calls = fake(["7.5\n"])
        _FFPROBE_RUNNER = runner
        assert measure_duration("x.mp4") == (7.5, "") and len(calls) == 1
        assert "stream=duration" in calls[0] and "v:0" in calls[0]

        runner, calls = fake(["N/A\n", "6.0\n"])  # поток N/A -> контейнер
        _FFPROBE_RUNNER = runner
        assert measure_duration("x.mp4") == (6.0, "") and len(calls) == 2
        assert "format=duration" in calls[1]

        runner, calls = fake(["\n", "N/A"])
        _FFPROBE_RUNNER = runner
        v, why = measure_duration("x.mp4")
        assert v is None and "ни у видеопотока, ни у контейнера" in why

        for exc, text in ((subprocess.TimeoutExpired("ffprobe", 30), "таймаут"),
                          (FileNotFoundError(), "не найден"),
                          (PermissionError("x"), "не удалось запустить"),
                          (FfprobeError("код 1"), "ошибкой")):
            runner, _ = fake([exc])
            _FFPROBE_RUNNER = runner
            v, why = measure_duration("x.mp4")
            assert v is None and text in why, (exc, why)

        # check_video_duration: строго, нет записи, нет файла данных
        runner, _ = fake(["5.0\n"])
        _FFPROBE_RUNNER = runner
        assert check_video_duration(1, "x.mp4", {1: 5.0}) == (True, "")
        runner, _ = fake(["4.999\n"])
        _FFPROBE_RUNNER = runner
        ok, why = check_video_duration(1, "x.mp4", {1: 5.0})
        assert not ok and why == "видео короче нужного: 4.999 с < 5.0 с", why
        ok, why = check_video_duration(2, "x.mp4", {1: 5.0})
        assert not ok and "нет записи" in why
        ok, why = check_video_duration(1, "x.mp4", None)
        assert not ok and "не загружен" in why

        # verify_downloaded_video: фото не проверяется, короткое видео удаляется
        with tempfile.TemporaryDirectory() as tmp:
            OUTPUT_DIR = tmp
            MIN_DURATIONS = {1: 5.0, 2: 5.0}
            open(os.path.join(tmp, "1.jpg"), "wb").write(b"\xff\xd8\xff" + b"\0" * 20)
            runner, calls = fake([])
            _FFPROBE_RUNNER = runner
            assert verify_downloaded_video(1) == (True, "") and not calls  # ffprobe не вызван
            open(os.path.join(tmp, "2.mp4"), "wb").write(b"x")
            runner, _ = fake(["4.5\n"])
            _FFPROBE_RUNNER = runner
            ok, why = verify_downloaded_video(2)
            assert not ok and "короче" in why and not os.path.exists(os.path.join(tmp, "2.mp4"))
    finally:
        _FFPROBE_RUNNER = saved
        MIN_DURATIONS = None

    # счётчики
    st = DurationStats()
    st.add_check(1, False)
    st.add_check(2, True)
    st.note_backup_success(1)
    st.note_backup_success(2)  # 2 не отсеивался - не считается
    assert (st.checked, st.rejected, st.replaced) == (2, 1, 1)
    assert st.summary_line().endswith("проверено видео 2, отсеяно по длительности 1, заменено backup 1")

    # эвристика видео по URL
    assert _url_looks_video("https://x.org/a/clip.MP4?x=1")
    assert _url_looks_video("https://www.pexels.com/video/foo-123/")
    assert not _url_looks_video("https://x.org/a/photo.jpg")

    # прямые ссылки Pexels/Pixabay: определение по hostname
    for u in ("https://images.pexels.com/photos/1/pexels-photo-1.jpeg?auto=compress",
              "https://videos.pexels.com/video-files/1/1-hd.mp4",
              "https://cdn.pixabay.com/photo/2020/01/01/a.jpg",
              "https://cdn.pixabay.com/video/2020/01/01/clip.mp4",
              "HTTPS://Images.Pexels.COM/photos/1/a.png"):
        assert is_direct_media_url(u), u
        assert classify_pexels_pixabay_source(u) == "direct", u
    for u in ("https://www.pexels.com/photo/foo-123/", "https://www.pexels.com/video/foo-123/",
              "https://pixabay.com/photos/foo-123/", "https://pixabay.com/videos/foo-123/",
              "https://api.pexels.com/v1/photos/1", "https://commons.wikimedia.org/wiki/File:A.jpg",
              "https://images.pexels.com.evil.com/a.jpg", "https://evil.com/images.pexels.com/a.jpg",
              "https://evil.com/?u=cdn.pixabay.com", "", "not a url"):
        assert not is_direct_media_url(u), u
    assert classify_pexels_pixabay_source("https://www.pexels.com/photo/foo-123/") == "api"
    assert classify_pexels_pixabay_source("https://www.pexels.com/video/foo-123/") == "api"
    assert classify_pexels_pixabay_source("https://pixabay.com/videos/foo-123/") == "api"
    assert classify_pexels_pixabay_source("https://pixabay.com/photos/foo-123/") == "api"
    assert classify_pexels_pixabay_source("https://www.pexels.com/@user/") is None  # диспетчер отдаст в generic
    assert classify_pexels_pixabay_source("https://x.org/a.jpg") is None
    assert _url_gets_external_retry("https://videos.pexels.com/video-files/1/1-hd.mp4")  # не yt-dlp-ветка
    assert not _url_gets_external_retry("https://x.org/a.mp4")  # прежнее поведение

    st = SourceStats()
    assert st.summary_line() == "Скачано по прямой ссылке: 0, через API: 0"
    st.add("https://images.pexels.com/a.jpg")
    st.add("https://cdn.pixabay.com/a.jpg")
    st.add("https://www.pexels.com/photo/x-1/")
    st.add("https://commons.wikimedia.org/wiki/File:A.jpg")  # не считается
    assert st.summary_line() == "Скачано по прямой ссылке: 2, через API: 1"

    # скачивание по прямой ссылке, сеть заглушена (cffi_requests.get, time.sleep)
    class _Resp:
        def __init__(self, status=200, content=b"", headers=None):
            self.status_code, self.content, self.headers = status, content, headers or {}
            self.text = ""

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP Error {self.status_code}")

    jpg = b"\xff\xd8\xff\xe0" + b"\0" * 32
    png = b"\x89PNG\r\n\x1a\n" + b"\0" * 32
    global SOURCE_STATS
    saved_get, saved_sleep = cffi_requests.get, time.sleep
    saved_out, saved_stats = OUTPUT_DIR, SOURCE_STATS
    saved_keys = (globals()["PEXELS_API_KEY"], globals()["PIXABAY_API_KEY"])
    saved_failed = FAILED_ITEMS[:]
    saved_md = MIN_DURATIONS
    try:
        globals()["PEXELS_API_KEY"] = globals()["PIXABAY_API_KEY"] = ""  # ключ не нужен
        with tempfile.TemporaryDirectory() as tmp:
            OUTPUT_DIR = tmp
            MIN_DURATIONS = {}
            script, urls, sleeps = [], [], []

            def fake_get(url, **kw):
                urls.append(url)
                r = script.pop(0)
                if isinstance(r, Exception):
                    raise r
                return r

            cffi_requests.get = fake_get
            time.sleep = lambda sec: sleeps.append(sec)

            def reset(*responses):
                script[:] = list(responses)
                urls.clear()
                sleeps.clear()
                FAILED_ITEMS.clear()

            def fails(n):
                return [x for x in FAILED_ITEMS if x.startswith(f"{n}: ")]

            # успех: один GET по самому URL, без ключа, имя по содержимому
            reset(_Resp(200, jpg))
            u1 = "https://images.pexels.com/photos/1/pexels-photo-1.jpeg?auto=compress"
            download_media_item(7, u1)
            assert urls == [u1] and not fails(7) and os.path.exists(os.path.join(tmp, "7.jpg"))

            # формат по содержимому: расширение в URL не совпадает -> отказ, файла нет
            reset(_Resp(200, png))
            download_media_item(8, "https://cdn.pixabay.com/photo/a.jpg")
            assert fails(8) and "неподдерживаемый формат" in fails(8)[0]
            assert not glob.glob(os.path.join(tmp, "8.*"))

            # 429 с Retry-After: пауза max(RA+1, 4) и повтор
            reset(_Resp(429, headers={"Retry-After": "10"}), _Resp(200, jpg))
            download_media_item(9, "https://images.pexels.com/photos/9/a.jpg")
            assert sleeps == [11.0] and len(urls) == 2 and not fails(9)
            assert os.path.exists(os.path.join(tmp, "9.jpg"))

            # 429 на всех попытках: провал с "429" (внешнего повтора нет), после последней - без сна
            reset(*[_Resp(429) for _ in range(DIRECT_DOWNLOAD_ATTEMPTS)])
            download_media_item(10, "https://images.pexels.com/photos/10/a.jpg")
            assert len(urls) == DIRECT_DOWNLOAD_ATTEMPTS and len(sleeps) == DIRECT_DOWNLOAD_ATTEMPTS - 1
            assert fails(10) and classify_failure_message(fails(10)[-1]) == "429"

            # огромный Retry-After: не ждём
            reset(_Resp(429, headers={"Retry-After": "99999"}))
            download_media_item(11, "https://images.pexels.com/photos/11/a.jpg")
            assert not sleeps and len(urls) == 1 and fails(11)

            # провал primary (404) -> backup (тоже прямая ссылка); запросов к API нет
            SOURCE_STATS = SourceStats()
            reset(_Resp(404), _Resp(200, jpg))
            p, b = "https://images.pexels.com/photos/12/a.jpg", "https://cdn.pixabay.com/photo/b.jpg"
            download_number_with_backup(12, p, b)
            assert urls == [p, b] and not fails(12) and os.path.exists(os.path.join(tmp, "12.jpg"))
            assert (SOURCE_STATS.direct, SOURCE_STATS.api) == (1, 0)

            # провал primary и backup: одна итоговая запись, откат на API не делается
            reset(_Resp(404), _Resp(404))
            download_number_with_backup(13, p, b)
            assert urls == [p, b] and len(fails(13)) == 1 and "backup тоже не скачался" in fails(13)[0]
            assert (SOURCE_STATS.direct, SOURCE_STATS.api) == (1, 0)
            assert all(is_direct_media_url(x) for x in urls)
    finally:
        cffi_requests.get, time.sleep = saved_get, saved_sleep
        OUTPUT_DIR, SOURCE_STATS, MIN_DURATIONS = saved_out, saved_stats, saved_md
        globals()["PEXELS_API_KEY"], globals()["PIXABAY_API_KEY"] = saved_keys
        FAILED_ITEMS[:] = saved_failed

    # ---- лимит Pixabay API: окно, общая пауза, 429 (время и сон подменены, HTTP заглушен) ----
    assert load_pixabay_rpm({}) == 99 and load_pixabay_rpm({"PIXABAY_REQUESTS_PER_MINUTE": ""}) == 99
    assert load_pixabay_rpm({"PIXABAY_REQUESTS_PER_MINUTE": "   "}) == 99
    assert load_pixabay_rpm({"PIXABAY_REQUESTS_PER_MINUTE": " 50 "}) == 50
    for _bad in ("0", "-5", "abc", "1.5", "90 запросов"):
        try:
            load_pixabay_rpm({"PIXABAY_REQUESTS_PER_MINUTE": _bad})
        except ValueError as e:
            assert "PIXABAY_REQUESTS_PER_MINUTE" in str(e), e
        else:
            raise AssertionError(f"PIXABAY_REQUESTS_PER_MINUTE={_bad!r} должно останавливать")

    assert pixabay_reset_pause("5")[0] == 6.0 and pixabay_reset_pause("0")[0] == 1.0
    assert pixabay_reset_pause("600")[0] == 601.0 and pixabay_reset_pause("2.5")[0] == 3.5
    for _raw in (None, "", "abc", "9999", "601", "-1", "nan", "inf"):
        assert pixabay_reset_pause(_raw)[0] == 61.0, _raw

    class _Clk:
        def __init__(self):
            self.t = 1000.0

        def __call__(self):
            return self.t

    _ck = _Clk()
    _sl: list = []

    def _fsleep(sec):
        _sl.append(sec)
        _ck.t += sec

    _w = ThreadSlidingWindow(90, 60.0, now_fn=_ck, sleep_fn=_fsleep)
    assert [_w.acquire() for _ in range(90)] == [False] * 90 and _sl == []   # 90 проходят сразу
    assert _w.acquire() is True and _sl == [60.0]                           # 91-й ждёт 60 с
    assert _w.acquire() is False and _sl == [60.0]                          # окно освободилось
    for _args in ((0, 60.0), (-1, 60.0), (1.5, 60.0), (True, 60.0), (5, 0), (5, -1.0)):
        try:
            ThreadSlidingWindow(*_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"ThreadSlidingWindow{_args} должен падать")
    # частичное освобождение: ждём только до выхода ПЕРВОГО места из окна
    _ck2 = _Clk(); _sl2: list = []
    _w2 = ThreadSlidingWindow(2, 10.0, now_fn=_ck2, sleep_fn=lambda sec: (_sl2.append(sec), setattr(_ck2, "t", _ck2.t + sec)))
    _w2.acquire(); _ck2.t += 4; _w2.acquire()
    assert _w2.acquire() is True and _sl2 == [6.0], _sl2
    # потокобезопасность: 8 потоков x 10 взятий в окне на 80 - все проходят без сна, ровно 80 записей
    _ck3 = _Clk(); _sl3: list = []
    _w3 = ThreadSlidingWindow(80, 60.0, now_fn=_ck3, sleep_fn=_sl3.append)
    _ths = [threading.Thread(target=lambda: [_w3.acquire() for _ in range(10)]) for _ in range(8)]
    for _t in _ths:
        _t.start()
    for _t in _ths:
        _t.join()
    assert _sl3 == [] and len(_w3._stamps) == 80

    _ck4 = _Clk(); _sl4: list = []
    _sp = SharedPause(now_fn=_ck4, sleep_fn=lambda sec: (_sl4.append(sec), setattr(_ck4, "t", _ck4.t + sec)))
    assert _sp.wait() == 0.0 and _sl4 == []
    _sp.extend(5.0); _sp.extend(3.0)   # берётся максимум, а не сумма
    assert _sp.wait() == 5.0 and _sl4 == [5.0] and _sp.wait() == 0.0

    # --- download_pixabay_*: окно/429/семафор (cffi_requests.get заглушен) ---
    class _JResp(_Resp):
        def __init__(self, status=200, content=b"", headers=None, body=None):
            super().__init__(status, content, headers)
            self._body = body

        def json(self):
            return self._body

    _OK_PHOTO = {"hits": [{"largeImageURL": "https://cdn.pixabay.com/photo/a.jpg"}]}
    _saved_get2 = cffi_requests.get
    _saved_state2 = (globals()["PIXABAY_API_KEY"], OUTPUT_DIR, FAILED_ITEMS[:], _pixabay_limiter,
                     os.environ.get("PIXABAY_REQUESTS_PER_MINUTE"), sys.argv[:])
    try:
        globals()["PIXABAY_API_KEY"] = "K"
        with tempfile.TemporaryDirectory() as tmp:
            OUTPUT_DIR = tmp

            def _setup(script, rpm=90):
                clk, sleeps, sem_free, calls, held = _Clk(), [], [], [], []

                def _probe():
                    got = [_pexels_pixabay_semaphore.acquire(blocking=False) for _ in range(PEXELS_PIXABAY_CONCURRENCY)]
                    for g in got:
                        if g:
                            _pexels_pixabay_semaphore.release()
                    return all(got)  # True - семафор целиком свободен

                def sl(sec):
                    sem_free.append(_probe())
                    sleeps.append(sec)
                    clk.t += sec

                lim = PixabayApiLimiter(rpm, now_fn=clk, sleep_fn=sl)
                set_pixabay_limiter(lim)

                def fake_get(url, **kw):
                    calls.append(url)
                    held.append(not _probe())  # True - текущий поток держит семафор во время запроса
                    r = script.pop(0)
                    if isinstance(r, Exception):
                        raise r
                    return r

                cffi_requests.get = fake_get
                FAILED_ITEMS.clear()
                return lim, sleeps, sem_free, calls, held

            def _fails(n):
                return [x for x in FAILED_ITEMS if x.startswith(f"{n}: ")]

            # 429 с Reset: 5 -> пауза 6 с, повтор проходит; во сне семафор свободен, в запросе - занят
            lim, sleeps, sem_free, calls, held = _setup([
                _JResp(429, headers={"X-RateLimit-Reset": "5"}), _JResp(200, body=_OK_PHOTO), _Resp(200, jpg)])
            download_pixabay_photo(31, "123")
            assert sleeps == [6.0] and sem_free == [True] and not _fails(31), (sleeps, sem_free, FAILED_ITEMS)
            assert len(calls) == 3 and calls[0] == calls[1] and "pixabay.com/api/?key=K&id=123" in calls[0]
            assert held == [True, True, True], held
            assert os.path.exists(os.path.join(tmp, "31.jpg"))
            assert lim.stats.summary_line() == (
                "Pixabay API: запросов 2, получено 429: 1, повторов: 1, ожиданий места в окне: 0")

            # три 429 подряд и успех на 4-м запросе (3 повтора - допустимо)
            lim, sleeps, sem_free, calls, held = _setup(
                [_JResp(429, headers={"X-RateLimit-Reset": "1"})] * 3 + [_JResp(200, body=_OK_PHOTO), _Resp(200, jpg)])
            download_pixabay_photo(32, "5")
            assert sleeps == [2.0, 2.0, 2.0] and not _fails(32) and all(sem_free)
            assert (lim.stats.requests, lim.stats.rate_limited, lim.stats.retries) == (4, 3, 3)

            # 429 на всех 4 запросах (запрос + 3 повтора): ошибка со словом "429", сразу в backup
            lim, sleeps, sem_free, calls, held = _setup([_JResp(429, headers={"X-RateLimit-Reset": "1"})] * 4)
            download_pixabay_photo(33, "5")
            assert len(calls) == 4 and sleeps == [2.0, 2.0, 2.0] and all(sem_free)
            assert len(_fails(33)) == 1 and "429" in _fails(33)[0], FAILED_ITEMS
            assert classify_failure_message(_fails(33)[0][len("33: "):]) == "429"
            assert (lim.stats.requests, lim.stats.rate_limited, lim.stats.retries) == (4, 4, 3)

            # 429 без заголовка / с мусором (abc, 9999): пауза 61 с
            for _num, _hdr in ((34, {}), (35, {"X-RateLimit-Reset": "abc"}), (36, {"X-RateLimit-Reset": "9999"})):
                lim, sleeps, sem_free, calls, held = _setup(
                    [_JResp(429, headers=_hdr), _JResp(200, body=_OK_PHOTO), _Resp(200, jpg)])
                download_pixabay_photo(_num, "7")
                assert sleeps == [61.0] and not _fails(_num) and sem_free == [True], (_num, sleeps)

            # огромная пауза (Reset=300 -> 301 с > 120): немедленная ошибка без сна и без общей паузы
            lim, sleeps, sem_free, calls, held = _setup([_JResp(429, headers={"X-RateLimit-Reset": "300"})])
            download_pixabay_photo(37, "7")
            assert sleeps == [] and len(calls) == 1 and lim.pause.wait() == 0.0 and sleeps == []
            assert len(_fails(37)) == 1 and "429" in _fails(37)[0] and "не жду" in _fails(37)[0]
            assert lim.stats.retries == 0

            # общая пауза: после 429 в одном потоке следующий запрос (в т.ч. другого номера) ждёт её конца
            lim, sleeps, sem_free, calls, held = _setup([_JResp(200, body={"hits": []}), _JResp(200, body={"hits": []})])
            lim.pause.extend(7.0)
            download_pixabay_video(38, "9")
            assert sleeps == [7.0] and sem_free == [True] and "pixabay.com/api/videos/?key=K&id=9" in calls[0]
            assert len(_fails(38)) == 1 and "Не удалось получить видео Pixabay" in _fails(38)[0]
            download_pixabay_photo(39, "9")   # пауза уже кончилась - без сна
            assert sleeps == [7.0] and lim.stats.requests == 2

            # ожидание места в окне - вне семафора: окно на 1 запрос, второй вызов ждёт 60 с
            lim, sleeps, sem_free, calls, held = _setup(
                [_JResp(200, body=_OK_PHOTO), _Resp(200, jpg), _JResp(200, body=_OK_PHOTO), _Resp(200, jpg)], rpm=1)
            download_pixabay_photo(40, "1")
            assert sleeps == [] and lim.stats.window_waits == 0
            download_pixabay_photo(41, "2")
            assert sleeps == [60.0] and sem_free == [True] and lim.stats.window_waits == 1
            assert not _fails(40) and not _fails(41) and lim.stats.requests == 2

            # прямая ссылка cdn.pixabay.com в окне не считается: окно на 1 запрос, а API-запрос не ждёт
            lim, sleeps, sem_free, calls, held = _setup(
                [_Resp(200, jpg), _JResp(200, body=_OK_PHOTO), _Resp(200, jpg)], rpm=1)
            download_media_item(42, "https://cdn.pixabay.com/photo/2020/a.jpg")
            assert lim.stats.requests == 0 and not _fails(42) and os.path.exists(os.path.join(tmp, "42.jpg"))
            download_pixabay_photo(43, "3")
            assert sleeps == [] and lim.stats.requests == 1 and lim.stats.window_waits == 0

            # PIXABAY_REQUESTS_PER_MINUTE: лениво читается из окружения; неверное значение - остановка
            set_pixabay_limiter(None)
            os.environ["PIXABAY_REQUESTS_PER_MINUTE"] = ""
            assert get_pixabay_limiter().window.max_requests == 99
            assert get_pixabay_limiter() is get_pixabay_limiter()   # один экземпляр на все потоки
            for _bad in ("0", "-5", "abc"):
                set_pixabay_limiter(None)
                os.environ["PIXABAY_REQUESTS_PER_MINUTE"] = _bad
                try:
                    get_pixabay_limiter()
                except ValueError as e:
                    assert "PIXABAY_REQUESTS_PER_MINUTE" in str(e)
                else:
                    raise AssertionError(_bad)
                sys.argv = ["download.py"]   # main() должен остановиться ДО очистки папки и скачивания
                set_pixabay_limiter(None)
                try:
                    main()
                except SystemExit as e:
                    assert e.code == 1, e.code
                else:
                    raise AssertionError(f"main() не остановился при PIXABAY_REQUESTS_PER_MINUTE={_bad!r}")
                assert os.path.isdir(tmp)
    finally:
        cffi_requests.get = _saved_get2
        globals()["PIXABAY_API_KEY"], OUTPUT_DIR = _saved_state2[0], _saved_state2[1]
        FAILED_ITEMS[:] = _saved_state2[2]
        set_pixabay_limiter(_saved_state2[3])
        if _saved_state2[4] is None:
            os.environ.pop("PIXABAY_REQUESTS_PER_MINUTE", None)
        else:
            os.environ["PIXABAY_REQUESTS_PER_MINUTE"] = _saved_state2[4]
        sys.argv = _saved_state2[5]

    print("ok")


