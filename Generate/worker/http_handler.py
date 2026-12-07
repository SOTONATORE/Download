"""HTTP-обработчик запросов воркера."""
from __future__ import annotations

import hmac
import json
import logging
import os
import tempfile
import traceback
from http.server import BaseHTTPRequestHandler
from typing import Any, Dict, Optional
from urllib.parse import parse_qs

try:
    from .comfy_client import ComfyError
    from .worker_constants import (
        CHUNK_SIZE, LOGS_PATH, LOG_NEXT_HEADER, MAX_BODY_BYTES, MAX_INPUT_IMAGE_BYTES, TOKEN_HEADER,
        _RE_ACK, _RE_FILE, _RE_INPUT_IMAGE, _RE_TASK,
    )
    from .task_manager import (
        BacklogFullError, RangeNotSatisfiableError, SwitchingError, parse_range,
    )
    from .niche_refs import (
        _validate_input_image, _validate_payload, validate_profile_name,
    )
except ImportError:
    from comfy_client import ComfyError
    from worker_constants import (
        CHUNK_SIZE, LOGS_PATH, LOG_NEXT_HEADER, MAX_BODY_BYTES, MAX_INPUT_IMAGE_BYTES, TOKEN_HEADER,
        _RE_ACK, _RE_FILE, _RE_INPUT_IMAGE, _RE_TASK,
    )
    from task_manager import (
        BacklogFullError, RangeNotSatisfiableError, SwitchingError, parse_range,
    )
    from niche_refs import (
        _validate_input_image, _validate_payload, validate_profile_name,
    )

log = logging.getLogger("Generate.worker.server")

def _make_handler(app: "WorkerApp") -> type:
    class Handler(BaseHTTPRequestHandler):
        server_version = "VideogenWorker"
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            log.debug("HTTP: " + format, *args)

        # --- ответы ---
        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:
                self.send_header("Connection", "close")  # клиент не переиспользует сокет после ответа без чтения тела
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, message: str) -> None:
            self._json(status, {"error": message})

        # --- аутентификация (SPEC 8.1) ---
        def _authorized(self) -> bool:
            given = self.headers.get(TOKEN_HEADER)
            if not given:
                self._error(401, "Требуется заголовок аутентификации воркера.")
                return False
            if not hmac.compare_digest(given.encode("utf-8"), app.token.encode("utf-8")):
                self._error(401, "Неверный токен воркера.")
                return False
            app.deadman.touch()
            return True

        # --- маршрутизация ---
        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def _dispatch(self, method: str) -> None:
            path = self.path.split("?", 1)[0]
            if not self._authorized():
                self._drain_body()
                return
            try:
                if path == "/health" and method == "GET":
                    return self._health()
                if path == LOGS_PATH and method == "GET":
                    return self._get_logs()
                if path == "/task" and method == "POST":
                    return self._post_task()
                if path == "/input_image" and method == "POST":
                    return self._post_input_image()
                if path == "/profile" and method == "POST":
                    return self._post_profile()
                m = _RE_TASK.match(path)
                if m and method == "GET":
                    return self._get_task(m.group(1))
                m = _RE_FILE.match(path)
                if m and method == "GET":
                    return self._get_file(m.group(1))
                m = _RE_ACK.match(path)
                if m and method == "POST":
                    return self._post_ack(m.group(1))
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                log.error("Ошибка обработки запроса: %s.", type(exc).__name__)
                try:
                    self._error(500, "Внутренняя ошибка воркера.")
                except OSError:
                    pass
                return
            known = path in ("/health", "/task", "/input_image", "/profile", LOGS_PATH) or _RE_TASK.match(path) \
                or _RE_FILE.match(path) or _RE_ACK.match(path)
            self._drain_body()
            if known:
                self._error(405, "Метод не поддерживается для этого пути.")
            else:
                self._error(404, "Маршрут не найден.")

        def _drain_body(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if 0 < length <= MAX_BODY_BYTES:
                self.rfile.read(length)

        # --- обработчики ---
        def _health(self) -> None:
            ok, gpu, vram_free = False, "", 0
            try:
                stats = app.comfy.check_health()
                devices = stats.get("devices") or []
                dev = devices[0] if devices and isinstance(devices[0], dict) else {}
                gpu = str(dev.get("name") or "")
                vram_free = int(dev.get("vram_free") or 0)
                ok = True
            except (ComfyError, AttributeError, TypeError, ValueError) as exc:
                log.error("Проверка состояния ComfyUI не пройдена: %s.", type(exc).__name__)
            # до файла готовности ok всегда false: веса и ComfyUI ещё не проверены setup.sh (SPEC 8.1)
            # во время переключения профиля ok всегда false: карта не готова принимать клипы (шаг W4)
            # во время переключения и после его сбоя ok всегда false (сбой: карта заменяется, шаг W3)
            body = {"ok": bool(ok and app.is_ready() and app.switch_state not in ("switching", "failed")),
                    "gpu": gpu, "vram_free": vram_free,
                    "busy": app.manager.busy(),
                    "profile": app.profile_name, "switch": app.switch_state,
                    "comfy_alive": app.comfy_alive(),
                    "comfy_state": app.comfy_state()}
            reason = app.failure_reason()
            if reason:  # только при отказе весов: при обычном ожидании ответ прежний (SPEC 8.1)
                body["reason"] = reason
            if app.switch_state == "failed" and app.switch_reason:
                body["switch_reason"] = app.switch_reason
            self._json(200, body)

        def _get_logs(self) -> None:
            """GET /logs[?since=N][&tail=N]: буфер логов текстом, одна запись на строку (только с токеном).

            since=N: только строки с номером больше N (номер строки = её место с 1 в буфере).
            tail действует только без since. Заголовок X-Log-Next: номер последней строки;
            его передают в следующем запросе как since (SPEC 8.4).
            """
            params = parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
            since: Optional[int] = None
            tail: Optional[int] = None
            raw_since = params.get("since", [None])[0]
            if raw_since is not None:
                try:
                    since = int(raw_since)
                except ValueError:
                    since = -1
                if since < 0:
                    return self._error(400, "Параметр «since» должен быть целым неотрицательным числом.")
            raw_tail = params.get("tail", [None])[0]
            if raw_tail is not None and since is None:
                try:
                    tail = int(raw_tail)
                except ValueError:
                    tail = -1
                if tail < 0:
                    return self._error(400, "Параметр «tail» должен быть целым неотрицательным числом.")
            lines, last_index = app.logbuf.read(since=since, tail=tail)
            body = "".join(line + "\n" for line in lines).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header(LOG_NEXT_HEADER, str(last_index))
            self.end_headers()
            self.wfile.write(body)

        def _post_task(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._error(400, "Некорректный заголовок Content-Length.")
            if length <= 0:
                return self._error(400, "Пустое тело запроса.")
            if length > MAX_BODY_BYTES:
                return self._error(413, "Тело запроса слишком большое.")
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                num, prompt, num_frames, seed, refs = _validate_payload(payload)
                input_image = _validate_input_image(payload)
            except (ValueError, UnicodeDecodeError) as exc:
                msg = str(exc) if isinstance(exc, ValueError) and not isinstance(
                    exc, (json.JSONDecodeError, UnicodeDecodeError)) else "Тело запроса — некорректный JSON."
                return self._error(400, msg)
            if input_image is not None and not (app.get_input_dir() / input_image).is_file():
                return self._error(400, f"Входное изображение «{input_image}» не найдено в папке входа ComfyUI.")
            if app.switch_state == "failed":  # сбой переключения: карта больше не принимает клипы
                return self._error(503, "Воркер не готов: переключение модели не удалось, карту нужно заменить.")
            try:
                task_id = app.manager.submit(num, prompt, num_frames, seed,
                                             refs=refs, input_image=input_image)
            except BacklogFullError:
                return self._error(429, "Очередь заполнена, ожидается скачивание готовых клипов")
            except SwitchingError:
                return self._error(503, "Воркер переключает модель, повторите запрос позже.")
            self._json(200, {"task_id": task_id})

        def _post_input_image(self) -> None:
            """POST /input_image?name=clip_<N>.png: атомарная запись входного кадра в папку входа ComfyUI."""
            params = parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "", keep_blank_values=True)
            names = params.get("name", [])
            name = names[0] if len(names) == 1 else ""
            if not name or not _RE_INPUT_IMAGE.fullmatch(name):
                self._drain_body()
                return self._error(400, "Параметр «name» должен иметь вид clip_<число>.png.")
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._error(400, "Некорректный заголовок Content-Length.")
            if length <= 0:
                return self._error(400, "Пустое тело запроса.")
            if length > MAX_INPUT_IMAGE_BYTES:
                self.close_connection = True  # тело не читается: сокет закрывается, хвост не попадёт в следующий запрос
                return self._error(413, "Входное изображение превышает допустимый размер.")
            raw = self.rfile.read(length)
            if len(raw) != length:
                return self._error(400, "Неполное тело запроса.")
            input_dir = app.get_input_dir()
            input_dir.mkdir(parents=True, exist_ok=True)
            target = input_dir / name
            fd, tmp_path = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=str(input_dir))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(raw)
                os.replace(tmp_path, target)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            self._json(200, {"ok": True, "name": name, "size_bytes": len(raw)})

        def _post_profile(self) -> None:
            """POST /profile {"profile": "<имя>"}: принять переключение (202), отказ 400/409."""
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._error(400, "Некорректный заголовок Content-Length.")
            if length <= 0:
                return self._error(400, "Пустое тело запроса.")
            if length > MAX_BODY_BYTES:
                return self._error(413, "Тело запроса слишком большое.")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._error(400, "Тело запроса — некорректный JSON.")
            if not isinstance(data, dict):
                return self._error(400, "Тело запроса должно быть JSON-объектом.")
            error = validate_profile_name(data.get("profile"))
            if error is not None:
                return self._error(400, error)
            status, body = app.request_switch(data["profile"])
            self._json(status, body)

        def _get_task(self, task_id: str) -> None:
            snap = app.manager.snapshot(task_id)
            if snap is None:
                return self._error(404, "Задача не найдена.")
            self._json(200, snap)

        def _post_ack(self, task_id: str) -> None:
            self._drain_body()
            if not app.manager.ack(task_id):
                return self._error(404, "Задача не найдена.")
            self._json(200, {"ok": True})

        def _get_file(self, task_id: str) -> None:
            info = app.manager.file_info(task_id)
            if info is None:
                return self._error(404, "Файл не готов или не найден.")
            path, size = info
            try:
                rng = parse_range(self.headers.get("Range"), size)
            except RangeNotSatisfiableError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Type", "application/json; charset=utf-8")
                body = json.dumps({"error": "Диапазон не может быть удовлетворён."},
                                  ensure_ascii=False).encode("utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            try:
                fh = open(path, "rb")
            except OSError:
                return self._error(404, "Файл не готов или не найден.")
            with fh:
                if rng is None:
                    start, end, status = 0, size - 1, 200
                else:
                    (start, end), status = rng, 206
                length = max(end - start + 1, 0)
                self.send_response(status)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    return Handler


