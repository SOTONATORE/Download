# Воркер, ComfyUI и Vast.ai

## Компоненты `Generate/worker/`
Воркер разворачивается непосредственно на стоковом образе Vast.ai (свой Docker-образ и `docker_build.yml` удалены):
- `bootstrap.sh` - начальная подготовка инстанса: распаковка кода репозитория, проверка и установка зависимостей (`aria2c`, `ffmpeg`, `python3`, `httpx`), поиск `COMFY_DIR`, экспорт переменных окружения и передача управления в `setup.sh`.
- `setup.sh` - загрузка весов (`weights_download.sh`), установка GGUF-поддержки при необходимости (`install_gguf.sh`), перезапуск ComfyUI и запуск HTTP-сервера воркера.
- `switch_profile.sh` - переключение активного профиля модели на уже работающем воркере (например, с фото на I2V) с дозагрузкой недостающих весов.
- `weights_download.sh` - скачивание весов через `aria2c` по плану из `core/weights_plan.py` с логированием прогресса (`core/weights_log.py`).
- `install_gguf.sh` - установка кастомных нод GGUF в ComfyUI, если они требуются профилем.
- `server.py` - точка входа HTTP-сервера воркера (`WorkerApp`, порт `WORKER_HTTP_PORT`, по умолчанию `8000`) и re-export подмодулей:
  - `worker_constants.py` - общие константы, пути и регулярные выражения.
  - `worker_logging.py` - маскирование секретов, буфер логов (`LogBuffer`, `LogSegmentStore`) и настройка логирования.
  - `task_manager.py` - очередь задач (`TaskManager`), `DeadManSwitch` и переключение профиля.
  - `niche_refs.py` - копирование референсов ниш и валидация входных данных.
  - `http_handler.py` - HTTP-маршруты (`/health`, `/logs`, `/profile`, `/task`, `/file`, `/ack`).
- `comfy_client.py` и `comfy_output.py` - взаимодействие с API ComfyUI (`127.0.0.1:18188`) и извлечение результатов.
- `telemetry.py` - сбор телеметрии GPU/VRAM и прогресса генерации.
- `pilot_start.sh` - скрипт запуска для пилотных проверок (`pilot-comfyui.yml`).

## Управление очередью и надёжность
- Глубина очереди на карту: `MAX_CARD_QUEUE_DEPTH = 4` (1 активная + 3 в очереди).
- Проблемные хосты фиксируются в `Generate/bad_hosts.txt` через `core/bad_hosts.py`.
- Оркестратор (`core/orchestrator.py`) автоматически контролирует бюджет (`core/budget.py`) и завершает аренду инстансов по окончании работы или ошибке.
