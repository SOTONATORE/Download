# Архитектура `Generate`

## Общий поток работы
1. **Конфигурация (`core/config_loader.py`)**
   Приоритет слоёв: `config.default.yaml` -> аргументы CLI / входы workflow -> переменные окружения (секреты).
   Секреты (`GEMINI1..GEMINI10`, `OPENROUTER1..OPENROUTER10`, `GEN_VAST_API_KEY`) никогда не хранятся в конфигах.
2. **Подготовка SRT и таймингов (`core/srt_parser.py`, `core/srt_optimizer.py`, `core/timing.py`, `core/segment_split.py`, `core/frame_rules.py`)**
   - Чтение `final.srt` (или `result.srt`) и приведение сегментов к рабочим длительностям (`clip_min_sec`, `clip_max_sec`, `tail_pad_sec`).
   - Расчёт количества кадров под требования модели (например, правило `8k + 1` для LTX).
   - Поддержка `montage_cues.json` (`core/cues_loader.py`) и оценки видео-ценности (`core/video_value.py`) для выбора сегментов под анимацию.
3. **Генерация и проверка промптов (`core/prompt_pipeline.py`, `core/gemini_prompts.py`, `core/gemini_orchestrator.py`)**
   - Поддерживаются семейства текстовых моделей из `config.default.yaml`: `nemotron-super-vl` (по умолчанию), `nemotron`, `gemma` (через `core/openrouter_transport.py`) и `gemini` (через `core/gemini_pool.py`).
   - Батчевая генерация промптов с проверкой стиля, ограничений и дубликатов (`core/prompt_check.py`, `core/duplicate_check.py`).
4. **Оркестрация GPU-воркеров (`core/orchestrator.py`, `core/vast_client.py`, `core/card_roles.py`)**
   - Поиск и аренда GPU-карт на Vast.ai с учётом бюджета (`core/budget.py`) и чёрного списка плохих хостов (`core/bad_hosts.py`, `Generate/bad_hosts.txt`).
   - Проверка доступности по SSH (`core/ssh_probe.py`), запуск `worker/bootstrap.sh`.
   - Постоянная подкачка очереди на каждую карту (`MAX_CARD_QUEUE_DEPTH = 4`: 1 активная + 3 в очереди, включая предзагрузку входных изображений для I2V), чтобы GPU не простаивали.
5. **Публикация результатов (`core/release_adapter.py`, `core/release_names.py`)**
   - `release_adapter.py` - единственное место в `core/`, работающее с `gh` и `GITHUB_*`.
   - Сохранение готовых клипов и промежуточных данных в GitHub Releases с поддержкой докачки (`resume`).

## Правила переносимости (`tests/test_structure.py`)
- `core/` не импортирует `app`.
- Вне `release_adapter.py` запрещены вызовы `gh` и обращения к `GITHUB_*`.
- `cli.py` читает из окружения только `GEN_LOG_LEVEL`.
- `core/log_setup.py` маскирует секреты по именам и не читает `os.environ`.
