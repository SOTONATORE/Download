# Запуск в CI, параметры и форматы (`Download`)

## Workflow `.github/workflows/download.yml`
Запускается вручную (`workflow_dispatch`) с параметрами:
- `srt_path` (по умолчанию `result.srt`) - путь к SRT-файлу в репозитории.
- `sources` - источники: `1` = микс, `2` = архив, `3` = сток.
- `media_mode` - тип медиа: `1` = смешанный (выбирает модель), `2` = только видео, `3` = только фото.
- `text_model` - семейство модели для `generate_queries.py`: `nemotron-super-vl` (по умолчанию), `gemini`, `gemma`, `nemotron`.
- `strict` - проверка запросов: `1` = калибровка (стоп при ошибке), `2` = мягко (предупреждение).
- `coverage_percent` (по умолчанию `100`) - доля хронометража в процентах, закрываемая поиском.
- `intro_seconds` (по умолчанию `1200`) - длительность вступления (только сток, обобщение имён).
- `coverage_always_seconds` (по умолчанию `0`) - начальный участок, который всегда включается в поиск при `coverage_percent < 100`.
- `links` - ручной список ссылок на фото (обходит `generate_queries.py` и `search.py`).

## Секреты окружения
- `GEMINI1..GEMINI10` - ключи Google Gemini API.
- `OPENROUTER1..OPENROUTER10` - ключи OpenRouter API.
- `GITHUB_TOKEN` (`GH_TOKEN`) - права `contents: write` для работы с GitHub Releases.

## Зависимости и форматы
- `normalize_srt.py` использует только стандартную библиотеку Python.
- Для генерации запросов устанавливаются `google-genai`, `pyyaml`, `httpx`.
- Поддерживаемые расширения и правила валидации медиа заданы в `Download/media_formats.py`.
