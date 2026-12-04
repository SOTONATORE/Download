# Документация `Download`

## Разделы
- [PIPELINE.md](PIPELINE.md) - пошаговый пайплайн обработки SRT, генерации запросов, поиска, отбора покрытия, скачивания и публикации.
- [CI_AND_CONFIG.md](CI_AND_CONFIG.md) - параметры запуска `.github/workflows/download.yml`, секреты, транспорт OpenRouter/Gemini и поддерживаемые форматы медиа.

## Структура папки `Download/`
- `normalize_srt.py` - склейка коротких реплик исходного SRT и перенумерация сегментов с `1` в `final.srt` (только stdlib).
- `generate_queries.py` - генерация поисковых запросов по `final.srt` через LLM (OpenRouter / Gemini) со structured output.
- `download_openrouter_transport.py` - обёртка над `Generate/core/openrouter_transport.py` для запросов модуля `Download`.
- `select_coverage.py` - расчёт покрытия хронометража (`coverage_percent`, `coverage_always_seconds`, `intro_seconds`) и маркировка сегментов.
- `search.py` - поиск подходящих фото и видео по стоковым и архивным источникам согласно `sources` и `media_mode`.
- `download.py` - скачивание отобранных медиафайлов (поддерживает также ручной режим списка ссылок `links`).
- `media_formats.py` - определение и валидация поддерживаемых форматов фото/видео.
- `publish_stock.py` - открытие и публикация релизов `ФИНАЛ · СТОКИ` в GitHub Releases (с проверкой хэша `final.srt`).
