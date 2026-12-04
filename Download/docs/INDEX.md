# Документация `Download`

## Разделы
- [PIPELINE.md](PIPELINE.md) - пошаговый пайплайн обработки SRT, генерации запросов, поиска, отбора покрытия, скачивания и публикации.
- [CI_AND_CONFIG.md](CI_AND_CONFIG.md) - параметры запуска `.github/workflows/download.yml`, секреты, транспорт OpenRouter/Gemini и поддерживаемые форматы медиа.

## Структура папки `Download/`
Модуль `Download/` полностью независим от `Generate/`.

- **Нормализация и публикация:**
  - `normalize_srt.py` - склейка коротких реплик исходного SRT и перенумерация сегментов с `1` в `final.srt` (только stdlib).
  - `select_coverage.py` - расчёт покрытия хронометража (`coverage_percent`, `coverage_always_seconds`, `intro_seconds`).
  - `media_formats.py` - определение и валидация поддерживаемых форматов фото/видео.
  - `publish_stock.py` - открытие и публикация релизов `ФИНАЛ · СТОКИ` в GitHub Releases.
  - `download_openrouter_transport.py` - автономный OpenRouter-транспорт для модуля `Download`.
- **Генерация поисковых запросов (`generate_queries.py` и подмодули):**
  - `generate_queries.py` - точка входа CLI (`main()`) и re-export.
  - `gq_config.py` - константы, парсеры режимов, системная инструкция, модели ошибок.
  - `gq_srt.py` - разбор SRT и склейка сегментов в предложения.
  - `gq_prompt.py` - сборка промптов и контекста.
  - `gq_errors.py` - разбор кодов ошибок API, квот и задержек.
  - `gq_normalize.py` - нормализация ответов модели и чистка ключевых слов.
  - `gq_validate.py` - валидация записей и подготовка repair-раундов.
  - `gq_llm.py` - вызовы Gemini/OpenRouter с ретраями и preflight-проверкой схемы.
  - `gq_checkpoint.py` - чтение/сохранение чекпоинтов.
  - `gq_pool.py` - пул ключей, параллельный запуск батчей и repair-цикл.
  - `gq_self_test.py` - встроенный self-test.
- **Поиск медиа (`search.py` и подмодули):**
  - `search.py` - фасад, `main()` и re-export.
  - `search_config.py` - константы, режимы, длительности и атомарная запись JSON.
  - `search_filters.py` - проверка лицензий, блок-листов и фильтрация по сущностям.
  - `search_rate.py` - статистика, rate-limiters, скользящие окна и временные закрытия сайтов.
  - `search_models.py` - датаклассы (`SegmentSpec`, `Candidate`, `Context`).
  - `search_scoring.py` - CLIP-скоринг и кэш эмбеддингов.
  - `search_http.py` - асинхронный HTTP-клиент с ретраями и кэшем поиска.
  - `search_sites.py` - провайдеры поиска (Pexels, Pixabay, Wikimedia, NASA, LOC).
  - `search_pipeline.py` - загрузка превью, каскад поиска, обработка сегментов и backup-проход.
  - `search_cli.py` - оркестрация поиска и CLI.
  - `search_selftest.py` - встроенный self-test.
- **Скачивание медиа (`download.py` и подмодули):**
  - `download.py` - точка входа CLI (`main()`) и re-export.
  - `dl_config.py` - константы, заголовки, учёт ошибок скачивания.
  - `dl_ratelimit.py` - rate-limiters, обработка 429 и лимиты Pixabay API.
  - `dl_duration.py` - проверка реальной длительности скачанных видео через `ffprobe`.
  - `dl_media_io.py` - классификация источников, сохранение медиа и политика ретраев.
  - `dl_sources.py` - загрузчики по сайтам (Wikimedia, Pixabay, Pexels, Coverr, LOC, `yt-dlp`).
  - `dl_runner.py` - парсинг ссылок, счётчик прогресса и скачивание с backup URL.
  - `dl_selftest.py` - встроенный self-test.
