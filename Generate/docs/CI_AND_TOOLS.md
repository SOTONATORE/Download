# CI, Workflows и утилиты

## GitHub Actions Workflows (`.github/workflows/`)

### Бесплатные проверки (CI)
- `generate-tests.yml` - запуск всех unit-тестов (`Generate/tests/`) на Linux.
- `verify_prompts.yml` - проверка генерации и распределения промптов без аренды GPU.
- `generate-test.yml` - тестовый прогон логики генерации.

### GPU-генерация (Vast.ai, платные - запускаются вручную)
- `generate.yml` - основной пайплайн генерации.
- `generate-cartoon.yml` - генерация для ниши `cartoon` (включая `partial_i2v`).
- `pov-cartoon-generate.yml` - генерация для ниши `pov_cartoon`.
- `pilot-comfyui.yml` - пилотный запуск ComfyUI на Vast.ai.
- `test-cartoon-workflows.yml` - проверка workflow ниши `cartoon` на GPU.
- `cleanup_vast.yml` - принудительная очистка/остановка инстансов Vast.ai.

### Диагностика и бенчмарки
- `bench_openrouter_parallel.yml` - бенчмарк параллельных запросов к OpenRouter (`Generate/tools/bench_openrouter_parallel.py`).
- `probe_openrouter.yml` - проверка доступности OpenRouter.
- `vast-probe.yml` - диагностика офферов Vast.ai (`Generate/tools/vast_probe.py`).
- `diagnose_runner_ips.yml` - диагностика IP раннеров GitHub Actions.

## Утилиты `Generate/tools/`
- `bench_openrouter_parallel.py` - замер скорости и стабильности пула ключей OpenRouter.
- `vast_probe.py` - проверка доступных GPU-офферов и плана весов на Vast.ai.

## Тестирование
- Тесты находятся в `Generate/tests/` и рассчитаны на запуск в Linux CI (`generate-tests.yml`).
- Зависимости для разработки и лингвистики: `Generate/requirements-dev.txt`, `Generate/requirements-lang.txt`.
