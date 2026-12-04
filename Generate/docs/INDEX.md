# Документация `Generate`

## Разделы
- [ARCHITECTURE.md](ARCHITECTURE.md) - архитектура пайплайна: CLI, конфиг, SRT/тайминги, генерация промптов, оркестратор, релизы.
- [NISHES_AND_PROFILES.md](NISHES_AND_PROFILES.md) - ниши (`cartoon`, `pov_cartoon`), `model_profiles`, режим `partial_i2v`, пресеты и стили.
- [WORKER_AND_VAST.md](WORKER_AND_VAST.md) - воркер (`worker/`), Vast.ai, скрипты запуска (`bootstrap.sh`, `setup.sh`, `switch_profile.sh`), загрузка весов и телеметрия.
- [CI_AND_TOOLS.md](CI_AND_TOOLS.md) - GitHub Actions workflows, тесты (`generate-tests.yml`, `verify_prompts.yml`) и утилиты `tools/`.

## Структура папки `Generate/`
- `cli.py` - точка входа CLI (`plan`, `prompts`, `run`, `verify`, `cleanup`, и др.).
- `config.default.yaml` - значения по умолчанию для всех параметров (без секретов).
- `core/` - основная логика пайплайна:
  - `config_loader.py` - загрузка и валидация конфига и профилей.
  - `srt_parser.py`, `srt_optimizer.py`, `timing.py`, `segment_split.py`, `frame_rules.py` - разбор SRT, склейка/разбиение сегментов и расчёт кадров.
  - `cues_loader.py`, `video_value.py`, `missing.py`, `naming.py` - работа с cues, оценкой ценности видео, списком пропусков и именами файлов.
  - `gemini_pool.py`, `openrouter_transport.py`, `gemini_prompts.py`, `gemini_orchestrator.py`, `prompt_pipeline.py`, `prompt_check.py`, `duplicate_check.py` - пул ключей, транспорт OpenRouter/Gemini, генерация и валидация промптов.
  - `orchestrator.py`, `card_roles.py`, `vast_client.py`, `ssh_probe.py`, `bad_hosts.py`, `budget.py`, `weights_plan.py`, `weights_log.py`, `previews.py` - аренда и управление GPU-картами Vast.ai, распределение задач и контроль бюджета.
  - `release_adapter.py`, `release_names.py` - публикация и дозагрузка результатов в GitHub Releases.
  - `log_setup.py`, `model_constants.py` - логирование с маскированием секретов и константы моделей.
- `model_profiles/` - профили моделей (`ltx25`, `zimage_turbo`) и пресеты.
- `Nishes/` - изолированные конфигурации ниш (`cartoon`, `pov_cartoon`).
- `worker/` - HTTP-сервер воркера и bash-скрипты развёртывания ComfyUI на GPU-инстансе.
- `tools/` - вспомогательные скрипты (`bench_openrouter_parallel.py`, `vast_probe.py`).
- `tests/` - unit-тесты (запускаются в Linux CI).
