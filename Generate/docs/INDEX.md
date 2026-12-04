# Документация `Generate`

## Разделы
- [ARCHITECTURE.md](ARCHITECTURE.md) - архитектура пайплайна: CLI, конфиг, SRT/тайминги, генерация промптов, оркестратор, релизы.
- [NISHES_AND_PROFILES.md](NISHES_AND_PROFILES.md) - ниши (`cartoon`, `pov_cartoon`), `model_profiles`, режим `partial_i2v`, пресеты и стили.
- [WORKER_AND_VAST.md](WORKER_AND_VAST.md) - воркер (`worker/`), Vast.ai, скрипты запуска (`bootstrap.sh`, `setup.sh`, `switch_profile.sh`), загрузка весов и телеметрия.
- [CI_AND_TOOLS.md](CI_AND_TOOLS.md) - GitHub Actions workflows, тесты (`generate-tests.yml`, `verify_prompts.yml`) и утилиты `tools/`.

## Структура папки `Generate/`
- **CLI (точка входа и подкоманды):**
  - `cli.py` - парсер аргументов, диспетчер команд, `_read_log_level`, `main()` и re-export подмодулей.
  - `cli_config.py` - загрузка и валидация конфига, профилей, пресетов, SRT, превью и I2V-параметров.
  - `cli_prompts.py` - подготовка и верификация промптов (`prepare_prompts_only`, отчёты, реворк).
  - `cli_run.py` - основные команды запуска (`cmd_check`, `cmd_run`, пилот).
  - `cli_vast_ops.py` - операции с картами Vast.ai (`cmd_kill_cards`, `cmd_watch_heartbeat`, `cmd_cleanup_vast`, `cmd_finalize_release`).
- `config.default.yaml` - значения по умолчанию для всех параметров (без секретов).
- **`core/` - основная логика пайплайна:**
  - Конфиг и SRT/тайминги: `config_loader.py`, `srt_parser.py`, `srt_optimizer.py`, `timing.py`, `segment_split.py`, `frame_rules.py`, `cues_loader.py`, `video_value.py`, `missing.py`, `naming.py`.
  - Промпты и LLM: `gemini_pool.py`, `openrouter_transport.py`, `gemini_orchestrator.py`, `prompt_pipeline.py`, `prompt_check.py`, `duplicate_check.py`, а также модули `gemini_prompts.py` (фасад) -> `gemini_types.py`, `gemini_sentences.py`, `gemini_rules.py`, `gemini_requests.py`, `gemini_style_check.py`, `gemini_parse_validate.py`, `gemini_waves.py`, `gemini_transport.py`.
  - Оркестрация GPU и Vast.ai: `orchestrator.py` (фасад и ядро `Orchestrator`) -> `orch_types.py`, `orch_split.py`, `orch_artifacts.py`, `orch_pilot.py`, `orch_logs.py`, `orch_vast.py`, `orch_dispatch.py`; также `card_roles.py`, `vast_client.py`, `ssh_probe.py`, `bad_hosts.py`, `budget.py`, `weights_plan.py`, `weights_log.py`, `previews.py`.
  - Релизы и утилиты: `release_adapter.py`, `release_names.py`, `log_setup.py`, `model_constants.py`.
- **`worker/` - HTTP-сервер воркера и скрипты ComfyUI:**
  - `server.py` (фасад и `WorkerApp`), `worker_constants.py`, `worker_logging.py`, `task_manager.py`, `niche_refs.py`, `http_handler.py`, `comfy_client.py`, `comfy_output.py`, `telemetry.py`.
  - Скрипты: `bootstrap.sh`, `setup.sh`, `switch_profile.sh`, `weights_download.sh`, `install_gguf.sh`, `pilot_start.sh`.
- `model_profiles/` - профили моделей (`ltx25`, `zimage_turbo`) и пресеты.
- `Nishes/` - изолированные конфигурации ниш (`cartoon`, `pov_cartoon`).
- `tools/` - вспомогательные скрипты (`vast_probe.py`).
- `tests/` - unit-тесты (запускаются в Linux CI).
