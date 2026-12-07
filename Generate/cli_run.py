"""Main execution commands (cmd_check, cmd_run) for Generate.cli."""
from __future__ import annotations

import argparse
import os
import re
import threading
from pathlib import Path

try:
    from .cli_config import *  # noqa: F401,F403
    from .cli_prompts import *  # noqa: F401,F403
    from .cli_vast_ops import *  # noqa: F401,F403
except ImportError:
    from cli_config import *  # type: ignore # noqa: F401,F403
    from cli_prompts import *  # type: ignore # noqa: F401,F403
    from cli_vast_ops import *  # type: ignore # noqa: F401,F403

def cmd_check(args: argparse.Namespace) -> int:
    """Проверяет конфигурацию, SRT и наличие missing.txt (без разбора missing)."""
    # --scan-sec проверяется здесь же, до любого вызова Vast (предстартовая проверка workflow)
    _cfg, code = _load_cfg(args.config, {"scan_sec": getattr(args, "scan_sec", None)})
    if code is not None:
        return code

    i2v_mode = bool(getattr(args, "i2v_mode", False))
    photo_profile = getattr(args, "photo_profile", None) or None
    i2v_video_profile = None
    if i2v_mode:
        try:
            (
                intro_minutes,
                intro_video_percent,
                after_intro_video_percent,
                total_video_percent,
                after_half_video_percent,
                min_anim_sec,
            ) = _validate_i2v_params(args)
        except GeminiInputError as e:
            _err(str(e))
            return EXIT_INPUT
        if photo_profile is None:
            _err("Ошибка входных данных: режим --i2v-mode требует --photo-profile.")
            return EXIT_INPUT
        input_code = _check_photo_profile(photo_profile)
        if input_code is not None:
            return input_code
        i2v_video_profile = f"{photo_profile}_i2v"
        input_code = _check_profile_and_preset(i2v_video_profile, PRESET_NONE)
        if input_code is not None:
            return input_code
        try:
            i2v_type = load_profile_type(i2v_video_profile)
        except GeminiInputError as e:
            _err(f"Ошибка входных данных: {e}")
            return EXIT_INPUT
        if i2v_type != "video":
            _err(f"Ошибка входных данных: I2V-профиль «{i2v_video_profile}» имеет тип «{i2v_type}»; "
                 f"нужен профиль с type: video.")
            return EXIT_INPUT

    # семейство текстовой модели; для openrouter нужен хотя бы один ключ OPENROUTER (до любого вызова Vast)
    try:
        family_profile = i2v_video_profile if i2v_mode else (photo_profile or _cfg.model_profile)
        family = resolve_text_family(_cfg, getattr(args, "text_model", None), family_profile)
    except GeminiInputError as e:
        _err(str(e))
        return EXIT_INPUT
    if family[1] == "openrouter":
        try:
            from Generate.core.openrouter_transport import load_openrouter_keys
        except ImportError:  # плоский импорт
            from core.openrouter_transport import load_openrouter_keys  # type: ignore
        try:
            load_openrouter_keys()
        except GeminiInputError as e:
            _err(str(e))
            return EXIT_INPUT

    segments, code = _load_srt(args.srt)
    if code is not None:
        return code

    # содержимое missing.txt здесь НЕ разбирается (отдельный этап, раздел 9)
    if not os.path.isfile(args.missing):
        _err(f"Ошибка входных данных: файл missing не найден: {args.missing}")
        return EXIT_INPUT

    # превью (prompts.txt): проверяются до аренды; при «выкл» файл не читается
    code = _check_previews(getattr(args, "prompts_count", None), getattr(args, "prompts_file", ""),
                           photo_profile)
    if code is not None:
        return code

    try:
        segment_cues = _load_segment_cues(getattr(args, "cues", None), segments)
    except GeminiInputError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT

    print(f"Конфигурация в порядке: {Path(args.config or DEFAULT_CONFIG_PATH).name}")
    print(_text_family_line(_cfg, family))
    print(f"Проверка пройдена. Сегментов в SRT: {len(segments)}")
    if segment_cues is not None:
        print(f"Cues: сопоставлено сегментов {len(segment_cues)} из {len(segments)}")
    if i2v_mode:
        if total_video_percent is not None or after_half_video_percent is not None:
            parts = [f"вступление {intro_minutes:g} мин ({intro_video_percent:g}%)"]
            if total_video_percent is not None:
                parts.append(f"всего {total_video_percent:g}%")
            if after_half_video_percent is not None:
                parts.append(f"после середины {after_half_video_percent:g}%")
            parts.append(f"порог {min_anim_sec:g} с")
            print(f"Режим I2V: фото {photo_profile}, видео {i2v_video_profile}, {', '.join(parts)}")
        else:
            print(f"Режим I2V: фото {photo_profile}, видео {i2v_video_profile}, "
                  f"вступление {intro_minutes:g} мин ({intro_video_percent:g}%), "
                  f"далее {after_intro_video_percent:g}%, порог {min_anim_sec:g} с")
    if previews.count_value(getattr(args, "prompts_count", None)):
        print(f"Превью: файл промптов {args.prompts_file}, вариантов на промпт {args.prompts_count}")
    print(f"srt_hash: {srt_hash(segments)}")
    return EXIT_OK


def _print_summary(s) -> None:
    def g(name, default=0):
        return getattr(s, name, default)

    avg = float(g("avg_render_sec", 0.0))
    print("Итоги запуска:")
    print(f"  нужно сделать клипов: {g('total_needed')}")
    print(f"  готово: {g('completed')}")
    print(f"  с ошибкой: {g('failed')}")
    print(f"  не обработано: {g('pending')}")
    print(f"  уже было в Release: {g('skipped_done')}")
    print(f"  арендовано карт: {g('cards_rented')}")
    print(f"  уничтожено карт: {g('destroyed_cards')}")
    print(f"  среднее время клипа от отправки до выгрузки, с: {avg:.1f}" if avg > 0
          else "  среднее время клипа от отправки до выгрузки, с: нет данных")
    print(f"  потрачено, USD: {float(g('spent_usd', 0.0)):.2f}")
    if g("deadline_reached", False):
        print("  достигнут срок задания: новые клипы не брались")
    if g("budget_exceeded", False):
        print("  достигнут потолок расходов")
    fallback = g("fallback_photos", None) or []
    if fallback:
        print(f"  резервное фото (I2V не удалось): {len(fallback)}")
    if not g("cleanup_ok", True):
        print("  ВНИМАНИЕ: карты могли остаться арендованными, проверьте Vast.ai")


def _pilot_mode(args: argparse.Namespace) -> bool:
    """Флаг пилота ComfyUI; у старых вызовов без атрибута (тесты, прежние аргументы) — выключен."""
    return bool(getattr(args, "pilot", False))


# onstart пилота: карта скачивает pilot_start.sh из коммита, который тестируется, и запускает его с bash
PILOT_START_PATH = "Generate/worker/pilot_start.sh"
PILOT_ONSTART_LOG = "/opt/pilot/onstart.log"
_PILOT_SHA_RE = re.compile(r"[0-9a-f]{40}")
_PILOT_REPO_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def pilot_onstart_cmd(sha: str, repo: str) -> str:
    """Текст onstart пилота для --pilot-start-cmd (workflow подставляет GITHUB_SHA и REPO).

    Скрипт скачивается по raw-адресу коммита и запускается в фоне (setsid nohup bash). Вывод скачивания и скрипта
    дописывается в PILOT_ONSTART_LOG на карте. COMFYUI_ARGS в команду не попадает: он приходит в окружении карты.
    Токенов и секретов в тексте нет. Приватный репозиторий не поддерживается: токен здесь не передаётся.
    Некорректные sha или repo вызывают ValueError до аренды.
    """
    if not isinstance(sha, str) or _PILOT_SHA_RE.fullmatch(sha) is None:
        raise ValueError("коммит пилота (SHA): нужны 40 символов 0-9 и a-f")
    if not isinstance(repo, str) or _PILOT_REPO_RE.fullmatch(repo) is None:
        raise ValueError("репозиторий пилота: нужен вид владелец/имя")
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{PILOT_START_PATH}"
    return (
        f"mkdir -p /opt/pilot && curl -fsSL --max-time 60 {url} -o /opt/pilot/pilot_start.sh"
        f" >> {PILOT_ONSTART_LOG} 2>&1"
        f" && setsid nohup bash /opt/pilot/pilot_start.sh >> {PILOT_ONSTART_LOG} 2>&1 </dev/null &"
    )


def cmd_run(args: argparse.Namespace) -> int:
    """Основной запуск генерации (этапы 4-9)."""
    # None = вход не задан, образ берётся из конфига (стоковый образ, SPEC 8.4, вариант A)
    docker_image = args.docker_image
    if _pilot_mode(args) and not (docker_image or "").strip():
        _err("Ошибка входных данных: пилот ComfyUI требует явного образа (--docker-image).")
        return EXIT_INPUT
    if docker_image is not None and not _pilot_mode(args):
        try:
            docker_image = _resolve_docker_image(docker_image)
        except ValueError as e:
            _err(f"Ошибка входных данных: {e}")
            return EXIT_INPUT
    # входы workflow (None = не задано) переопределяют config.default.yaml и проверяются так же
    overrides = {
        "limit_clips": args.limit_clips,
        "max_cards": args.max_cards,
        "budget_limit_usd": args.budget_limit,
        "min_balance_usd": args.min_balance_usd,
        "model_profile": args.model_profile,
        "preset": args.preset,
        "gpu_name": args.gpu_name,
        "min_price_per_hour": args.min_price_per_hour,
        "max_price_per_hour": args.max_price_per_hour,
        "min_reliability": args.min_reliability,
        "min_inet_mbps": args.min_inet_mbps,
        "min_inet_up_mbps": args.min_inet_up_mbps,
        "max_inet_price_per_tb": args.max_inet_price_per_tb,
        "docker_image": docker_image,
        "disk_gb": args.disk_gb,
        "silent_host_timeout_min": args.silent_host_timeout_min,
        # схема конфига принимает только целые 0 и 1 (не bool): флаг переводится в 1 или 0
        "verified": None if args.verified is None else int(args.verified),
        # режим аренды: None (не задан) не переопределяет config.default.yaml
        "rental_type": args.rental_type,
        # окно сбора цен, с: None (не задано) не переопределяет config.default.yaml
        "scan_sec": getattr(args, "scan_sec", None),
    }
    cfg, code = _load_cfg(args.config, overrides)
    if code is not None:
        return code

    i2v_mode = bool(getattr(args, "i2v_mode", False))
    photo_profile = getattr(args, "photo_profile", None) or None
    i2v_video_profile = None
    intro_minutes = 3.0
    intro_video_percent = 70.0
    after_intro_video_percent = 10.0
    total_video_percent = None
    after_half_video_percent = None
    min_anim_sec = 2.5
    if i2v_mode:
        try:
            (
                intro_minutes,
                intro_video_percent,
                after_intro_video_percent,
                total_video_percent,
                after_half_video_percent,
                min_anim_sec,
            ) = _validate_i2v_params(args)
        except GeminiInputError as e:
            _err(str(e))
            return EXIT_INPUT
        if photo_profile is None:
            _err("Ошибка входных данных: режим --i2v-mode требует --photo-profile.")
            return EXIT_INPUT
        i2v_video_profile = f"{photo_profile}_i2v"

    # семейство текстовой модели: --text-model, text_model профиля или default_text_model (ошибка входа = код 2)
    try:
        family_profile = i2v_video_profile if i2v_mode else (photo_profile or cfg.model_profile)
        family = resolve_text_family(cfg, getattr(args, "text_model", None), family_profile)
    except GeminiInputError as e:
        _err(str(e))
        return EXIT_INPUT

    segments, code = _load_srt(args.srt)
    if code is not None:
        return code
    if not os.path.isfile(args.missing):
        _err(f"Ошибка входных данных: файл missing не найден: {args.missing}")
        return EXIT_INPUT
    # постоянный список плохих машин (SPEC 3, 8.2): читается один раз, до любых трат
    try:
        excluded_machines = load_bad_hosts()
    except BadHostsError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    # профиль модели и пресет: до клиентов Vast/Gemini, поиска цен и аренды (одна проверка, см. docstring)
    input_code = _check_profile_and_preset(cfg.model_profile, cfg.preset)
    if input_code is not None:
        return input_code
    # видеопрофиль должен иметь тип video: фото задаются отдельно через --photo-profile
    try:
        video_type = load_profile_type(cfg.model_profile)
    except GeminiInputError as e:
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    if video_type != "video":
        _err(f"Ошибка входных данных: видеопрофиль «{cfg.model_profile}» имеет тип «{video_type}»; "
             f"фото задаются через --photo-profile.")
        return EXIT_INPUT
    if photo_profile is not None:
        input_code = _check_photo_profile(photo_profile)
        if input_code is not None:
            return input_code
    if i2v_mode:
        input_code = _check_profile_and_preset(i2v_video_profile, cfg.preset)
        if input_code is not None:
            return input_code
        try:
            i2v_type = load_profile_type(i2v_video_profile)
        except GeminiInputError as e:
            _err(f"Ошибка входных данных: {e}")
            return EXIT_INPUT
        if i2v_type != "video":
            _err(f"Ошибка входных данных: I2V-профиль «{i2v_video_profile}» имеет тип «{i2v_type}»; "
                 f"нужен профиль с type: video.")
            return EXIT_INPUT
    # segments: all в profile.yaml ниши (фото): ошибка значения — до любых трат и аренды карт
    try:
        segments_all = photo_profile is not None and _segments_mode(photo_profile) == "all"
    except GeminiInputError as e:
        _err(str(e))
        return EXIT_INPUT

    # текущий шаг подготовки: нужен, чтобы при ошибке назвать место, не раскрывая текст чужого исключения
    stage = "таймингов и промптов"
    try:
        timing = _build_timing(cfg, cfg.model_profile)
        # сырой ответ (диагностика, только при debug.dump_raw_responses в профиле): <артефакт>/raw; без fail_fast
        # каталог больше ни для чего не используется, поэтому прочие ниши не меняются
        raw_dir = str(Path(args.artifact_dir) / "raw") if getattr(args, "artifact_dir", "") else None
        # raw_dir — только при заданном --artifact-dir: без него вызов прежний, без лишнего именованного аргумента
        raw_kw = {"raw_dir": raw_dir} if raw_dir else {}
        segment_cues = _load_segment_cues(getattr(args, "cues", None), segments)
        cues_kw = {"segment_cues": segment_cues} if segment_cues is not None else {}
        prompt_cfg = _build_prompt_config(cfg.model_profile, cfg.gemini_batch_size, cfg.preset,
                                          **raw_kw, **cues_kw, **_srt_kwargs(cfg.model_profile, args.srt))
        photo_prompt_cfg = (_build_prompt_config(photo_profile, cfg.gemini_batch_size, cfg.preset,
                                                 **raw_kw, **cues_kw, **_srt_kwargs(photo_profile, args.srt))
                            if photo_profile is not None else None)
        i2v_video_cfg = None
        i2v_timing = None
        if i2v_mode:
            i2v_timing = _build_timing(cfg, i2v_video_profile)
            i2v_video_cfg = _build_prompt_config(
                i2v_video_profile, cfg.gemini_batch_size, cfg.preset,
                **raw_kw, **cues_kw, **_srt_kwargs(i2v_video_profile, args.srt))
        # пилот: ни Gemini, ни Release не нужны (клиенты не создаются)
        stage = "текстового транспорта"
        transport = None if _pilot_mode(args) else _make_transport(cfg, family)
        stage = "хранилища Release"
        store = None if _pilot_mode(args) else _make_release_store(args.repo)
        stage = "клиента Vast"
        vast = VastClient(debug_logs=bool(getattr(args, "debug_logs", False)))
    except VastError as e:
        _err(f"Ошибка запуска: {e}")
        return EXIT_INPUT if e.exit_code == EXIT_INPUT else EXIT_RUNTIME
    except Exception as e:  # noqa: BLE001
        exit_code = EXIT_INPUT if getattr(e, "exit_code", None) == EXIT_INPUT else EXIT_RUNTIME
        if hasattr(e, "exit_code"):
            # свои ошибки проекта: текст уже безопасен (у них есть exit_code)
            _err(f"Ошибка подготовки запуска: {e}")
        else:
            # чужое исключение: тип и место; текст не печатаем, он может содержать значения ключей (SPEC 0.1)
            _err(f"Ошибка подготовки запуска ({type(e).__name__}) на этапе «{stage}».")
        return exit_code

    offer_filter = OfferFilter(
        gpu_name=cfg.gpu_name or None,
        min_price=cfg.min_price_per_hour,
        max_price=cfg.max_price_per_hour,
        min_reliability=cfg.min_reliability,
        min_inet_mbps=cfg.min_inet_mbps,
        min_inet_up_mbps=cfg.min_inet_up_mbps,
        max_inet_price_per_tb=cfg.max_inet_price_per_tb,
        interruptible=cfg.interruptible,
        verified=cfg.verified,
        # диск предложения не меньше запрошенного (disk_gb входа); пилот этим фильтром не ограничивается
        min_disk_gb=0.0 if _pilot_mode(args) else float(cfg.disk_gb),
        # версия CUDA драйвера и скорость диска из конфига (ключи min_cuda_max, min_disk_bw_mbps)
        min_cuda_max=float(cfg.min_cuda_max),
        min_disk_bw_mbps=float(cfg.min_disk_bw_mbps),
        min_cpu_ram_gb=float(cfg.min_cpu_ram_gb),
        # страны, предложения из которых исключаются (ключ exclude_countries)
        exclude_countries=list(cfg.exclude_countries),
    )

    # превью: ошибка входа до аренды карт (тот же проверяющий код, что в check)
    code = _check_previews(args.prompts_count, args.prompts_file, photo_profile)
    if code is not None:
        return code

    stop = threading.Event()
    previous_handlers = _install_stop_handlers(stop)
    try:
        # предстартовая проверка Vast API и кредита: до поиска предложений и любого вызова Gemini
        code = _vast_preflight(vast, cfg.min_balance_usd)
        if code is not None:
            return code
        summary = run_generation(
            segments,
            args.missing,
            prompt_cfg,
            timing,
            store,
            vast,
            transport,
            args.prompts_path,
            max_cards=cfg.max_cards,
            # опрос задач карты каждую секунду; Vast и heartbeat остаются на 10 с (poll_interval по умолчанию)
            task_poll_interval_sec=1.0,
            photo_profile=photo_profile,
            photo_prompt_cfg=photo_prompt_cfg,
            # список клипов из всех сегментов SRT (segments: all в profile.yaml ниши); по умолчанию — missing.txt
            segments_all=segments_all,
            # превью из prompts.txt: «выкл» = не делаются
            prompts_file=args.prompts_file or None,
            prompts_count=args.prompts_count or previews.PREVIEW_COUNT_OFF,
            budget_limit_usd=cfg.budget_limit_usd,
            limit_clips=cfg.limit_clips,
            repo=args.repo,
            run_id=args.run_id,
            # номер сборки воркера (SPEC 8.4): проверяется оркестратором до трат; пилот его не использует
            worker_build=args.worker_build,
            profile=cfg.model_profile,
            release_tag=args.release_tag,
            offer_filter=offer_filter,
            # надбавка к ставке bid из конфига (bid_margin, как MARGIN в vast_stable_run.sh)
            bid_margin=cfg.bid_margin,
            excluded_machines=excluded_machines,
            docker_image=cfg.docker_image,
            disk_gb=cfg.disk_gb,
            silent_host_timeout_min=cfg.silent_host_timeout_min,
            job_deadline_min=cfg.job_deadline_min,
            worker_idle_timeout_min=cfg.worker_idle_timeout_min,
            # мониторинг весов и готовности (SPEC 8.2): пороги из конфига, без литералов в оркестраторе
            speed_check_at_pct=cfg.speed_check_at_pct,
            progress_step_pct=cfg.progress_step_pct,
            stall_timeout_min=cfg.stall_timeout_min,
            stage_max_min=cfg.stage_max_min,
            worker_ready_timeout_min=cfg.worker_ready_timeout_min,
            task_accept_timeout_min=cfg.task_accept_timeout_min,
            heartbeat_interval_sec=cfg.heartbeat_interval_sec,
            monitor_interval_sec=cfg.monitor_interval_sec,
            min_inet_mbps=cfg.min_inet_mbps,
            # логи карты через Vast при снятии без логов воркера (SPEC 8.4): из конфига
            vast_logs_attempts=cfg.vast_logs_attempts,
            vast_logs_pause_sec=cfg.vast_logs_pause_sec,
            # окно сбора цен перед первой арендой (SPEC 8.2): значения из конфига
            scan_sec=cfg.scan_sec,
            scan_step_sec=cfg.scan_step_sec,
            # лимит запросов аренды за запуск (9е-3, max_rent_tries из конфига)
            max_rent_tries=cfg.max_rent_tries,
            # фильтр стабильности (этап 9е-2, как PARSE_RANK в vast_stable_run.sh): порог и разброс из конфига
            stable_min_price=cfg.min_price_per_hour,
            stable_max_spread=cfg.stable_max_spread,
            # файл heartbeat для наблюдателя (этап 7, SPEC 8.3 а); по умолчанию не пишется
            heartbeat_path=getattr(args, "heartbeat_path", None),
            filename_template=cfg.filename_template,
            clip_name_width=cfg.clip_name_width,
            release_asset_limit=cfg.release_asset_limit,
            gemini_options=_gemini_options(cfg, family),
            log_level=getattr(args, "log_level", "INFO"),
            stop_event=stop,
            pilot=_pilot_mode(args),
            # пустая команда не передаётся дальше (None): onstart в payload не попадает
            pilot_start_cmd=(getattr(args, "pilot_start_cmd", "") or "").strip() or None,
            # артефакт запуска (SPEC 10.4): каталог задаёт workflow; пусто = не ведётся
            artifact_dir=(getattr(args, "artifact_dir", "") or None),
            srt_path=args.srt,
            **({
                "i2v_mode": True,
                "intro_seconds": intro_minutes * 60.0,
                "intro_video_percent": intro_video_percent,
                "after_intro_video_percent": after_intro_video_percent,
                "total_video_percent": total_video_percent,
                "after_half_video_percent": after_half_video_percent,
                "min_anim_sec": min_anim_sec,
                "i2v_video_cfg": i2v_video_cfg,
                "i2v_video_profile": i2v_video_profile,
                "i2v_timing": i2v_timing,
            } if i2v_mode else {}),
        )
    except ReleaseStartError as e:
        # служебный релиз или файл запуска не загружены: остановка до трат, код 2 (SPEC 9.1, E1)
        _err(f"Ошибка выдачи в релиз: {e}")
        return EXIT_INPUT
    except GeminiInputError as e:
        # ошибка входа из оркестратора (run_id, номер сборки): код 2, текст на русском, карт не арендовано
        _err(f"Ошибка входных данных: {e}")
        return EXIT_INPUT
    finally:
        _restore_handlers(previous_handlers)
        close = getattr(vast, "close", None)
        if callable(close):
            close()

    _print_summary(summary)
    return EXIT_OK if int(getattr(summary, "exit_code", EXIT_RUNTIME)) == EXIT_OK else EXIT_RUNTIME


# проверка списка карт Vast (fix 4): пустой или сбойный список — неизвестный результат, а не «карт нет»
LIST_RETRY_ATTEMPTS = 3          # попыток получить список экземпляров (всего, включая первую)
LIST_RETRY_PAUSE_SEC = 5.0       # пауза между попытками списка, сек
LIST_UNRELIABLE_LINE = ("Список карт Vast ненадёжен (пустой или с ошибкой): наличие карт не подтверждено, "
                        "уборка не завершена.")



__all__ = [
    'cmd_check',
    '_print_summary',
    '_pilot_mode',
    'PILOT_START_PATH',
    'PILOT_ONSTART_LOG',
    '_PILOT_SHA_RE',
    '_PILOT_REPO_RE',
    'pilot_onstart_cmd',
    'cmd_run',
    'LIST_RETRY_ATTEMPTS',
    'LIST_RETRY_PAUSE_SEC',
    'LIST_UNRELIABLE_LINE',
]

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
