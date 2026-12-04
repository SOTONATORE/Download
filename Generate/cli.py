"""Точка входа второй части: ``python -m Generate.cli <команда> [параметры]``.

Команды:
    check       проверка конфигурации и входных файлов (SRT разбирается, missing.txt существует);
    run         основной запуск генерации (оркестратор, Gemini, Vast.ai, Release);
    kill-cards  уничтожение арендованных карт по метке (шаг ``if: always()``);
    watch-heartbeat  наблюдатель heartbeat: фоновый процесс шага run (SPEC 8.3 а);
    cleanup-vast  уборка забытых карт по метке и статусу запуска (SPEC 8.3 г; cleanup_vast.yml);
    finalize-release  выдача уже готовых клипов: prompts.json и generated_links.txt (ФИНАЛ · ГЕНЕРАЦИЯ)
                (шаг ``if: always()``, в том числе после отмены запуска).

Коды завершения:
    0  успех (в том числе «генерировать нечего»);
    2  ошибка входных данных или конфигурации до любых трат (нет файла, битый SRT,
       неверный config, неверные аргументы);
    3  прочая ошибка выполнения или частичный результат.

Настройки: значения по умолчанию берутся из Generate/config.default.yaml через
Generate/core/config_loader.py (схема проверяется, см. SPEC 3). Входы workflow
(аргументы CLI) переопределяют файл и проходят ту же проверку. Секреты сюда не попадают.

Ключи читаются только внутри клиентов и нигде не печатаются (SPEC 0.1).
Из окружения читается только GEN_LOG_LEVEL (INFO или DEBUG, по умолчанию INFO);
он же передаётся карте. Репозиторий и номер запуска передаются явными параметрами
командной строки (--repo, --run-id). Стандартная библиотека, httpx и PyYAML (конфиг).
Пути не зашиты: берутся из параметров.
"""
from __future__ import annotations

import argparse

try:
    from .cli_config import *  # noqa: F401,F403
    from .cli_prompts import *  # noqa: F401,F403
    from .cli_vast_ops import *  # noqa: F401,F403
    from .cli_run import *  # noqa: F401,F403
except ImportError:
    from cli_config import *  # type: ignore # noqa: F401,F403
    from cli_prompts import *  # type: ignore # noqa: F401,F403
    from cli_vast_ops import *  # type: ignore # noqa: F401,F403
    from cli_run import *  # type: ignore # noqa: F401,F403

def _add_i2v_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--i2v-mode", action="store_true", default=False,
                   help="режим частичной I2V-анимации: фото для всех сегментов + I2V-видео для выбранных")
    p.add_argument("--intro-minutes", type=float, default=3.0,
                   help="длина вступления для I2V, минут (по умолчанию 3.0)")
    p.add_argument("--intro-video-percent", type=float, default=70.0,
                   help="доля I2V-видео во вступлении, %% (по умолчанию 70.0)")
    p.add_argument("--after-intro-video-percent", type=float, default=10.0,
                   help="доля I2V-видео после вступления (устаревший псевдоним), %% (по умолчанию 10.0)")
    p.add_argument("--total-video-percent", type=float, default=20.0,
                   help="общая доля I2V-видео по ролику, %% (по умолчанию 20.0)")
    p.add_argument("--after-half-video-percent", type=float, default=5.0,
                   help="доля I2V-видео во второй половине ролика, %% (по умолчанию 5.0)")
    p.add_argument("--min-anim-sec", type=float, default=2.5,
                   help="минимальная длительность сегмента для I2V-анимации, с (по умолчанию 2.5)")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--srt", default=DEFAULT_SRT,
                        help=f"путь к файлу SRT (по умолчанию {DEFAULT_SRT})")
    common.add_argument("--missing", default=DEFAULT_MISSING,
                        help=f"путь к файлу missing (по умолчанию {DEFAULT_MISSING})")
    common.add_argument("--config", default=None,
                        help="путь к файлу конфигурации (по умолчанию Generate/config.default.yaml)")
    common.add_argument("--cues", default=None,
                        help=f"путь к файлу {DEFAULT_CUES} (подсказки монтажа); «none» = не использовать")

    parser = argparse.ArgumentParser(
        prog="python -m Generate.cli",
        description="Вторая часть: генерация клипов по SRT.",
    )
    sub = parser.add_subparsers(dest="command", metavar="команда", required=True)

    # функции берутся из модуля при каждом вызове (удобно подменять в тестах)
    check_p = sub.add_parser("check", parents=[common],
                             help="проверить конфигурацию и входные файлы")
    check_p.add_argument("--scan-sec", type=_parse_scan_sec, default=None,
                         help="окно сбора цен, с (целое > 0); пусто = из конфига")
    check_p.add_argument("--text-model", default=None,
                         help="семейство текстовой модели: gemini, gemma, nemotron (по умолчанию из конфига)")
    check_p.add_argument("--prompts-file", default="",
                         help="файл промптов для превью (prompts.txt); проверяется только при переключателе 1..4")
    check_p.add_argument("--prompts-count", default=previews.PREVIEW_COUNT_OFF,
                         choices=previews.PREVIEW_COUNT_CHOICES,
                         help="превью: вариантов на промпт (выкл, 1, 2, 3, 4)")
    check_p.add_argument("--photo-profile", default=None,
                         help="фото-профиль; пусто = фото-модель выключена (нужен для превью)")
    _add_i2v_args(check_p)
    check_p.set_defaults(func=lambda a: cmd_check(a))

    # Значения None = «не задано во входах»: берутся из конфига (см. cmd_run).
    run_p = sub.add_parser("run", parents=[common], help="основной запуск генерации")
    run_p.add_argument("--limit-clips", type=int, default=None,
                       help="0 = все номера; N > 0 = первые N (пробный прогон); по умолчанию из конфига")
    run_p.add_argument("--release-tag", default=None, help="тег Release (необязательно)")
    run_p.add_argument("--max-cards", type=int, default=None,
                       help="потолок параллельных карт; по умолчанию из конфига")
    run_p.add_argument("--budget-limit", type=float, default=None,
                       help="жёсткий потолок расходов на запуск, USD; по умолчанию из конфига")
    run_p.add_argument("--min-balance-usd", type=float, default=None,
                       help="минимальный кредит Vast.ai для старта, USD; по умолчанию из конфига")
    run_p.add_argument("--model-profile", default=None,
                       help="профиль модели; по умолчанию из конфига")
    run_p.add_argument("--preset", default="none",
                       help="пресет профиля; none = без пресета (файл пресета проверяется до аренды)")
    run_p.add_argument("--text-model", default=None,
                       help="семейство текстовой модели: gemini, gemma, nemotron (по умолчанию из конфига)")
    run_p.add_argument("--photo-profile", default=None,
                       help="профиль фото (type: image); по умолчанию фото не делаются")
    run_p.add_argument("--repo", default="",
                       help="репозиторий owner/name (передаётся явно)")
    run_p.add_argument("--run-id", default="",
                       help="номер запуска (передаётся явно)")
    run_p.add_argument("--prompts-path", default=DEFAULT_PROMPTS,
                       help=f"путь к файлу промптов (по умолчанию {DEFAULT_PROMPTS})")
    run_p.add_argument("--prompts-file", default="",
                       help="файл промптов для превью (prompts.txt); пусто = превью не делаются")
    run_p.add_argument("--prompts-count", default=previews.PREVIEW_COUNT_OFF,
                       choices=previews.PREVIEW_COUNT_CHOICES,
                       help="превью: вариантов на промпт (выкл, 1, 2, 3, 4)")
    run_p.add_argument("--gpu-name", default=None,
                       help="модель GPU для поиска; пустая строка = любая; по умолчанию из конфига")
    run_p.add_argument("--min-price-per-hour", type=float, default=None,
                       help="нижняя граница цены, USD/час; по умолчанию из конфига")
    run_p.add_argument("--max-price-per-hour", type=float, default=None,
                       help="верхняя граница цены, USD/час; по умолчанию из конфига")
    run_p.add_argument("--min-reliability", type=float, default=None,
                       help="минимальная надёжность хоста, от 0 до 1; по умолчанию из конфига")
    run_p.add_argument("--min-inet-mbps", type=float, default=None,
                       help="минимальная скорость входящего канала, Мбит/с; по умолчанию из конфига")
    run_p.add_argument("--min-inet-up-mbps", type=float, default=None,
                       help="минимальная скорость исходящего канала, Мбит/с; по умолчанию из конфига")
    run_p.add_argument("--max-inet-price-per-tb", type=float, default=None,
                       help="потолок цены трафика карты, USD за ТБ (загрузка и выгрузка); по умолчанию из конфига")
    run_p.add_argument("--docker-image", default=None,
                       help="образ Docker для карты Vast.ai; не задано = из конфига (стоковый образ)")
    run_p.add_argument("--worker-build", default="",
                       help="номер коммита сборки воркера (SHA) для оркестратора и onstart")
    run_p.add_argument("--artifact-dir", default="",
                       help="каталог артефакта запуска (SPEC 10.4); пусто = не вести")
    run_p.add_argument("--heartbeat-path", default=None,
                       help="путь файла heartbeat (JSON, для наблюдателя); по умолчанию не пишется")
    run_p.add_argument("--disk-gb", type=int, default=None,
                       help="размер диска для карты Vast.ai, ГБ; по умолчанию из конфига")
    run_p.add_argument("--silent-host-timeout-min", type=int, default=None,
                       help="таймаут первого ответа хоста, минут; по умолчанию из конфига")
    run_p.add_argument("--scan-sec", type=_parse_scan_sec, default=None,
                       help="окно сбора цен перед первой арендой, с (целое > 0); пусто = из конфига")
    run_p.add_argument("--rental-type", type=_parse_rental_type, default=None,
                       help="режим аренды карт: interruptible или on-demand (пусто = из конфига)")
    run_p.add_argument("--verified", type=_parse_verified, default=None,
                       help="только проверенные хосты Vast: 1 = да, 0 = нет; "
                            "другие значения недопустимы; без флага берётся из конфига")
    run_p.add_argument("--pilot", action="store_true", default=False,
                       help="пилот ComfyUI: одна карта, без воркера, весов и Release; метка pilot-<run-id>")
    run_p.add_argument("--pilot-start-cmd", default="",
                       help="команда старта ComfyUI в пилоте (UNVERIFIED); пусто = не передавать; пилот запускает pilot_start.sh из коммита")
    run_p.add_argument("--debug-logs", action="store_true", default=False,
                       help="сырой журнал обмена с Vast: запросы и ответы в лог, секреты маскируются")
    _add_i2v_args(run_p)
    run_p.set_defaults(func=lambda a: cmd_run(a))

    kill_p = sub.add_parser("kill-cards", help="уничтожить арендованные карты по метке")
    kill_p.add_argument("--label", default=None, help="метка карт (по умолчанию gen-<run-id>)")
    kill_p.add_argument("--run-id", default="",
                        help="номер запуска (передаётся явно)")
    kill_p.add_argument("--card-dir", default="",
                        help="каталог артефакта запуска: резерв, ID карт из cards/*/meta.json")
    kill_p.set_defaults(func=lambda a: cmd_kill_cards(a))

    watch_p = sub.add_parser("watch-heartbeat",
                             help="наблюдатель heartbeat: уничтожает карты запуска при тишине")
    watch_p.add_argument("--heartbeat-path", default="",
                         help="путь файла heartbeat (тот же, что у run)")
    watch_p.add_argument("--run-id", default="", help="номер запуска: метка карт gen-<номер>")
    watch_p.add_argument("--max-silence-sec", type=int, default=WATCH_DEFAULT_SILENCE_SEC,
                         help=f"порог тишины, с; по умолчанию {WATCH_DEFAULT_SILENCE_SEC}")
    watch_p.add_argument("--check-every-sec", type=int, default=WATCH_DEFAULT_CHECK_SEC,
                         help=f"период проверки, с; по умолчанию {WATCH_DEFAULT_CHECK_SEC}")
    watch_p.set_defaults(func=lambda a: cmd_watch_heartbeat(a))
    clean_p = sub.add_parser("cleanup-vast",
                             help="уборка забытых карт Vast по метке и статусу запуска (SPEC 8.3 г)")
    clean_p.add_argument("--repo", default="", help="репозиторий owner/name (передаётся явно)")
    clean_p.add_argument("--summary-file", default="",
                         help="файл итогов (в Actions: $GITHUB_STEP_SUMMARY); пусто = не писать")
    clean_p.set_defaults(func=lambda a: cmd_cleanup_vast(a))
    fin_p = sub.add_parser("finalize-release",
                           help="загрузить prompts.json, отчёты и generated_links.txt в ФИНАЛ · ГЕНЕРАЦИЯ")
    fin_p.add_argument("--srt", default=DEFAULT_SRT,
                       help=f"путь к файлу SRT (по умолчанию {DEFAULT_SRT})")
    fin_p.add_argument("--config", default=None,
                       help="путь к файлу конфигурации (по умолчанию Generate/config.default.yaml)")
    fin_p.add_argument("--repo", default="", help="репозиторий owner/name (передаётся явно)")
    fin_p.add_argument("--model-profile", default=None,
                       help="профиль модели; по умолчанию из конфига")
    fin_p.add_argument("--prompts-path", default=DEFAULT_PROMPTS,
                       help=f"путь к файлу промптов (по умолчанию {DEFAULT_PROMPTS})")
    fin_p.add_argument("--run-id", default="",
                       help="номер запуска (необязательно; с этапа 6 на раскладку релизов не влияет)")
    fin_p.set_defaults(func=lambda a: cmd_finalize_release(a))
    return parser


def _read_log_level() -> Optional[str]:
    """INFO или DEBUG; пусто = INFO; иное = None (значение в сообщении не печатаем, SPEC 0.1)."""
    value = os.environ.get(LOG_LEVEL_ENV, "").strip()
    if not value:
        return "INFO"
    return value if value in LOG_LEVELS else None


def main(argv: list[str] | None = None) -> int:
    """Возвращает код завершения. Трейсбеки пользователю не показываются.

    Обработчики журнала (SPEC 10): консоль на INFO всегда; файл отладочного журнала в каталоге
    артефакта (--artifact-dir) на уровне GEN_LOG_LEVEL. Настройка и снятие: core/log_setup.py.
    """
    try:
        parser = build_parser()
        try:
            args = parser.parse_args(argv)
        except SystemExit as e:  # argparse: 2 при ошибке аргументов, 0 для --help
            code = e.code
            return code if isinstance(code, int) else EXIT_INPUT
        level = _read_log_level()
        if level is None:
            _err(f"Ошибка входных данных: {LOG_LEVEL_ENV} допускает только значения INFO и DEBUG.")
            return EXIT_INPUT
        # HTTP-библиотека на DEBUG выводит детали соединений: оставляем её на WARNING
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        args.log_level = level
        handlers, note = setup_logging(level, getattr(args, "artifact_dir", "") or None)
        try:
            if note:
                _err(note)
            try:
                return int(args.func(args))
            finally:
                # метка конца запуска для наблюдателя heartbeat (SPEC 8.3 а): при любом исходе run
                heartbeat = getattr(args, "heartbeat_path", None)
                if args.command == "run" and heartbeat:
                    _mark_run_finished(heartbeat)
        finally:
            teardown_logging(handlers)
    except Exception as e:  # noqa: BLE001 - намеренно ловим всё непредвиденное
        # Печатаем только тип исключения: текст может содержать секреты (SPEC 0.1).
        _err(f"Непредвиденная ошибка выполнения ({type(e).__name__}).")
        return EXIT_RUNTIME


if __name__ == "__main__":
    # на Windows при перенаправлении вывод может быть не в UTF-8: не падаем на кириллице
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
