"""Prompt preparation and verification helpers for Generate.cli."""
from __future__ import annotations

import math
import re

VERIFY_REWORK_RE = re.compile(r"Prompt for segment_index (\d+):")
from dataclasses import dataclass
from pathlib import Path

try:
    from .cli_config import *  # noqa: F401,F403
except ImportError:
    from cli_config import *  # type: ignore # noqa: F401,F403

class _ReworkCounter:
    """Прозрачная обёртка транспорта: запоминает номера, которые переписывал шаг 6 (find_problems).

    Повтор шага 6 отправляется с текстом «Prompt for segment_index N: ...». Обёртка только читает
    запрос; ответ и поведение конвейера не меняются.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.rework_nums: set = set()

    @property
    def provider(self) -> str:
        # провайдер читается у внутреннего транспорта; без атрибута — gemini, как в gemini_orchestrator
        return getattr(self._inner, "provider", "gemini")

    def __getattr__(self, name):
        # прочие атрибуты (active_model и т.п.) берём у внутреннего транспорта; _inner задан в __init__
        if name == "_inner" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._inner, name)

    def generate_json(self, model, system, user, schema, reasoning_effort=None) -> str:
        # в пакете исправления строк «Prompt for segment_index N:» несколько: учитываются все номера
        for m in VERIFY_REWORK_RE.finditer(user or ""):
            self.rework_nums.add(int(m.group(1)))
        if reasoning_effort is None:
            # без параметра вызов такой же, как раньше
            return self._inner.generate_json(model, system, user, schema)
        # reasoning_effort уходит внутреннему транспорту только если он его объявляет (Gemini не объявляет)
        import inspect  # локально: модуль нужен только здесь
        try:
            accepts = "reasoning_effort" in inspect.signature(self._inner.generate_json).parameters
        except (TypeError, ValueError):
            accepts = False
        if accepts:
            return self._inner.generate_json(model, system, user, schema, reasoning_effort=reasoning_effort)
        if not getattr(self, "_reasoning_warned", False):
            self._reasoning_warned = True  # предупреждение один раз на обёртку
            log.warning("Транспорт не принимает reasoning_effort: запрос идёт с настройками по умолчанию.")
        return self._inner.generate_json(model, system, user, schema)


@dataclass
class PreparedPrompts:
    state: dict            # содержимое prompts.json после генерации
    missing: list          # номера, которые проверялись (после лимита), по возрастанию
    video_nums: list
    photo_nums: list
    ready_video: int
    ready_photo: int
    rework_video: int
    rework_photo: int
    failures: list         # (номер, тип, причина) для промптов, которые не готовы
    problems: list         # строки о нарушениях; при любой строке job завершается с кодом 1
    report_md: str         # отчёт на русском для report.md и сводки


def _failure_reason(num: int, entry, errors: list) -> str:
    if isinstance(entry, dict) and entry.get("error"):
        return str(entry["error"])
    for text in errors:
        if f"Сегмент {num}:" in text:
            return text
    if not isinstance(entry, dict):
        return "нет записи в prompts.json"
    if not str(entry.get("prompt", "")).strip():
        return "промпт пуст"
    return f"статус «{entry.get('status')}»"


def _type_counts(label: str, nums: list, prompts: dict, expected_frames: dict, photo: bool,
                 relaxed=frozenset(), max_characters=None, rules=None) -> tuple:
    """Для одного вида: готовые, нарушения слов и маркеров, нарушения содержания кадра, нарушения num_frames, не готовые."""
    from Generate.core.prompt_check import (CONTENT_CODES, PROBLEM_DANGLING_TEXT, PROBLEM_FORBIDDEN_SHOT_TYPE,
                                            PROBLEM_LEFTOVER_MARKER, find_problems, problem_code, problem_ru)
    from Generate.core.prompt_pipeline import PHOTO_NUM_FRAMES, _prompt_ready

    ready = forbidden = leftover = content = frames_bad = 0
    not_ready: list = []
    problems: list = []
    media = "image" if photo else "video"
    for n in nums:
        entry = prompts.get(str(n))
        if not _prompt_ready(entry):
            not_ready.append(n)
            continue
        ready += 1
        for p in find_problems(entry["prompt"], media, relaxed, max_characters, rules):
            code = problem_code(p)
            if code == PROBLEM_FORBIDDEN_SHOT_TYPE:
                forbidden += 1
                problems.append(f"{label} клип {n}: {problem_ru(p)}")
            elif code == PROBLEM_LEFTOVER_MARKER:
                leftover += 1
                problems.append(f"{label} клип {n}: {problem_ru(p)}")
            elif code in CONTENT_CODES:
                content += 1
                problems.append(f"{label} клип {n}: {problem_ru(p)}")
            elif code == PROBLEM_DANGLING_TEXT:
                # незаконченный текст в кадре: отдельная строка отчёта (только при dangling_text_check)
                fragment = p.partition(": ")[2]
                problems.append(f"Незаконченный текст в кадре: {label} клип {n}, фрагмент «{fragment}»")
        want = PHOTO_NUM_FRAMES if photo else expected_frames.get(n)
        if entry.get("num_frames") != want:
            frames_bad += 1
            problems.append(f"{label} клип {n}: num_frames {entry.get('num_frames')!r}, по правилу {want!r}")
    return ready, forbidden, leftover, content, frames_bad, not_ready, problems


def _review_reasons(prompts: dict, nums) -> dict:
    """Причины отправки на проверку: {причина: [номера клипов]} по полю error записей клипов nums.

    error делится по «; »: каждая причина считается один раз на клип. Пустой error — «причина не указана».
    Записи, которые не словари, пропускаются. Номера по возрастанию, причины по убыванию числа клипов.
    """
    found: dict = {}
    for n in sorted(set(nums)):
        entry = prompts.get(str(n)) if isinstance(prompts, dict) else None
        if not isinstance(entry, dict):
            continue
        parts = [x.strip() for x in str(entry.get("error") or "").split("; ")]
        reasons = [x for x in dict.fromkeys(parts) if x] or ["причина не указана"]
        for reason in reasons:
            found.setdefault(reason, []).append(n)
    return dict(sorted(found.items(), key=lambda item: (-len(item[1]), item[0])))


def _verify_report(prep_args: dict, counts: dict, failures: list) -> str:
    v, ph = counts["video"], counts["photo"]
    if prep_args.get("i2v_mode"):
        tot = prep_args.get("total_video_percent")
        ah = prep_args.get("after_half_video_percent")
        if tot is not None or ah is not None:
            parts = [f"вступление {prep_args['intro_minutes']:g} мин: {prep_args['intro_video_percent']:g}%"]
            if tot is not None:
                parts.append(f"всего {tot:g}%")
            if ah is not None:
                parts.append(f"после середины {ah:g}%")
            parts.append(f"порог {prep_args['min_anim_sec']:g} с")
            i2v_line = [f"- Режим I2V: включён ({', '.join(parts)})"]
        else:
            i2v_line = [
                f"- Режим I2V: включён (вступление {prep_args['intro_minutes']:g} мин: "
                f"{prep_args['intro_video_percent']:g}%, далее {prep_args['after_intro_video_percent']:g}%, "
                f"порог {prep_args['min_anim_sec']:g} с)"
            ]
    else:
        i2v_line = []
    lines = [
        "## Проверка Gemini: отчёт",
        "",
        f"- Видео-профиль: {prep_args['video_profile'] if prep_args['video_model'] != 'none' else 'выключен'}",
        f"- Фото-профиль: {prep_args['photo_profile'] or 'выключен'}",
        *i2v_line,
        f"- Проверено сегментов: {len(prep_args['missing'])}",
        f"- Видео-сегментов: {len(counts['video_nums'])}, фото-сегментов: {len(counts['photo_nums'])}",
        f"- Готово промптов: видео {v['ready']}, фото {ph['ready']}",
        f"- Переписано проверкой (запрещённые типы кадра и маркеры): видео {v['rework']}, фото {ph['rework']}",
        f"- Не готово промптов: {len(failures)}",
        f"- На проверку (флаг needs_review, текст не прошёл проверку или исправления кончились): "
        f"видео {len(v['flagged'])}, фото {len(ph['flagged'])}"
        + (f"; видео клипы: {v['flagged']}" if v["flagged"] else "")
        + (f"; фото клипы: {ph['flagged']}" if ph["flagged"] else ""),
        "",
        "### Проверка запрещённых слов и маркеров",
        f"- Видео: запрещённых типов кадра {v['forbidden']}, незаполненных маркеров {v['leftover']}",
        f"- Фото: запрещённых типов кадра {ph['forbidden']}, незаполненных маркеров {ph['leftover']}",
        "",
        "### Проверка содержания кадра (дети, толпа, мелкие предметы, речь, руки у огня, битвы, оружие, лица, внешность)",
        f"- Видео: нарушений содержания {v['content']}",
        f"- Фото: нарушений содержания {ph['content']}",
        "",
        "### Проверка num_frames",
        f"- Видео: несовпадений с правилом кадров профиля {v['frames_bad']}",
        f"- Фото: несовпадений с num_frames = {ph['frames_rule']}: {ph['frames_bad']}",
    ]
    if "review_reasons" in counts:
        # причины из prompts.json (error): без них отчёт не показывает, почему клипы на проверке
        lines += ["", "### Причины отправки на проверку (needs_review)"]
        reasons = counts["review_reasons"]
        if not reasons:
            lines.append("- клипов на проверке нет")
        for reason, nums in reasons.items():
            lines.append(f"- {reason}: клипов {len(nums)}, номера: {', '.join(str(n) for n in nums)}")
    if failures:
        lines += ["", "### Не готовые промпты", "", "| Клип | Тип | Причина |", "|---|---|---|"]
        lines += [f"| {n} | {kind} | {reason} |" for n, kind, reason in failures]
    return "\n".join(lines) + "\n"


def limit_by_type(video_nums, photo_nums, limit) -> list:
    """Лимит проверки по типам: ceil(limit/2) видео и floor(limit/2) фото, каждый вид по порядку номеров.

    limit <= 0 = все номера. Если одного из видов нет, берутся первые limit номеров другого вида.
    Результат объединяется по порядку номеров (в SRT номера идут по времени).
    """
    video = sorted(video_nums)
    photo = sorted(photo_nums)
    if limit <= 0:
        return sorted(video + photo)
    if not photo:
        return video[:limit]
    if not video:
        return photo[:limit]
    return sorted(video[: math.ceil(limit / 2)] + photo[: limit // 2])


def _log_text_cards_count(nums, prompts, refs_enabled: bool) -> None:
    """Считает клипы с текстовой карточкой (ref_2) среди номеров nums и пишет строку в журнал.

    Норма: не больше 1 на 5 клипов (округление вверх), то есть 5 на 25. Превышение даёт предупреждение.
    Только журнал: на ход прогона счёт не влияет; сбой разбора записи не должен ронять проверку.
    refs_enabled False (профиль без референсов): ничего не пишется, ref_2 не считается.
    """
    if not refs_enabled:
        return
    total = len(nums)
    if total == 0:
        return
    count = 0
    for n in nums:
        entry = prompts.get(str(n)) if isinstance(prompts, dict) else None
        extra = entry.get("extra") if isinstance(entry, dict) else None
        refs = extra.get("refs") if isinstance(extra, dict) else None
        if isinstance(refs, (list, tuple)) and 2 in refs:
            count += 1
    limit = math.ceil(total / 5)
    line = (f"Текстовые карточки (ref_2): {count} из {total} клипов, "
            f"норма не больше {limit} на {total} клипов.")
    if count > limit:
        log.warning("Предупреждение. %s Текстовых карточек больше нормы.", line)
    else:
        log.info(line)


def _i2v_video_prompts_view(prompts: dict, video_nums: list) -> dict:
    """Проекция I2V-полей записи prompts.json (video_*) на стандартные ключи проверки."""
    view: dict = {}
    for n in video_nums:
        entry = prompts.get(str(n))
        if not isinstance(entry, dict):
            continue
        view[str(n)] = {
            "status": entry.get("video_status"),
            "prompt": entry.get("video_prompt", ""),
            "num_frames": entry.get("video_num_frames"),
            "needs_review": bool(entry.get("video_needs_review")),
            "error": entry.get("video_error", ""),
        }
    return view


def _merge_review_reasons(photo_prompts: dict, flag_photo: list,
                          video_prompts: dict, flag_video: list) -> dict:
    """Объединяет причины отправки на проверку (фото и видео) без дублей номеров."""
    merged: dict = {}
    for reason, nums in _review_reasons(photo_prompts, flag_photo).items():
        merged[reason] = list(nums)
    for reason, nums in _review_reasons(video_prompts, flag_video).items():
        merged[reason] = sorted(set(merged.get(reason, [])) | set(nums))
    return dict(sorted(merged.items(), key=lambda item: (-len(item[1]), item[0])))


def prepare_prompts_only(args: argparse.Namespace) -> PreparedPrompts:
    """Подготовка промптов как у cmd_run до поиска карт: профили, пресет, распределение, промпты, проверка.

    Не создаёт клиентов Vast и релиза, не арендует карты. Входы (args):
      srt, missing, prompts_path, artifact_dir (пусто = распределение только в журнале),
      video_model (ltx25 или none; none = видео выключено), video_profile (профиль видео для cfg),
      photo_profile (None = фото выключено), video_percent, intro_seconds, limit_clips, preset,
      i2v_mode, intro_minutes, intro_video_percent, after_intro_video_percent, min_anim_sec.
    Бросает GeminiInputError с текстом на русском при неверном входе.
    """
    from Generate.core import orchestrator as orch_mod
    from Generate.core import prompt_pipeline as pp
    from Generate.core.prompt_pipeline import PHOTO_NUM_FRAMES
    from Generate.core.timing import compute_timings

    i2v_mode = bool(getattr(args, "i2v_mode", False))
    video_model = args.video_model
    photo_profile = args.photo_profile or None
    fail_fast = bool(getattr(args, "fail_fast", False))
    raw_dir = str(Path(args.artifact_dir) / "raw") if args.artifact_dir else None

    if i2v_mode:
        if photo_profile is None:
            raise GeminiInputError("Ошибка входных данных: режим --i2v-mode требует --photo-profile.")
        (
            intro_minutes,
            intro_video_percent,
            after_intro_video_percent,
            total_video_percent,
            after_half_video_percent,
            min_anim_sec,
        ) = _validate_i2v_params(args)
        video_profile = f"{photo_profile}_i2v"
        if _check_photo_profile(photo_profile) is not None:
            raise GeminiInputError("Ошибка входных данных: профиль фото не прошёл проверку (см. сообщение выше).")
        if _check_profile_and_preset(video_profile, args.preset) is not None:
            raise GeminiInputError("Ошибка входных данных: I2V-профиль или пресет не прошли проверку (см. сообщение выше).")
        if load_profile_type(video_profile) != "video":
            raise GeminiInputError(f"Ошибка входных данных: I2V-профиль «{video_profile}» не имеет типа video.")

        cfg, code = _load_cfg(None, {"limit_clips": args.limit_clips, "model_profile": video_profile,
                                     "preset": args.preset})
        if code is not None:
            raise GeminiInputError("Ошибка входных данных: конфигурация не загружена (см. сообщение выше).")
        segments = parse_srt(args.srt)
        segments_all = _segments_mode(photo_profile) == "all"
        missing = list(orch_mod.wanted_segment_numbers(segments, args.missing, segments_all))
        if not missing:
            raise GeminiInputError("нет клипов для проверки: в missing нет номеров.")
        if cfg.limit_clips > 0:
            missing = missing[: cfg.limit_clips]

        timing = _build_timing(cfg, video_profile)
        segment_cues = _load_segment_cues(getattr(args, "cues", None), segments)
        cues_kw = {"segment_cues": segment_cues} if segment_cues is not None else {}
        video_cfg = _build_prompt_config(video_profile, cfg.gemini_batch_size, cfg.preset,
                                          fail_fast=fail_fast, raw_dir=raw_dir,
                                          **cues_kw, **_srt_kwargs(video_profile, args.srt))
        photo_cfg = _build_prompt_config(photo_profile, cfg.gemini_batch_size, cfg.preset,
                                          fail_fast=fail_fast, raw_dir=raw_dir,
                                          **cues_kw, **_srt_kwargs(photo_profile, args.srt))
        family = resolve_text_family(cfg, getattr(args, "text_model", None), video_profile)
        counting = _ReworkCounter(_make_transport(cfg, family))
        gemini_options = _gemini_options(cfg, family)
        dist_path = Path(args.artifact_dir) / orch_mod.DISTRIBUTION_FILENAME if args.artifact_dir else None

        run = pp.build_i2v_prompts(
            missing,
            segments=segments,
            photo_cfg=photo_cfg,
            photo_profile=photo_profile,
            video_cfg=video_cfg,
            video_profile=video_profile,
            timing=timing,
            transport=counting,
            gemini_options=gemini_options,
            prompts_path=args.prompts_path,
            distribution_path=dist_path,
            intro_seconds=intro_minutes * 60.0,
            intro_video_percent=intro_video_percent,
            after_intro_video_percent=after_intro_video_percent,
            total_video_percent=total_video_percent,
            after_half_video_percent=after_half_video_percent,
            min_anim_sec=min_anim_sec,
            score_workers=orch_mod._value_workers(counting, gemini_options),
            **cues_kw,
        )
        expected_frames = {}
        if timing is not None:
            try:
                expected_frames = {t.num: t.num_frames for t in compute_timings(
                    segments, timing.fps, timing.frame_rule, timing.clip_min_sec, timing.clip_max_sec,
                    timing.gpu_max_sec, timing.tail_pad_sec)}
            except ValueError as e:
                raise GeminiInputError(f"Ошибка параметров тайминга: {e}") from None

        prompts = run.state.get("prompts", {})
        refs_on = profile_refs_enabled(video_profile) or profile_refs_enabled(photo_profile)
        _log_text_cards_count(missing, prompts, refs_on)
        photo_list = list(missing)
        video_nums = [n for n in missing if isinstance(prompts.get(str(n)), dict) and prompts[str(n)].get("i2v") is True]
        video_prompts = _i2v_video_prompts_view(prompts, video_nums)

        keys = ("ready", "forbidden", "leftover", "content", "frames_bad", "not_ready", "problems")
        v = dict(zip(keys, _type_counts("видео", video_nums, video_prompts, expected_frames, photo=False,
                                        relaxed=video_cfg.relaxed_rules,
                                        max_characters=getattr(video_cfg, "max_characters", None),
                                        rules=getattr(video_cfg, "rules", None))))
        p = dict(zip(keys, _type_counts("фото", photo_list, prompts, expected_frames, photo=True,
                                        relaxed=photo_cfg.relaxed_rules,
                                        max_characters=getattr(photo_cfg, "max_characters", None),
                                        rules=getattr(photo_cfg, "rules", None))))
        failures = ([(n, "видео", _failure_reason(n, video_prompts.get(str(n)), run.errors)) for n in v["not_ready"]]
                    + [(n, "фото", _failure_reason(n, prompts.get(str(n)), run.errors)) for n in p["not_ready"]])
        failures.sort(key=lambda row: row[0])
        rework_video = len(counting.rework_nums & set(video_nums))
        rework_photo = len(counting.rework_nums & set(photo_list))
        flag_video = [n for n in video_nums if (video_prompts.get(str(n)) or {}).get("needs_review")]
        flag_photo = [n for n in photo_list if (prompts.get(str(n)) or {}).get("needs_review")]
        counts = {
            "video_nums": video_nums, "photo_nums": photo_list,
            "video": {"ready": v["ready"], "forbidden": v["forbidden"], "leftover": v["leftover"],
                      "content": v["content"], "frames_bad": v["frames_bad"], "rework": rework_video,
                      "flagged": flag_video},
            "photo": {"ready": p["ready"], "forbidden": p["forbidden"], "leftover": p["leftover"],
                      "content": p["content"], "frames_bad": p["frames_bad"], "rework": rework_photo,
                      "frames_rule": PHOTO_NUM_FRAMES, "flagged": flag_photo},
            "review_reasons": _merge_review_reasons(prompts, flag_photo, video_prompts, flag_video),
        }
        prep_args = {
            "video_model": video_profile, "video_profile": video_profile,
            "photo_profile": photo_profile, "missing": missing,
            "i2v_mode": True, "intro_minutes": intro_minutes,
            "intro_video_percent": intro_video_percent,
            "after_intro_video_percent": after_intro_video_percent,
            "total_video_percent": total_video_percent,
            "after_half_video_percent": after_half_video_percent,
            "min_anim_sec": min_anim_sec,
        }
        problems = (v["problems"] + p["problems"] + [f"клип {n}: промпт не готов" for n, _, _ in failures]
                    + [f"видео клип {n}: на проверку" for n in flag_video]
                    + [f"фото клип {n}: на проверку" for n in flag_photo])
        report = _verify_report(prep_args, counts, failures)
        return PreparedPrompts(
            state=run.state, missing=missing, video_nums=video_nums, photo_nums=photo_list,
            ready_video=v["ready"], ready_photo=p["ready"], rework_video=rework_video, rework_photo=rework_photo,
            failures=failures, problems=problems, report_md=report)

    if video_model == "none" and photo_profile is None:
        raise GeminiInputError("Ошибка входных данных: видео и фото выключены, проверять нечего.")
    if _check_profile_and_preset(args.video_profile, args.preset) is not None:
        raise GeminiInputError("Ошибка входных данных: профиль или пресет не прошли проверку (см. сообщение выше).")
    if load_profile_type(args.video_profile) != "video":
        raise GeminiInputError(f"Ошибка входных данных: видеопрофиль «{args.video_profile}» не имеет типа video.")
    if photo_profile is not None and _check_photo_profile(photo_profile) is not None:
        raise GeminiInputError("Ошибка входных данных: профиль фото не прошёл проверку (см. сообщение выше).")

    cfg, code = _load_cfg(None, {"limit_clips": args.limit_clips, "model_profile": args.video_profile,
                                 "preset": args.preset})
    if code is not None:
        raise GeminiInputError("Ошибка входных данных: конфигурация не загружена (см. сообщение выше).")
    segments = parse_srt(args.srt)
    # segments: all в profile.yaml ниши (фото): все номера SRT по возрастанию; иначе missing.txt, как раньше
    segments_all = photo_profile is not None and _segments_mode(photo_profile) == "all"
    missing = list(orch_mod.wanted_segment_numbers(segments, args.missing, segments_all))
    if not missing:
        raise GeminiInputError("нет клипов для проверки: в missing нет номеров.")

    timing = _build_timing(cfg, args.video_profile)
    segment_cues = _load_segment_cues(getattr(args, "cues", None), segments)
    cues_kw = {"segment_cues": segment_cues} if segment_cues is not None else {}
    # fail_fast из ns (нет атрибута — выключено); сырой ответ — в <artifact_dir>/raw, только при проблеме
    prompt_cfg = _build_prompt_config(args.video_profile, cfg.gemini_batch_size, cfg.preset,
                                      fail_fast=fail_fast, raw_dir=raw_dir,
                                      **cues_kw, **_srt_kwargs(args.video_profile, args.srt))
    photo_cfg = (_build_prompt_config(photo_profile, cfg.gemini_batch_size, cfg.preset,
                                      fail_fast=fail_fast, raw_dir=raw_dir,
                                      **cues_kw, **_srt_kwargs(photo_profile, args.srt))
                 if photo_profile is not None else None)
    family = resolve_text_family(cfg, getattr(args, "text_model", None), cfg.model_profile)
    counting = _ReworkCounter(_make_transport(cfg, family))
    gemini_options = _gemini_options(cfg, family)

    # распределение до промптов, как в _run_body: по всем номерам, потом лимит
    dist_path = Path(args.artifact_dir) / orch_mod.DISTRIBUTION_FILENAME if args.artifact_dir else None
    split = orch_mod.plan_split(
        segments, missing, video_model=video_model, video_percent=float(args.video_percent),
        intro_seconds=float(args.intro_seconds), transport=counting, gemini_options=gemini_options,
        photo_on=photo_profile is not None, distribution_path=dist_path)
    if cfg.limit_clips > 0:
        if photo_profile is not None:
            # лимит по типам после распределения: половина видео, половина фото
            missing = limit_by_type(split["video"], split["photo"], cfg.limit_clips)
        else:
            missing = missing[: cfg.limit_clips]

    # номера фото: из распределения (так задумано для проверки); см. отчёт о расхождении с генерацией
    photo_nums = set(split["photo"]) if photo_profile is not None else set()
    run = pp.build_prompts(
        missing, segments=segments, photo_nums=photo_nums, cfg=prompt_cfg, profile=args.video_profile,
        timing=timing, photo_profile=photo_profile, photo_cfg=photo_cfg, transport=counting,
        gemini_options=gemini_options, prompts_path=args.prompts_path)

    expected_frames = {}
    if timing is not None:
        try:
            expected_frames = {t.num: t.num_frames for t in compute_timings(
                segments, timing.fps, timing.frame_rule, timing.clip_min_sec, timing.clip_max_sec,
                timing.gpu_max_sec, timing.tail_pad_sec)}
        except ValueError as e:
            raise GeminiInputError(f"Ошибка параметров тайминга: {e}") from None

    prompts = run.state.get("prompts", {})
    # только проверка: счёт текстовых карточек (в refs есть 2); строка в журнале, прогон не останавливается
    # Блок 3: ref_2 считается только если профиль (видео или фото) принимает референсы
    refs_on = profile_refs_enabled(args.video_profile) or (
        photo_profile is not None and profile_refs_enabled(photo_profile))
    _log_text_cards_count(missing, prompts, refs_on)
    video_nums = [n for n in missing if n not in photo_nums]
    photo_list = [n for n in missing if n in photo_nums]
    keys = ("ready", "forbidden", "leftover", "content", "frames_bad", "not_ready", "problems")
    v = dict(zip(keys, _type_counts("видео", video_nums, prompts, expected_frames, photo=False,
                                    relaxed=prompt_cfg.relaxed_rules,
                                    max_characters=getattr(prompt_cfg, "max_characters", None),
                                    rules=getattr(prompt_cfg, "rules", None))))
    p = dict(zip(keys, _type_counts("фото", photo_list, prompts, expected_frames, photo=True,
                                    relaxed=photo_cfg.relaxed_rules if photo_cfg is not None else frozenset(),
                                    max_characters=getattr(photo_cfg, "max_characters", None)
                                    if photo_cfg is not None else None,
                                    rules=getattr(photo_cfg, "rules", None) if photo_cfg is not None else None)))
    failures = ([(n, "видео", _failure_reason(n, prompts.get(str(n)), run.errors)) for n in v["not_ready"]]
                + [(n, "фото", _failure_reason(n, prompts.get(str(n)), run.errors)) for n in p["not_ready"]])
    failures.sort(key=lambda row: row[0])
    rework_video = len(counting.rework_nums & set(video_nums))
    rework_photo = len(counting.rework_nums & set(photo_list))

    # клипы, оставшиеся на проверке (флаг needs_review в записи): их нужно смотреть вручную
    flag_video = [n for n in video_nums if (prompts.get(str(n)) or {}).get("needs_review")]
    flag_photo = [n for n in photo_list if (prompts.get(str(n)) or {}).get("needs_review")]
    counts = {
        "video_nums": video_nums, "photo_nums": photo_list,
        "video": {"ready": v["ready"], "forbidden": v["forbidden"], "leftover": v["leftover"],
                  "content": v["content"], "frames_bad": v["frames_bad"], "rework": rework_video,
                  "flagged": flag_video},
        "photo": {"ready": p["ready"], "forbidden": p["forbidden"], "leftover": p["leftover"],
                  "content": p["content"], "frames_bad": p["frames_bad"], "rework": rework_photo,
                  "frames_rule": PHOTO_NUM_FRAMES, "flagged": flag_photo},
        "review_reasons": _review_reasons(prompts, flag_video + flag_photo),
    }
    prep_args = {"video_model": video_model, "video_profile": args.video_profile,
                 "photo_profile": photo_profile, "missing": missing}
    problems = (v["problems"] + p["problems"] + [f"клип {n}: промпт не готов" for n, _, _ in failures]
                + [f"видео клип {n}: на проверку" for n in flag_video]
                + [f"фото клип {n}: на проверку" for n in flag_photo])
    report = _verify_report(prep_args, counts, failures)
    return PreparedPrompts(
        state=run.state, missing=missing, video_nums=video_nums, photo_nums=photo_list,
        ready_video=v["ready"], ready_photo=p["ready"], rework_video=rework_video, rework_photo=rework_photo,
        failures=failures, problems=problems, report_md=report)



__all__ = [
    '_ReworkCounter',
    'PreparedPrompts',
    '_failure_reason',
    '_type_counts',
    '_review_reasons',
    '_verify_report',
    'limit_by_type',
    '_log_text_cards_count',
    '_i2v_video_prompts_view',
    '_merge_review_reasons',
    'prepare_prompts_only',
]

__all__ = [k for k in list(globals()) if not (k.startswith(chr(95)*2) and k.endswith(chr(95)*2))]
