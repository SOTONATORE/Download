from __future__ import annotations

import json
import logging
import os

try:
    from .gq_config import CHECKPOINT_SUFFIX, SCHEMA_VERSION
except ImportError:
    from gq_config import CHECKPOINT_SUFFIX, SCHEMA_VERSION

# ---------------------------------------------------------------------------
# Чекпоинт (для возобновления после исчерпания дневной квоты или любого прерывания)
# ---------------------------------------------------------------------------

def checkpoint_path_for(output_path: str) -> str:
    return output_path + CHECKPOINT_SUFFIX


def load_checkpoint(path: str, expected_hash: str) -> tuple[dict[str, dict], dict[str, str]]:
    if not os.path.isfile(path):
        return {}, {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logging.warning("Не удалось прочитать чекпоинт %s (%s) - начинаю с нуля.", path, e)
        return {}, {}

    if data.get("source_hash") != expected_hash:
        raise ValueError(
            f"Чекпоинт {path} относится к ДРУГОМУ SRT-файлу (хэш содержимого не совпадает). "
            f"Если это ожидаемо (SRT намеренно изменился) - удалите файл чекпоинта вручную "
            f"и запустите заново. Продолжать с несовпадающим чекпоинтом небезопасно."
        )
    exhausted = data.get("exhausted_models", {})
    if data.get("schema_version") != SCHEMA_VERSION:
        # Формат записей изменился (или чекпоинт старый, без версии) - результаты из него
        # не подходят. Отбрасываем их, но помеченные исчерпанные модели сохраняем: квота
        # от формата не зависит.
        logging.warning(
            "Чекпоинт %s сохранён со схемой v%s, текущая схема v%s - старые результаты "
            "(%s сегментов) игнорирую, генерация начнётся с нуля.",
            path, data.get("schema_version", "?"), SCHEMA_VERSION, len(data.get("results", {})),
        )
        return {}, exhausted
    results = data.get("results", {})
    if results:
        logging.info("Найден чекпоинт: %s сегментов уже обработано ранее.", len(results))
    return results, exhausted


def save_checkpoint(path: str, src_hash: str, results: dict, exhausted_models: dict) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_hash": src_hash,
                "schema_version": SCHEMA_VERSION,
                "results": results,
                "exhausted_models": exhausted_models,
            },
            f, ensure_ascii=False,
        )
    os.replace(tmp_path, path)  # атомарная замена, не оставляет битый файл при сбое на записи


