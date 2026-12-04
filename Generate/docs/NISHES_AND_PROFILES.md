# Ниши и профили моделей

## Изоляция ниш (`Generate/Nishes/`)
Все файлы конкретной ниши хранятся строго внутри `Generate/Nishes/<niche>/`:
- `Generate/Nishes/cartoon/` - мультяшная ниша:
  - `prompts/style.md`, `prompts/preset.md` - правила стиля и пресет промптов (рабочие файлы пайплайна).
  - `i2v/prompts/style.md` - правила промптов для I2V-анимации (`cartoon_i2v`).
  - Конфиги и workflow-шаблоны ComfyUI для фото и I2V.
- `Generate/Nishes/pov_cartoon/` - POV-вариант мультяшной ниши с аналогичной структурой (`prompts/`, `i2v/`).

## Базовые профили моделей (`Generate/model_profiles/`)
- `models/ltx25/` - профиль видеомодели LTX-2.5 (`bindings.json`, workflow, `prompts/style.md`).
- `models/zimage_turbo/` - профиль фотомодели Z-Image Turbo (`bindings.json`, workflow, `prompts/style.md`).
- `presets/` - пресеты стилей и тестовые промпты (`prompts/test.md`).

## Режим `partial_i2v`
В нишах `cartoon` и `pov_cartoon` поддерживается двухфазная генерация:
1. **Фото-фаза** - генерация ключевых кадров (изображений) для всех сегментов.
2. **Видео-фаза (I2V)** - переключение профиля воркера (`worker/switch_profile.sh`) и анимация выбранных кадров в видеоклипы через LTX-2.5 I2V.
   - Перед переключением или во время очереди выполняется предзагрузка входных изображений на воркер, чтобы исключить простой карт.
