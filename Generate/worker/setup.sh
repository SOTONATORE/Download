#!/usr/bin/env bash
# Generate/worker/setup.sh

set -u

# Папка ComfyUI приходит от bootstrap.sh (COMFY_DIR: найденный там путь, шаг 4). Жёсткого пути и поиска здесь нет.
COMFY_DIR="${COMFY_DIR:-}"
if [ -z "${COMFY_DIR}" ]; then
    echo "[setup] ОШИБКА: COMFY_DIR не задан. Путь ComfyUI выдаёт bootstrap.sh (шаг 4)."
    exit 1
fi
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# Профиль модели и его список весов лежат в model_profiles/models/<MODEL_PROFILE>/ (weights.json, profile.yaml).
# Если там папки нет, берётся папка режима Nishes/<MODEL_PROFILE>/, а для суффикса _i2v — Nishes/<ниша>/i2v/ (тот же порядок, что core/config_loader.profile_dir).
# Читает их core/weights_plan.py: новая модель = новая папка, без правок этого файла. По умолчанию ltx25.
PROFILE_NAME="${MODEL_PROFILE:-ltx25}"
PROFILE_DIR="${REPO_DIR}/model_profiles/models/${PROFILE_NAME}"
if [ ! -d "${PROFILE_DIR}" ]; then
    if [ -d "${REPO_DIR}/Nishes/${PROFILE_NAME}" ]; then
        PROFILE_DIR="${REPO_DIR}/Nishes/${PROFILE_NAME}"
    elif [[ "${PROFILE_NAME}" == *_i2v ]] && [ "${#PROFILE_NAME}" -gt 4 ] && [ -d "${REPO_DIR}/Nishes/${PROFILE_NAME%_i2v}/i2v" ]; then
        PROFILE_DIR="${REPO_DIR}/Nishes/${PROFILE_NAME%_i2v}/i2v"
    fi
fi
META="$(python3 "${REPO_DIR}/core/weights_plan.py" meta "${PROFILE_DIR}")" || { echo "[setup] ОШИБКА: профиль модели не читается: ${PROFILE_DIR} (код 1)."; exit 1; }
# Проверка описания весов профиля (META из weights_plan.py meta): ровно три строки, значения по форме.
# Пустой или битый вывод — остановка с понятной ошибкой, а не тихий пропуск загрузки.
META_OK=1
if [ "$(printf '%s\n' "${META}" | wc -l)" -ne 3 ]; then META_OK=0; fi
if [ "${META_OK}" = 1 ]; then
    META_L1="$(printf '%s\n' "${META}" | sed -n 1p)"
    META_L2="$(printf '%s\n' "${META}" | sed -n 2p)"
    META_L3="$(printf '%s\n' "${META}" | sed -n 3p)"
    [[ "${META_L1}" =~ ^type=(video|image)$ ]] || META_OK=0
    [[ "${META_L2}" =~ ^needs_token=[01]$ ]] || META_OK=0
    [[ "${META_L3}" =~ ^files_total=[1-9][0-9]*$ ]] || META_OK=0
fi
if [ "${META_OK}" != 1 ]; then
    echo "[setup] ОШИБКА: описание весов профиля некорректно: ${PROFILE_DIR} (код 1)."
    exit 1
fi
MODEL_TYPE="$(printf '%s\n' "${META}" | sed -n 's/^type=//p')"
NEED_TOKEN="$(printf '%s\n' "${META}" | sed -n 's/^needs_token=//p')"
MODEL_FILES_TOTAL="$(printf '%s\n' "${META}" | sed -n 's/^files_total=//p')"
export PYTHONPATH="$(dirname "${REPO_DIR}")${PYTHONPATH:+:${PYTHONPATH}}"
COMFY_MODELS_DIR="${COMFY_DIR}/models"
HF_BASE_URL="https://huggingface.co/Lightricks/LTX-2.5/resolve/main"

# ComfyUI запускает bootstrap.sh (шаг 4б), порт 18188 задаётся COMFYUI_ARGS в env карты (SPEC 8.5). setup.sh только ждёт его на порту 18188 (стоковый путь образа через supervisor на Vast в ssh-режиме не работает).
COMFY_READY_URL="http://127.0.0.1:18188/system_stats"
COMFY_TIMEOUT_SEC=180
COMFY_POLL_SEC=2
# Наблюдатель ComfyUI для Правила A: опрос /system_stats раз в несколько секунд (фон, см. start_comfy_watch)
COMFY_WATCH_POLL_SEC=5

# Файл готовности для GET /health сервера воркера (SPEC 8.1): создаётся после ответа ComfyUI.
WORKER_READY_FLAG="${WORKER_READY_FLAG:-/opt/worker/worker_ready}"
# Файл причины для GET /health: создаётся, если веса не загрузились (строка «weights_failed»). Имя = флаг + «.failed».
WORKER_FAILED_FLAG="${WORKER_READY_FLAG}.failed"
# Файл «ComfyUI отвечает» (Правило A): создаётся на первом ответе 200 от ComfyUI; GET /health отдаёт comfy_alive.
# Экспорт нужен, чтобы сервер воркера, запущенный из этого скрипта, видел тот же путь.
WORKER_COMFY_FLAG="${WORKER_COMFY_FLAG:-/opt/worker/comfy_alive}"
export WORKER_COMFY_FLAG
# Файл «ComfyUI умер» (Part 4): наблюдатель пишет его, если процесс ComfyUI умер до первого ответа.
# GET /health отдаёт comfy_state=dead; оркестратор снимает карту сразу, без ожидания 5 мин (Правило A).
WORKER_COMFY_DEAD_FLAG="${WORKER_COMFY_DEAD_FLAG:-/opt/worker/comfy_dead}"
export WORKER_COMFY_DEAD_FLAG

# Лог setup.sh и aria2 (SPEC 8.1): stderr сервера воркера (трассировки падения) пишется сюда.
WORKER_BOOTSTRAP_LOG="${WORKER_BOOTSTRAP_LOG:-/opt/worker/bootstrap.log}"

# COMFY_TEMPLATE_LOG_PATH (SPEC 8.5): значение приходит из окружения карты и здесь не задаётся.
# Если его нет, сервер пишет одну строку «не задан» и ComfyUI не читает; путь не угадывается.
# Этот скрипт не пишет вывод ComfyUI через tee. ComfyUI запускает bootstrap.sh (шаг 4б), setup.sh только ждёт его на порту 18188.

SERVER_PID=""

# Счётчик файлов модели для строк лога «[1/N] ...»: MODEL_FILES_TOTAL взят из weights.json выше.
MODEL_FILE_INDEX=0
MODEL_PATHS=()
# 1, если какая-либо загрузка весов не удалась: сервер воркера остаётся запущен, ComfyUI не ждём
WEIGHTS_FAILED=0
# Загрузки идут параллельно: PID фоновых процессов (по порядку вызовов start_download)
DL_PIDS=()
# Загрузчик: aria2 (aria2c есть или установлен по запросу) или curl (запасной путь)
ARIA2_MODE="aria2"
# 1, если ComfyUI отвечал 200 до того, как закончилась последняя загрузка: тогда он мог не увидеть все файлы
COMFY_UP_EARLY=0

log() {
    echo "[setup] $*"
}

# Переменные, которые нужны общему загрузчику весов (weights_download.sh), задаются до его source.
# Остальные (COMFY_MODELS_DIR, HF_BASE_URL, MODEL_FILES_TOTAL и т.д.) уже заданы выше.
HF_TOKEN="${HF_TOKEN:-}"

# Загрузка весов (start_download, download_model, wait_downloads, comfy_answers) вынесена в общий файл (шаг W2).
# Тот же файл использует switch_profile.sh при переключении профиля. Файл только объявляет функции.
source "${REPO_DIR}/worker/weights_download.sh"

stop_processes() {
    log "Получен сигнал завершения, останавливаю процессы..."
    if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill -TERM "${SERVER_PID}" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    log "Все процессы остановлены."
    exit 0
}

trap stop_processes SIGTERM SIGINT

# Любой выход из скрипта (ComfyUI не готов, сбой запуска): сервер воркера не остаётся без setup.
# При отказе весов скрипт сюда не выходит: сервер продолжает отвечать на /health (см. ниже).
stop_server_on_exit() {
    if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill -TERM "${SERVER_PID}" 2>/dev/null || true
    fi
}

trap stop_server_on_exit EXIT

# aria2c: если его нет, ставим через apt-get (каждая команда до 120 с, вывод в bootstrap.log).
# Если и это не помогло, загрузка пойдёт через curl (строка «aria2c недоступен» пишется один раз).
ensure_downloader() {
    if command -v aria2c >/dev/null 2>&1; then
        ARIA2_MODE="aria2"
        log "Загрузчик весов: aria2c (уже установлен)."
        return 0
    fi
    DEBIAN_FRONTEND=noninteractive timeout 120 apt-get update >>"${WORKER_BOOTSTRAP_LOG}" 2>&1 || true
    DEBIAN_FRONTEND=noninteractive timeout 120 apt-get install -y aria2 >>"${WORKER_BOOTSTRAP_LOG}" 2>&1 || true
    if command -v aria2c >/dev/null 2>&1; then
        ARIA2_MODE="aria2"
        log "Загрузчик весов: aria2c установлен по запросу."
    else
        ARIA2_MODE="curl"
        log "aria2c недоступен, загрузка через curl"
    fi
}

# Перезапуск ComfyUI один раз, как шаг 4б bootstrap.sh: останавливаем PID из COMFY_PID_FILE, запускаем заново.
restart_comfy() {
    local old_pid new_pid waited rc
    local -a ARGS=()

    if [ -z "${COMFY_PID_FILE:-}" ] || [ -z "${COMFY_LOG_FILE:-}" ] || [ -z "${COMFY_PYTHON:-}" ]; then
        log "Перезапуск ComfyUI: ОШИБКА: не заданы COMFY_PID_FILE, COMFY_LOG_FILE или COMFY_PYTHON, ComfyUI не перезапущен."
        return 1
    fi
    old_pid="$(cat "${COMFY_PID_FILE}" 2>/dev/null || true)"
    # ComfyUI уже отвечал (COMFY_UP_EARLY=1): флаг «отвечает» ставим до остановки старого PID, иначе наблюдатель
    # увидел бы остановленный для перезапуска процесс как умерший. Состояние «alive» в /health важнее «dead».
    touch "${WORKER_COMFY_FLAG}" 2>/dev/null || true
    log "Перезапуск ComfyUI: ComfyUI отвечал до конца загрузки весов, останавливаю PID ${old_pid:-неизвестен} и запускаю заново."
    if [ -n "${old_pid}" ] && kill -0 "${old_pid}" 2>/dev/null; then
        kill "${old_pid}" 2>/dev/null || true
        waited=0
        while kill -0 "${old_pid}" 2>/dev/null && [ "${waited}" -lt 20 ]; do
            sleep 1
            waited=$((waited + 1))
        done
        if kill -0 "${old_pid}" 2>/dev/null; then
            log "Перезапуск ComfyUI: PID ${old_pid} не завершился за 20 сек, посылаю kill -9."
            kill -9 "${old_pid}" 2>/dev/null || true
        fi
    fi

    # COMFYUI_ARGS делится по пробелам без eval; значения не печатаются
    read -r -a ARGS <<< "${COMFYUI_ARGS:-}"
    if [ "${#ARGS[@]}" -eq 0 ]; then
        log "Перезапуск ComfyUI: ОШИБКА: COMFYUI_ARGS пуст, ComfyUI не запущен заново."
        return 1
    fi
    local attn_str
    local -a ATTN_ARGS=()
    attn_str="$(comfy_attention_args "${1:-1}")"
    if [ -n "${attn_str}" ]; then
        read -r -a ATTN_ARGS <<< "${attn_str}"
        ARGS+=("${ATTN_ARGS[@]}")
    fi
    # Тот же способ, что в bootstrap.sh шаг 4б: cd в отдельном процессе шелла, вывод дописывается в лог
    (
        cd "${COMFY_DIR}" || exit 1
        nohup "${COMFY_PYTHON}" main.py "${ARGS[@]}" >> "${COMFY_LOG_FILE}" 2>&1 &
        printf '%s\n' "$!" > "${COMFY_PID_FILE}"
    )
    rc=$?
    if [ "${rc}" -ne 0 ]; then
        log "Перезапуск ComfyUI: ОШИБКА: не удалось перейти в ${COMFY_DIR} или запустить ComfyUI (код ${rc})."
        return 1
    fi
    new_pid="$(cat "${COMFY_PID_FILE}" 2>/dev/null || echo '?')"
    log "Перезапуск ComfyUI выполнен: новый PID ${new_pid}, вывод в ${COMFY_LOG_FILE}."
}

# Наблюдатель ComfyUI (Правило A): фоновый цикл ждёт первый ответ 200 от /system_stats и создаёт
# WORKER_COMFY_FLAG. Выходит сразу после создания файла или когда сервер воркера уже не работает.
# Не трогает comfy_answers (он из weights_download.sh и нужен шагам загрузки и ожидания).
# Процесс ComfyUI мёртв: нет процесса по PID из COMFY_PID_FILE (kill -0 не проходит) или это зомби
# (состояние Z в /proc/<pid>/stat: зомби отвечает на kill -0, но не работает; в контейнере без init так бывает).
# Нет PID или PID не число — не решаем, что процесс мёртв. Если /proc не читается, а kill -0 прошёл, процесс жив.
comfy_proc_dead() {
    local pid state
    pid="$(cat "${COMFY_PID_FILE:-/dev/null}" 2>/dev/null || true)"
    case "${pid}" in
        ''|*[!0-9]*) return 1 ;;
    esac
    if ! kill -0 "${pid}" 2>/dev/null; then
        return 0
    fi
    state="$(sed 's/^.*) //' "/proc/${pid}/stat" 2>/dev/null | cut -d' ' -f1)"
    [ "${state}" = "Z" ]
}

# Наблюдатель ComfyUI: на первом ответе создаёт WORKER_COMFY_FLAG и выходит. Если процесс ComfyUI умер раньше
# (флага ещё нет), создаёт WORKER_COMFY_DEAD_FLAG и выходит. Пока процесс жив и не отвечает, ничего не пишет.
start_comfy_watch() {
    (
        while kill -0 "${SERVER_PID}" 2>/dev/null; do
            if curl -sf -o /dev/null "${COMFY_READY_URL}"; then
                touch "${WORKER_COMFY_FLAG}" 2>/dev/null || true
                exit 0
            fi
            if [ ! -e "${WORKER_COMFY_FLAG}" ] && comfy_proc_dead; then
                touch "${WORKER_COMFY_DEAD_FLAG}" 2>/dev/null || true
                exit 0
            fi
            sleep "${COMFY_WATCH_POLL_SEC}"
        done
    ) &
}

log "Запуск контейнера воркера. Уровень логов: ${GEN_LOG_LEVEL:-INFO}."

# Флаг от прошлого запуска не должен открыть /health до готовности (SPEC 8.1)
rm -f "${WORKER_READY_FLAG}" "${WORKER_FAILED_FLAG}" "${WORKER_COMFY_FLAG}" "${WORKER_COMFY_DEAD_FLAG}"
log "Флаг готовности сброшен; до создания флага GET /health отвечает ok=false."

# --- 1. Проверка токена и инструментов ---
# Токен нужен, если в weights.json профиля стоит needs_token: true (LTX: репозиторий Lightricks закрыт). Z-Image открыт.
if [ "${NEED_TOKEN}" = "1" ] && [ -z "${HF_TOKEN:-}" ]; then
    log "ОШИБКА: Не задана переменная окружения HF_TOKEN. Репозиторий Lightricks/LTX-2.5 закрыт (gated), скачивание весов невозможно."
    exit 1
fi

ensure_downloader

# --- 2. Сервер воркера: стартует до загрузки весов (SPEC 8.1). Пока нет файла готовности, /health отвечает ok=false ---
log "Запускаю сервер воркера (до загрузки весов)..."
# stdout сервера не направляем в bootstrap.log: его строки уже идут в буфер GET /logs, и файл дал бы дубли.
# stderr (трассировки падения) пишется в bootstrap.log (D1), его хвост тоже попадает в GET /logs.
# Тип профиля для воркера (comfy_client.py читает WORKER_PROFILE_TYPE) берётся из profile.yaml через weights_plan.py meta.
WORKER_PROFILE_TYPE="${MODEL_TYPE}"
export WORKER_PROFILE_TYPE
log "Тип профиля для воркера: ${WORKER_PROFILE_TYPE}."
python3 "${REPO_DIR}/worker/server.py" >/dev/null 2>>"${WORKER_BOOTSTRAP_LOG}" &
SERVER_PID=$!
log "Сервер воркера запущен, PID: ${SERVER_PID}"
# Наблюдатель ComfyUI стартует сразу после сервера и до загрузки весов (Правило A)
start_comfy_watch
log "Наблюдатель ComfyUI запущен: флаг ${WORKER_COMFY_FLAG} появится на первом ответе ComfyUI."

# ComfyUI из шага 4б bootstrap.sh может уже отвечать. Если нет, ничего не делаем: он грузится параллельно с весами.
if comfy_answers; then
    COMFY_UP_EARLY=1
    log "ComfyUI уже отвечает до загрузки весов."
else
    log "ComfyUI пока не отвечает: он запущен на шаге 4б bootstrap и грузится параллельно с весами."
fi

# --- 2б. Проверка реальной скорости диска (256 МБ, запись >= 400 МБ/с, чтение >= 1000 МБ/с) ---
MIN_DISK_WRITE_MBPS="${MIN_DISK_WRITE_MBPS:-400}"
MIN_DISK_READ_MBPS="${MIN_DISK_READ_MBPS:-1000}"
_parse_dd_mbps() {
    python3 -c '
import re, sys
txt = sys.stdin.read()
m = re.search(r"([\d.]+)\s*(GB|MB|kB|B)/s", txt)
if not m:
    print("0")
    sys.exit(0)
val, unit = float(m.group(1)), m.group(2)
mult = {"GB": 1000.0, "MB": 1.0, "kB": 0.001, "B": 1e-6}[unit]
print(f"{val * mult:.1f}")
'
}
check_disk_speed() {
    local bench_file="${COMFY_MODELS_DIR}/._disk_bench_$$.tmp"
    mkdir -p "${COMFY_MODELS_DIR}"
    local w_out r_out w_mbps r_mbps
    w_out="$(dd if=/dev/zero of="${bench_file}" bs=1M count=256 oflag=direct 2>&1)" || \
        w_out="$(dd if=/dev/zero of="${bench_file}" bs=1M count=256 conv=fdatasync 2>&1)" || true
    w_mbps="$(printf '%s\n' "${w_out}" | _parse_dd_mbps)"
    r_out="$(dd if="${bench_file}" of=/dev/null bs=1M iflag=direct 2>&1)" || \
        r_out="$(dd if="${bench_file}" of=/dev/null bs=1M 2>&1)" || true
    r_mbps="$(printf '%s\n' "${r_out}" | _parse_dd_mbps)"
    rm -f "${bench_file}"
    log "[setup] Скорость диска: запись ${w_mbps} MB/s (мин ${MIN_DISK_WRITE_MBPS}), чтение ${r_mbps} MB/s (мин ${MIN_DISK_READ_MBPS})."
    python3 -c "import sys; sys.exit(0 if float('${w_mbps}') >= float('${MIN_DISK_WRITE_MBPS}') and float('${r_mbps}') >= float('${MIN_DISK_READ_MBPS}') else 1)"
}
if ! check_disk_speed; then
    log "ОШИБКА: скорость диска ниже порога (запись >= ${MIN_DISK_WRITE_MBPS} MB/s, чтение >= ${MIN_DISK_READ_MBPS} MB/s)."
    printf '%s\n' "disk_speed_low" > "${WORKER_FAIL_FILE}" 2>/dev/null || true
    wait "${SERVER_PID}"
    exit $?
fi

# --- 3. Загрузка файлов модели: список из weights.json профиля (через weights_plan.py files), файлы параллельно ---
log "Запускаю параллельную загрузку весов: ${MODEL_FILES_TOTAL} файлов."
# Строки: подкаталог, имя, путь в репо HF (пусто для LTX), базовый URL, разделитель TAB.
# Ошибка чтения списка — выход с кодом 1. Поля разбираются по TAB вручную: read с IFS=TAB схлопнул бы пустое поле.
ROWS="$(python3 "${REPO_DIR}/core/weights_plan.py" files "${PROFILE_DIR}")" || exit 1
# Проверка списка весов (ROWS из weights_plan.py files): не пуст, число строк = MODEL_FILES_TOTAL,
# в каждой строке ровно четыре поля через TAB (три табуляции), подкаталог и имя не пустые.
ROWS_OK=1
if [ -z "${ROWS}" ]; then ROWS_OK=0; fi
if [ "${ROWS_OK}" = 1 ] && [ "$(printf '%s\n' "${ROWS}" | wc -l)" -ne "${MODEL_FILES_TOTAL}" ]; then ROWS_OK=0; fi
if [ "${ROWS_OK}" = 1 ]; then
    while IFS= read -r chk; do
        chk_tabs="$(printf '%s' "${chk}" | tr -cd '\t' | wc -c)"
        if [ "${chk_tabs}" -ne 3 ]; then ROWS_OK=0; break; fi
        chk_sub="${chk%%$'\t'*}"; chk_rest="${chk#*$'\t'}"; chk_name="${chk_rest%%$'\t'*}"
        if [ -z "${chk_sub}" ] || [ -z "${chk_name}" ]; then ROWS_OK=0; break; fi
    done <<< "${ROWS}"
fi
if [ "${ROWS_OK}" != 1 ]; then
    echo "[setup] ОШИБКА: список весов профиля некорректен: ${PROFILE_DIR} (код 1)."
    exit 1
fi
# Условная установка ComfyUI-GGUF + патч gemma4 до скачивания весов (fail-fast за ~5 с)
# shellcheck source=install_gguf.sh
. "${REPO_DIR}/worker/install_gguf.sh"
if ! install_gguf_if_needed "${ROWS}"; then
    log "ОШИБКА: не удалось установить ComfyUI-GGUF / патч gemma4."
    printf '%s\n' "gguf_install_failed" > "${WORKER_FAIL_FILE}" 2>/dev/null || true
    wait "${SERVER_PID}"
    exit $?
fi
if printf '%s\n' "${ROWS}" | grep -q '\.gguf'; then
    COMFY_UP_EARLY=1
fi
while IFS= read -r line; do
    sub="${line%%$'\t'*}"; rest="${line#*$'\t'}"
    name="${rest%%$'\t'*}"; rest="${rest#*$'\t'}"
    rp="${rest%%$'\t'*}"; base="${rest#*$'\t'}"
    start_download "${sub}" "${name}" "${rp}" "${base}"
done <<< "${ROWS}"
wait_downloads
for dl_pid in "${DL_PIDS[@]}"; do
    if ! wait "${dl_pid}"; then
        WEIGHTS_FAILED=1
    fi
done
# --- 3б. Отказ загрузки весов: сервер остаётся, GET /health отвечает ok=false и reason=weights_failed ---
if [ "${WEIGHTS_FAILED}" -eq 1 ]; then
    if ! printf 'weights_failed\n' > "${WORKER_FAILED_FLAG}"; then
        log "ОШИБКА: не удалось записать файл причины отказа."
    fi
    log "ОШИБКА: веса модели не загружены. Сервер воркера остаётся запущен, файл готовности не создан, ожидание ComfyUI пропущено."
    wait "${SERVER_PID}"
    EXIT_CODE=$?
    log "Сервер воркера завершился (код ${EXIT_CODE})."
    exit "${EXIT_CODE}"
fi
if [ -z "${MODEL_PROFILE:-}" ] || [ "${MODEL_PROFILE}" = "ltx25" ]; then
    log "Все файлы модели LTX-2.5 на месте."
else
    log "Все файлы модели на месте (профиль ${MODEL_PROFILE})."
fi

# Перезапуск ComfyUI не более одного раза: только если он отвечал до конца последней загрузки (мог не увидеть все файлы)
if [ "${COMFY_UP_EARLY}" -eq 1 ]; then
    restart_comfy
else
    log "Перезапуск ComfyUI не нужен: ComfyUI не отвечал до окончания загрузки весов."
fi

# --- 4. Ожидание ComfyUI на порту 18188 ---
# Строка для разбора времени: все ли веса на месте в момент, когда ComfyUI уже может быть запущен.
# Открытый вопрос (SPEC 8.5): поднимается ли ComfyUI раньше весов и видит ли он их. Первый прогон покажет.
PRESENT=0
for model_path in "${MODEL_PATHS[@]}"; do
    if [ -s "${model_path}" ] && [ ! -f "${model_path}.aria2" ]; then
        PRESENT=$((PRESENT + 1))
    fi
done
ALL_PRESENT="нет"
if [ "${PRESENT}" -eq "${MODEL_FILES_TOTAL}" ]; then
    ALL_PRESENT="да"
fi
log "Веса перед ожиданием ComfyUI: все файлы на месте: ${ALL_PRESENT} (${PRESENT} из ${MODEL_FILES_TOTAL})."

log "Ожидаю готовности ComfyUI на порту 18188 (до ${COMFY_TIMEOUT_SEC} сек)..."
ELAPSED=0
READY=0
ATTN_ATTEMPT=1
while [ "${ELAPSED}" -lt "${COMFY_TIMEOUT_SEC}" ]; do
    if curl -sf -o /dev/null "${COMFY_READY_URL}"; then
        READY=1
        break
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        log "ОШИБКА: процесс сервера воркера неожиданно завершился."
        exit 1
    fi
    comfy_pid="$(cat "${COMFY_PID_FILE}" 2>/dev/null || true)"
    if [ -n "${comfy_pid}" ] && ! kill -0 "${comfy_pid}" 2>/dev/null && [ "${ATTN_ATTEMPT}" -lt 3 ]; then
        ATTN_ATTEMPT=$((ATTN_ATTEMPT + 1))
        log "ComfyUI завершился, пробую fallback attention (попытка ${ATTN_ATTEMPT})..."
        restart_comfy "${ATTN_ATTEMPT}" || true
    fi
    sleep "${COMFY_POLL_SEC}"
    ELAPSED=$((ELAPSED + COMFY_POLL_SEC))
done

if [ "${READY}" -ne 1 ]; then
    log "Проверка готовности ComfyUI (${COMFY_READY_URL}): НЕ ПРОЙДЕНА за ${COMFY_TIMEOUT_SEC} сек."
    log "ОШИБКА: ComfyUI на порту 18188 не стал готов за ${COMFY_TIMEOUT_SEC} сек."
    exit 1
fi
log "Проверка готовности ComfyUI (${COMFY_READY_URL}): пройдена, прошло ${ELAPSED} сек."
log "ComfyUI готов к работе (прошло ${ELAPSED} сек)."

# Веса и ComfyUI готовы: создаём файл, по которому GET /health вернёт ok=true (SPEC 8.1)
if ! touch "${WORKER_READY_FLAG}"; then
    log "ОШИБКА: не удалось создать файл готовности воркера (${WORKER_READY_FLAG})."
    exit 1
fi
log "Воркер готов: файл готовности создан, GET /health может вернуть ok=true."

# --- 5. Работа до завершения сервера воркера ---
wait "${SERVER_PID}"
EXIT_CODE=$?
log "Сервер воркера завершился (код ${EXIT_CODE})."
exit "${EXIT_CODE}"
