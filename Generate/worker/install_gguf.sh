#!/usr/bin/env bash
# Generate/worker/install_gguf.sh — условная установка ComfyUI-GGUF + патч gemma4.
# Подключается через source из setup.sh и switch_profile.sh.

GGUF_REPO_URL="https://github.com/city96/ComfyUI-GGUF.git"
GGUF_COMMIT="6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
GGUF_PATCH_URL="https://huggingface.co/elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF/resolve/main/patches/ComfyUI-GGUF-ltx25-gemma4.patch"
GGUF_PATCH_SHA256="1c36aa38fa9c86ec503926bc6b35226e2575b3bfd27b352bff50deccb1cd958e"

install_gguf_if_needed() {
    local rows="${1:-}"
    local comfy_dir="${COMFY_DIR:-/opt/workspace-internal/ComfyUI}"
    local plugin_dir="${comfy_dir}/custom_nodes/ComfyUI-GGUF"
    local marker="${plugin_dir}/.gemma4_patched"
    local py_bin="${PYTHON_BIN:-${COMFY_PYTHON:-/venv/main/bin/python}}"
    if [ ! -x "${py_bin}" ]; then
        py_bin="python3"
    fi

    if ! printf '%s\n' "${rows}" | grep -q '\.gguf'; then
        return 0
    fi

    if [ -f "${marker}" ]; then
        log "[gguf] ComfyUI-GGUF и патч gemma4 уже установлены, пропускаю."
        return 0
    fi

    log "[gguf] Установка ComfyUI-GGUF (${GGUF_COMMIT:0:8})..."
    mkdir -p "${comfy_dir}/custom_nodes"
    if [ ! -d "${plugin_dir}/.git" ]; then
        rm -rf "${plugin_dir}"
        git clone --quiet "${GGUF_REPO_URL}" "${plugin_dir}" || {
            log "[gguf] ОШИБКА: не удалось клонировать ComfyUI-GGUF."
            return 1
        }
    fi
    git -C "${plugin_dir}" fetch --quiet origin || true
    git -C "${plugin_dir}" checkout --quiet "${GGUF_COMMIT}" || {
        log "[gguf] ОШИБКА: не удалось переключиться на коммит ${GGUF_COMMIT}."
        return 1
    }

    if [ -f "${plugin_dir}/requirements.txt" ]; then
        "${py_bin}" -m pip install --no-cache-dir -q -r "${plugin_dir}/requirements.txt" || {
            log "[gguf] ОШИБКА: не удалось установить зависимости ComfyUI-GGUF (${py_bin})."
            return 1
        }
    fi
    "${py_bin}" -c "import gguf" || {
        log "[gguf] ОШИБКА: модуль gguf недоступен в ${py_bin} после установки."
        return 1
    }

    local patch_file
    patch_file="$(mktemp /tmp/gemma4_gguf_XXXXXX.patch)"
    if [ -n "${HF_TOKEN:-}" ]; then
        curl -sSL --fail -H @<(printf 'Authorization: Bearer %s\n' "${HF_TOKEN}") "${GGUF_PATCH_URL}" -o "${patch_file}"
    else
        curl -sSL --fail "${GGUF_PATCH_URL}" -o "${patch_file}"
    fi
    if [ $? -ne 0 ] || [ ! -s "${patch_file}" ]; then
        rm -f "${patch_file}"
        log "[gguf] ОШИБКА: не удалось скачать патч gemma4."
        return 1
    fi

    local got_sha
    got_sha="$(sha256sum "${patch_file}" | awk '{print $1}')"
    if [ "${got_sha}" != "${GGUF_PATCH_SHA256}" ]; then
        rm -f "${patch_file}"
        log "[gguf] ОШИБКА: несовпадение SHA-256 патча (${got_sha} != ${GGUF_PATCH_SHA256})."
        return 1
    fi

    if git -C "${plugin_dir}" apply --check "${patch_file}" 2>/dev/null; then
        git -C "${plugin_dir}" apply "${patch_file}" || {
            rm -f "${patch_file}"
            log "[gguf] ОШИБКА: не удалось применить патч gemma4."
            return 1
        }
    elif ! git -C "${plugin_dir}" apply --reverse --check "${patch_file}" 2>/dev/null; then
        rm -f "${patch_file}"
        log "[gguf] ОШИБКА: патч gemma4 несовместим с текущей версией ComfyUI-GGUF."
        return 1
    fi

    rm -f "${patch_file}"
    touch "${marker}"
    log "[gguf] ComfyUI-GGUF и патч gemma4 успешно установлены."
    return 0
}
