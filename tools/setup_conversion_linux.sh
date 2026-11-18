#!/bin/sh
# Keep dependencies on the WSL ext4 disk. Ubuntu's /tmp can be tmpfs and
# disappears when the VM stops; /var/tmp persists across those restarts.
set -eu
PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ENV_ROOT=${IR_CONVERT_ENV_ROOT:-/var/tmp/project3-ir-convert-20261118}
UV="$PROJECT_ROOT/.tools/linux/uv-x86_64-unknown-linux-gnu/uv"
PY_ARCHIVE="$PROJECT_ROOT/.tools/downloads/python311-linux.tar.gz"
if [ ! -x "$UV" ] || [ ! -f "$PY_ARCHIVE" ]; then
    echo 'Missing project-local uv/Python bootstrap downloads. Use the Colab notebook instead.' >&2
    exit 1
fi
mkdir -p "$ENV_ROOT"
if [ ! -x "$ENV_ROOT/python/bin/python3.11" ]; then
    echo "6fc38e1091600b29efb931ac77ecda9dd9b57ee19f7519e5b21042bf6eef3856  $PY_ARCHIVE" | sha256sum -c -
    tar -xzf "$PY_ARCHIVE" -C "$ENV_ROOT"
fi
export UV_CACHE_DIR="$ENV_ROOT/cache"
export UV_HTTP_TIMEOUT=120
export UV_CONCURRENT_DOWNLOADS=4
if [ ! -x "$ENV_ROOT/env/bin/python" ]; then
    "$UV" venv --python "$ENV_ROOT/python/bin/python3.11" "$ENV_ROOT/env"
fi
if [ -f "$PROJECT_ROOT/.tools/wheels/torch-2.9.1+cpu-cp311-cp311-manylinux_2_28_x86_64.whl" ]; then
    "$UV" pip install --python "$ENV_ROOT/env/bin/python" --find-links "$PROJECT_ROOT/.tools/wheels" -r "$PROJECT_ROOT/tools/requirements-conversion.txt"
else
    "$UV" pip install --python "$ENV_ROOT/env/bin/python" --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
    "$UV" pip install --python "$ENV_ROOT/env/bin/python" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r "$PROJECT_ROOT/tools/requirements-conversion.txt"
fi
printf '%s\n' "$ENV_ROOT/env/bin/python" > "$PROJECT_ROOT/artifacts/conversion-python.path"
"$UV" pip freeze --python "$ENV_ROOT/env/bin/python" > "$PROJECT_ROOT/artifacts/requirements-conversion-lock.txt"
echo "Ready: $ENV_ROOT/env/bin/python"
