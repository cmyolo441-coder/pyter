#!/bin/sh
# Build a one-file Linux x86_64 binary. Requires PyInstaller.
#
# The build runs inside an isolated virtual environment that contains only
# Pyter's runtime dependencies. Building in the host environment makes
# PyInstaller follow optional imports from rich/openai (IPython, pandas,
# ipywidgets, pytest, ...) and can pull in the entire site-packages tree.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/dist}"
BUILD_DIR="${BUILD_DIR:-${TMPDIR:-/tmp}/pyter-pyinstaller-build}"
VENV_DIR="${BUILD_VENV:-${TMPDIR:-/tmp}/pyter-build-venv}"
ASSET="pyter-linux-x86_64"
PYTHON_BIN="${PYTHON:-python3}"

if [ ! -x "$VENV_DIR/bin/python" ]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv --python "$PYTHON_BIN" "$VENV_DIR" >/dev/null
        uv pip install --python "$VENV_DIR/bin/python" --quiet -e "$ROOT" pyinstaller
    else
        "$PYTHON_BIN" -m venv "$VENV_DIR"
        "$VENV_DIR/bin/python" -m pip install --quiet --upgrade pip
        "$VENV_DIR/bin/python" -m pip install --quiet -e "$ROOT" pyinstaller
    fi
fi

PY="$VENV_DIR/bin/python"
if ! "$PY" -c "import PyInstaller" >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$PY" --quiet -e "$ROOT" pyinstaller
    else
        "$PY" -m pip install --quiet -e "$ROOT" pyinstaller
    fi
fi

rm -rf "$OUTPUT_DIR/.pyinstaller"
mkdir -p "$OUTPUT_DIR" "$BUILD_DIR"

PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m PyInstaller \
    --onefile \
    --clean \
    --noconfirm \
    --name pyter \
    --paths "$ROOT/src" \
    --distpath "$OUTPUT_DIR/.pyinstaller" \
    --workpath "$BUILD_DIR" \
    --specpath "$BUILD_DIR" \
    "$ROOT/main.py"

mv "$OUTPUT_DIR/.pyinstaller/pyter" "$OUTPUT_DIR/$ASSET"
chmod 0755 "$OUTPUT_DIR/$ASSET"
cp "$ROOT/scripts/install.sh" "$OUTPUT_DIR/install.sh"
chmod 0755 "$OUTPUT_DIR/install.sh"
echo "Built $OUTPUT_DIR/$ASSET"
echo "Built $OUTPUT_DIR/install.sh"
