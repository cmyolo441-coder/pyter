#!/bin/sh
# Build a one-file Linux x86_64 binary. Requires PyInstaller.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/dist}"
BUILD_DIR="${BUILD_DIR:-${TMPDIR:-/tmp}/pyter-pyinstaller-build}"
ASSET="pyter-linux-x86_64"

if ! command -v pyinstaller >/dev/null 2>&1; then
    echo "PyInstaller is required. Install it in a virtual environment first." >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR" "$BUILD_DIR"
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" pyinstaller \
    --onefile \
    --clean \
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
