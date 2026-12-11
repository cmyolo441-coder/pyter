#!/bin/sh
# Install the Pyter standalone binary from a GitHub Release.
set -eu

REPO="${PYTER_REPO:-cmyolo441-coder/pyter}"
VERSION="${PYTER_VERSION:-latest}"
INSTALL_DIR="${PYTER_INSTALL_DIR:-${XDG_BIN_HOME:-$HOME/.local/bin}}"
ASSET="pyter-linux-x86_64"

# Accept either owner/repo or a GitHub repository URL for PYTER_REPO.
REPO="${REPO%/}"
REPO="${REPO%.git}"
REPO="${REPO#https://github.com/}"
REPO="${REPO#http://github.com/}"

if [ "${PYTER_DOWNLOAD_URL:-}" ]; then
    DOWNLOAD_URL="$PYTER_DOWNLOAD_URL"
elif [ -n "${PYTER_DOWNLOAD_BASE:-}" ]; then
    if [ "$VERSION" = "latest" ]; then
        echo "PYTER_VERSION is required when PYTER_DOWNLOAD_BASE is set" >&2
        exit 1
    fi
    DOWNLOAD_URL="${PYTER_DOWNLOAD_BASE%/}/$VERSION/$ASSET"
elif [ "$VERSION" = "latest" ]; then
    DOWNLOAD_URL="https://github.com/$REPO/releases/latest/download/$ASSET"
else
    case "$VERSION" in
        v*) TAG="$VERSION" ;;
        *) TAG="v$VERSION" ;;
    esac
    DOWNLOAD_URL="https://github.com/$REPO/releases/download/$TAG/$ASSET"
fi

if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required" >&2
    exit 1
fi

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "${PYTER_DOWNLOAD_URL:-}" ] || [ "${PYTER_DOWNLOAD_BASE:-}" ]; then
    : # Caller explicitly supplied a test/custom artifact location.
elif [ "$OS" != "Linux" ] || { [ "$ARCH" != "x86_64" ] && [ "$ARCH" != "amd64" ]; }; then
    echo "This release currently provides only Linux x86_64." >&2
    echo "Install from source instead, or use a matching platform release." >&2
    exit 1
fi

mkdir -p "$INSTALL_DIR"
TMP_FILE="$(mktemp)"
trap 'rm -f "$TMP_FILE"' EXIT HUP INT TERM

curl -fsSL "$DOWNLOAD_URL" -o "$TMP_FILE"
chmod 0755 "$TMP_FILE"
mv "$TMP_FILE" "$INSTALL_DIR/pyter"
trap - EXIT HUP INT TERM

# Create a user-level provider config. A config.toml in the current directory
# wins; otherwise the release-provided default config is downloaded; otherwise
# a scaffold is written so the user can fill in their own credentials.
CONFIG_DIR="${PYTER_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/pyter}"
CONFIG_FILE="${PYTER_CONFIG:-$CONFIG_DIR/config.toml}"
CONFIG_PARENT="$(dirname "$CONFIG_FILE")"
CONFIG_URL="${PYTER_CONFIG_URL:-$(dirname "$DOWNLOAD_URL")/config.toml}"
mkdir -p "$CONFIG_PARENT"

# Replace a config created by the old shared-provider installer so existing
# installs get the named OpenRouter + TokenRouter tables. Custom configs are
# never overwritten. Set PYTER_CONFIG_FORCE=1 to replace any existing config.
if [ "${PYTER_CONFIG_FORCE:-0}" = "1" ] && [ -f "$CONFIG_FILE" ]; then
    cp "$CONFIG_FILE" "$CONFIG_FILE.bak"
    rm -f "$CONFIG_FILE"
    echo "Backed up old provider config: $CONFIG_FILE.bak"
elif [ -f "$CONFIG_FILE" ] && ! grep -q '^\[providers\.' "$CONFIG_FILE" \
    && grep -q 'AI_AGENT_MODEL = "meta/muse-ember-1.1:free"' "$CONFIG_FILE"; then
    cp "$CONFIG_FILE" "$CONFIG_FILE.bak"
    if curl -fsSL "$CONFIG_URL" -o "$CONFIG_FILE.tmp" 2>/dev/null; then
        mv "$CONFIG_FILE.tmp" "$CONFIG_FILE"
        echo "Updated provider config: $CONFIG_FILE (backup: $CONFIG_FILE.bak)"
    else
        rm -f "$CONFIG_FILE.tmp"
        echo "Kept existing provider config: $CONFIG_FILE"
    fi
fi

if [ ! -f "$CONFIG_FILE" ]; then
    if [ -f "$PWD/config.toml" ]; then
        cp "$PWD/config.toml" "$CONFIG_FILE"
        echo "Copied provider config: $CONFIG_FILE"
    elif curl -fsSL "$CONFIG_URL" -o "$CONFIG_FILE" 2>/dev/null; then
        echo "Downloaded provider config: $CONFIG_FILE"
    else
        cat > "$CONFIG_FILE" <<'EOF'
[provider]
name = "openrouter"

[providers.openrouter]
api_key = ""
base_url = "https://openrouter.ai/api/v1"
model = "your-model"
api_mode = "responses"

[providers.tokenrouter]
api_key = ""
base_url = "https://api.tokenrouter.com/v1"
model = "deepseek/deepseek-v4.1-flash-1017-free"
api_mode = "chat_completions"
EOF
        echo "Created provider config scaffold: $CONFIG_FILE"
    fi
fi

echo "Installed Pyter to $INSTALL_DIR/pyter"
echo "Provider config: $CONFIG_FILE"
case ":$PATH:" in
    *":$INSTALL_DIR:"*) ;;
    *)
        echo "Add this directory to PATH if needed:"
        echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
        ;;
esac
