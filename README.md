# Pyter

Pyter is a fully Python terminal AI agent CLI. Its compact terminal layout,
`›` composer, `•` transcript markers, slash commands, and shortcuts are modeled
on Open Interpreter while keeping the implementation in Python.

## Run

```bash
python -m pip install -e .
pyter
```

Or run from this checkout:

```bash
PYTHONPATH=src python -m pyter
```

Pass a prompt to run once:

```bash
pyter "explain this repository"
```

## Model provider

Pyter uses any OpenAI-compatible Chat Completions provider. It can also use an
OpenAI-compatible Responses provider by setting `AI_AGENT_API_MODE=responses`.

```bash
export PYTER_API_KEY="..."       # or OPENAI_API_KEY / OPENROUTER_API_KEY
export PYTER_MODEL="gpt-4o-mini" # or OPENAI_MODEL / AI_AGENT_MODEL
export PYTER_BASE_URL="https://api.openai.com/v1" # or OPENROUTER_BASE_URL
```

A `config.toml` file in the working directory is loaded when it exists. Process
environment variables take precedence. Copy `config.example.toml` to
`config.toml` and fill in your provider settings; `config.toml` is gitignored.
For OpenRouter Responses:

```toml
[provider]
OPENROUTER_API_KEY = "..."
AI_AGENT_MODEL = "your-model"
AI_AGENT_API_MODE = "responses"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
```

Generic aliases `api_key`, `base_url`, `model`, and `api_mode` are also accepted.
Environment names include `PYTER_API_KEY`, `OPENAI_API_KEY`,
`OPENROUTER_API_KEY`, `PYTER_BASE_URL`, `OPENAI_BASE_URL`,
`OPENROUTER_BASE_URL`, `PYTER_MODEL`, `OPENAI_MODEL`, `AI_AGENT_MODEL`,
`PYTER_API_MODE`, and `AI_AGENT_API_MODE`.

## Standalone binary

### Curl install + run (Linux x86_64)

```bash
curl -fsSL https://github.com/cmyolo441-coder/pyter/releases/latest/download/install.sh | sh
pyter
```

The installer puts `pyter` in `~/.local/bin` by default and sets up
`~/.config/pyter/config.toml` if it does not exist. Add the printed directory to
`PATH` if your shell does not already include `~/.local/bin`.

Config resolution during install:

1. If `./config.toml` exists in the directory where `curl` is run, it is copied.
2. Otherwise the default provider config shipped with the release is downloaded.
3. If neither is available, a scaffold with empty credentials is written.

A `config.toml` in the directory where `pyter` is run takes precedence over the
user-level config. `PYTER_CONFIG=/path/to/config.toml` selects an explicit file.
Process environment variables take precedence.

The release-provided config contains a shared OpenRouter credential so that the
`curl | sh` flow works without extra setup. Replace it with your own key in
`~/.config/pyter/config.toml` and rotate the shared key if it is abused.

```toml
[provider]
OPENROUTER_API_KEY = "your-openrouter-api-key"
AI_AGENT_MODEL = "your-model"
AI_AGENT_API_MODE = "responses"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
```

Optional installer overrides:

```text
PYTER_INSTALL_DIR=$HOME/.local/bin
PYTER_CONFIG_DIR=$HOME/.config/pyter
PYTER_CONFIG=$HOME/.config/pyter/config.toml
PYTER_VERSION=latest        # or a release tag / version, e.g. v0.1.0
PYTER_REPO=cmyolo441-coder/pyter
```

To rebuild the Linux x86_64 artifact from this checkout:

```bash
python -m pip install pyinstaller
sh scripts/build-binary.sh
```

The outputs are `dist/pyter-linux-x86_64`, `dist/install.sh`, and (after
`OUTPUT_DIR` is set) matching artifacts in the selected output directory.

Useful options:

```text
--model MODEL
--base-url URL
--api-key KEY
--cwd DIRECTORY
--no-tools
--approval-mode ask|auto|read-only
--max-steps N
--version
```

`PYTER_PERMISSION_MODE` can set the default approval mode. `ask` requests
approval before shell commands or file changes, `auto` approves them, and
`read-only` denies them. File tools are restricted to the current working
directory. Shell commands run with the user's permissions after approval; Pyter
does not claim to provide an OS sandbox.

## Slash commands

```text
/model [name]       show or change the model
/new                start a new conversation
/clear              clear and start a new conversation
/status             show session configuration
/pwd                show current directory
/cd PATH            change directory
/init               create AGENTS.md if missing
/diff               show git diff
/review             review current changes
/compact            summarize earlier conversation
/export [file]      export conversation as Markdown
/copy               copy last response when a clipboard tool is available
/help               show commands and shortcuts
/quit               exit
```

Aliases: `/exit`, `/q`, `/cwd`, `/shortcuts`, `/?`, `/reset`.

## Tools

The agent can read files, list directories, write files, replace exact text, and
run shell commands. Mutating tools require approval in `ask` mode. Set
`PYTER_ALLOW_OUTSIDE=1` only if you explicitly want read/list/write/replace
tools to access paths outside the working directory.

## Keyboard

```text
Enter       submit
Ctrl+D      quit
Ctrl+C      cancel/clear input
?           shortcuts when composer is empty
/           slash commands
```
