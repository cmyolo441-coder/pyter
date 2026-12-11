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

Pyter uses any OpenAI-compatible Chat Completions provider.

```bash
export PYTER_API_KEY="..."       # or OPENAI_API_KEY
export PYTER_MODEL="gpt-4o-mini" # or OPENAI_MODEL
export PYTER_BASE_URL="https://api.openai.com/v1"
```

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
