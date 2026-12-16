# Run a task with the model: `strata agent`

`strata agent` gives the model you serve a task and six tools, and lets it work: list a folder, read a file, search, write, edit, run a
command. It is for a person who wants the model on their own machine to do something in one folder, without installing a coding app.
The tools can only touch that folder, and every change asks first unless you say otherwise.

## Before you start

A model must already be serving. `strata launch` starts one; `strata launch --status` shows what is running. The agent does not download a
model, start a server or change any setting.

The command is part of the Terminal, so it needs nothing beyond what the Terminal already installs. In a source checkout, run
`python terminal/strata.py agent ...` from the repository root instead of `strata agent ...`.

## Quick start

```sh
strata launch                                        # a model is serving, in another terminal
strata agent --plan "fix the failing test"           # what would be sent, and nothing is sent
strata agent "the tests in tests/test_app.py fail: find out why and fix it"
```

The steps (which tool, with what arguments) go to standard error; the answer goes to standard output, so this works:

```sh
strata agent "summarise src/" > summary.txt
```

At a terminal, `strata agent` with no task stays open for more tasks:

```sh
strata agent
> add a docstring to every public function in src/
> /exit
```

`/help` lists the commands of that prompt: `/exit`, `/tools`, `/session`, `/new`, `/auto`, `/ask`, `/read-only`.

## The tools

| Tool | Changes something | What it does |
| --- | --- | --- |
| `list_files` | no | Lists the entries of a folder. |
| `read_file` | no | Reads a text file with line numbers; `start_line` and `max_lines` for a long one. |
| `search_files` | no | Finds a regular expression in the files of a folder, one match per line; `glob` narrows the files. |
| `write_file` | yes | Writes a whole text file, creating it or replacing what it holds. |
| `edit_file` | yes | Replaces one exact piece of text. The text must appear exactly once. |
| `run_command` | yes | Runs a shell command in the workspace and returns its output and exit code. |

Every path is resolved against the workspace. `..`, an absolute path elsewhere and a symbolic link that points out of the folder are
refused before a file is opened. Searches skip `.git`, `node_modules`, virtual environments and build folders.

A tool that cannot run returns words instead of a result: a missing file, an argument that is not JSON, a command that was refused. The
model reads them and can take another way.

## Approval

| Rule | `write_file`, `edit_file`, `run_command` |
| --- | --- |
| `--approval ask` (default) | Ask before each call: `[y] yes`, `[n] no`, `[a] always for this run`. |
| `--approval auto` (or `--yes`) | Run without asking. |
| `--approval read-only` | Refused. Reading, listing and searching still work. |

A refusal is not an error: the model is told, and it is expected to say what it wanted to do instead of trying the same thing another way.
When there is no terminal to ask at (a pipe, a script, a service), a change is refused, with a line saying so. `--yes` is how a script
allows changes.

## Options

| Option | What it does |
| --- | --- |
| `--workspace DIR` | The folder the run may read and change. Default: the current folder. |
| `--url URL` | The server root, for example `http://127.0.0.1:8095`. |
| `--connection NAME` | Use the address and key reference of a saved connection (`strata connection create`). |
| `--model NAME` | The model id to ask for. Default: the one the server lists. |
| `--key-env NAME` | The environment variable that holds the API key. |
| `--approval ask\|auto\|read-only` | See above. |
| `--yes` | Same as `--approval auto`. |
| `--max-steps N` | Stop after N requests and ask for a summary. Default 40, at most 500. |
| `--max-tokens N` | The longest answer of one step. Default: an eighth of the window, at most 4096. |
| `--context N` | The model's context window, for the budget. Default 32768. |
| `--timeout SECONDS` | How long one step may take. Default 600. |
| `--session NAME` | Use this session: an existing one is continued, a new name is created. |
| `--resume [NAME]` | Continue a session: the newest, or the one named. |
| `--list-sessions` | List the saved sessions and stop. |
| `--list-tools` | List the tools and stop. |
| `--plan` | Show the server, workspace, tools and instructions; send nothing. |
| `--output human\|json\|jsonl` | Words, one JSON object at the end, or one JSON event per line. |
| `--json` | Same as `--output json`. |
| `--quiet` | No progress lines; the answer is still printed. |

The address, the key and the model are found the same way `strata connect` finds them: `--url`, then a saved connection, then the model a
`strata launch` is serving, then `http://127.0.0.1:8095`. The key comes from `--key-env`, the connection's credential variable, the running
launch, or `STRATA_API_KEY`.

## Sessions

A run is saved as it goes, so a task can be continued later:

```sh
strata agent --list-sessions
strata agent --resume                       # the newest session
strata agent --resume 20261215-101500 "now do the same in src/"
strata agent --session refactor "rename add to plus in calc.py"
```

The session holds the messages exactly as they were sent, the task and how the run ended. The API key is never written. On Linux and macOS
sessions live in `${XDG_STATE_HOME:-~/.local/state}/strata/agent/sessions`; on Windows in
`%LOCALAPPDATA%\Strata\agent\sessions`; `STRATA_AGENT_DIR` names an absolute folder to keep them under instead (they go in its `sessions/`
subfolder). The folder is owner-only. `--resume` without `--workspace` continues in the folder the session started in.

## Scripting

```sh
strata agent --output json --yes "bump the version to 0.3.0 everywhere"
echo "explain src/app.py" | strata agent --approval read-only --output json
```

`--output json` prints one object at the end:

```json
{"schema_version": 1, "ok": true, "status": "done", "text": "…", "steps": 4,
 "tool_calls": [{"step": 1, "name": "read_file", "arguments": {"path": "src/app.py"}, "ok": true, "chars": 812}],
 "usage": {"prompt_tokens": 1200, "completion_tokens": 90, "total_tokens": 1290},
 "session": "20261215-101500", "model": "…", "workspace": "/home/me/code/site", "url": "http://127.0.0.1:8095"}
```

`--output jsonl` prints one event per line as it happens: `step`, `text`, `reasoning`, `tool`, `result`, `notice`, `message`, and a last
`done`.

| Exit code | Meaning |
| --- | --- |
| 0 | The model finished the task. |
| 1 | The step limit was reached; the answer is a summary of what was done. |
| 2 | A usage problem: a folder that is not there, a bad address, no task. |
| 3 | The server could not be reached, refused the key, or failed the request. |
| 5 | A saved session or connection record cannot be used. |
| 130 | Interrupted with Ctrl+C; the session keeps what was done. |

## The context window

A local model has a small window, and a conversation with tool results grows quickly. Before every request the agent fits the conversation
to `--context` minus `--max-tokens`: the oldest tool output is replaced with a line saying how much was removed, then whole old turns are
dropped, and as a last resort the newest result is cut. The newest step is never trimmed. The model is told when this happens.

Set `--context` to the window the server was started with (`strata launch --context 64k` serves 65536). A budget larger than the real window
means the server cuts the prompt instead, and the model loses the task.

## What this does not do

- No network tool. The agent cannot fetch a page; a `run_command` you allow could.
- No MCP tools. Strata's MCP server is for other apps; the agent has its own six tools.
- No sub-agents, no plan file, no image input.
- `run_command` is not sandboxed. It starts in the workspace and inherits your environment except the `STRATA_*` variables (so the server's
  key is not handed to it), but it runs with your rights. Allow it only in a folder you would give a person.
- The workspace check stops a path that leaves the folder. It is not a security boundary against a command you approved.
- No measurement of answer quality is published for this command. A model that writes a wrong edit writes a wrong edit.

## History / older measurements

None yet.
