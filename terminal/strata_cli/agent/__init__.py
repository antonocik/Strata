"""`strata agent`: a task run on a model Strata serves, with tools that touch one folder.

The package is standard library only, like the rest of the Terminal outside `serve` and `bench`. It has four parts:

- `protocol.py`: one streamed turn against `/v1/chat/completions`, and the served model's name.
- `tools.py`: the tools (list, read, write, edit, search, run a command) and the workspace that bounds them.
- `loop.py`: the conversation, the approval of a tool, the context budget and the step limit.
- `session.py`: the transcript on disk, so a task can be resumed.

`cmd.py` is the command itself. Nothing here starts, stops or configures a server: it uses one that already answers.
"""
