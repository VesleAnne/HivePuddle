"""Data models: the decision an agent returns and the runtime limits."""
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

Action = Literal[
    "announce", "claim", "complete", "send", "spawn",
    "write_file", "append_file", "edit_file", "read_file", "approve", "reject", "idle"
]


class Decision(BaseModel):
    """One agent action per round. The JSON schema of this model is sent to Ollama.

    Lengths are deliberately NOT constrained here: an over-long reply would fail
    validation and silently become `idle`. Limits are enforced by the runtime
    instead, which tells the agent what was wrong.
    """

    action: Action
    task_id: str = ""
    target: str = ""
    path: str = ""
    old_text: str = ""      # edit_file: the exact fragment to replace
    text: str = ""


@dataclass(frozen=True)
class Limits:
    max_tasks: int = 20
    snapshot_result_chars: int = 300   # task results shown in prompts
    inbox_size: int = 10               # newest messages shown per round
    title_chars: int = 250
    message_chars: int = 2000
    result_chars: int = 4000           # `complete` text; longer output belongs in a file
    max_files: int = 40
    file_chars: int = 50_000           # max size of one workspace file
    read_chars: int = 12_000           # max file content returned by read_file
    check_chars: int = 600             # verification report length in feedback
    max_rejections: int = 3            # review rounds before a submission is accepted anyway
    review_notes_chars: int = 2000
