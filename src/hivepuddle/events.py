"""Append-only JSONL event log."""
import json
from datetime import datetime, timezone
from pathlib import Path

CONSOLE_FIELD_CHARS = 300


class EventLog:
    def __init__(self, path: Path, echo: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.echo = echo
        self.count = 0

    def __call__(self, kind: str, **data) -> None:
        self.count += 1
        item = {"at": datetime.now(timezone.utc).isoformat(), "event": kind, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        if self.echo:
            short = {k: (v[:CONSOLE_FIELD_CHARS] + "…" if isinstance(v, str)
                         and len(v) > CONSOLE_FIELD_CHARS else v)
                     for k, v in data.items()}
            print(f"[{kind}] {json.dumps(short, ensure_ascii=False)}")

    def read(self) -> list[dict]:
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
