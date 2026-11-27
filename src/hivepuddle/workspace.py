"""A sandboxed folder where agents read and write files."""
import re
from pathlib import Path, PurePosixPath

from hivepuddle.models import Limits

_SAFE_PATH = re.compile(r"^[A-Za-z0-9_\-./]+$")
MAX_PATH_CHARS = 120


class WorkspaceError(ValueError):
    """Raised for invalid paths and limit violations; the message goes back to the agent."""


class Workspace:
    def __init__(self, root: Path, limits: Limits | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.root = self.root.resolve()
        self.limits = limits or Limits()

    def normalize(self, rel: str) -> str:
        """Validate a relative path and return it in canonical form (e.g. 'src/game.js')."""
        rel = (rel or "").strip()
        if not rel:
            raise WorkspaceError("path is empty")
        if len(rel) > MAX_PATH_CHARS:
            raise WorkspaceError(f"path longer than {MAX_PATH_CHARS} characters")
        if not _SAFE_PATH.match(rel):
            raise WorkspaceError("path may only contain letters, digits, _ - . /")
        pure = PurePosixPath(rel)
        if pure.is_absolute() or any(part in ("..", ".") for part in pure.parts):
            raise WorkspaceError("path must be relative and stay inside the workspace")
        if any(part.startswith(".") for part in pure.parts):
            raise WorkspaceError("hidden files and folders are not allowed")
        full = (self.root / pure).resolve()
        if not full.is_relative_to(self.root):
            raise WorkspaceError("path escapes the workspace")
        return pure.as_posix()

    def full_path(self, rel: str) -> Path:
        return self.root / self.normalize(rel)

    def exists(self, rel: str) -> bool:
        try:
            return self.full_path(rel).is_file()
        except WorkspaceError:
            return False

    def write(self, rel: str, content: str) -> tuple[str, bool]:
        """Write a whole file. Returns (canonical path, created)."""
        rel = self.normalize(rel)
        if not content:
            raise WorkspaceError("file content (text) is empty")
        if len(content) > self.limits.file_chars:
            raise WorkspaceError(
                f"file too large: {len(content)} > {self.limits.file_chars} characters; "
                "split it into several files")
        path = self.root / rel
        created = not path.exists()
        if created and len(self.files()) >= self.limits.max_files:
            raise WorkspaceError(f"file limit ({self.limits.max_files}) reached")
        if path.exists() and not path.is_file():
            raise WorkspaceError(f"{rel} is a folder")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return rel, created

    def append(self, rel: str, content: str) -> tuple[str, bool, int]:
        """Add text to the end of a file (created if missing).
        Returns (canonical path, created, total length)."""
        rel = self.normalize(rel)
        if not content:
            raise WorkspaceError("text to append is empty")
        path = self.root / rel
        if path.exists() and not path.is_file():
            raise WorkspaceError(f"{rel} is a folder")
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        total = len(existing) + len(content)
        if total > self.limits.file_chars:
            raise WorkspaceError(
                f"file would be too large: {total} > {self.limits.file_chars} characters; "
                "split it into several files")
        created = not path.exists()
        if created and len(self.files()) >= self.limits.max_files:
            raise WorkspaceError(f"file limit ({self.limits.max_files}) reached")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(content)
        return rel, created, total

    def edit(self, rel: str, old: str, new: str) -> tuple[str, int]:
        """Replace one exact fragment of a file. Returns (canonical path, new length)."""
        rel = self.normalize(rel)
        path = self.root / rel
        if not path.is_file():
            raise WorkspaceError(f"no such file: {rel}")
        if not old:
            raise WorkspaceError("old_text is empty: copy the exact fragment to replace")
        content = path.read_text(encoding="utf-8")
        count = content.count(old)
        if count == 0:
            raise WorkspaceError(f"old_text not found in {rel}; copy it exactly from the file "
                                 "(use read_file to see the current content)")
        if count > 1:
            raise WorkspaceError(f"old_text occurs {count} times in {rel}; include more "
                                 "surrounding lines so it matches exactly once")
        updated = content.replace(old, new, 1)
        if len(updated) > self.limits.file_chars:
            raise WorkspaceError(f"file would be too large: {len(updated)} > "
                                 f"{self.limits.file_chars} characters")
        path.write_text(updated, encoding="utf-8")
        return rel, len(updated)

    def read(self, rel: str) -> str:
        rel = self.normalize(rel)
        path = self.root / rel
        if not path.is_file():
            raise WorkspaceError(f"no such file: {rel}")
        return path.read_text(encoding="utf-8", errors="replace")

    def files(self) -> list[str]:
        return sorted(p.relative_to(self.root).as_posix()
                      for p in self.root.rglob("*") if p.is_file())
