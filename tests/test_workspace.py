"""The workspace keeps every file inside its folder and within limits."""
import pytest

from hivepuddle.models import Limits
from hivepuddle.workspace import Workspace, WorkspaceError


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "ws", Limits(max_files=3, file_chars=100))


@pytest.mark.parametrize("bad", [
    "", "   ", "/etc/passwd", "../x.txt", "a/../../x", ".hidden", "a/.git/config",
    "C:\\x.txt", "with space.txt", "x" * 200,
])
def test_rejects_unsafe_paths(ws, bad):
    with pytest.raises(WorkspaceError):
        ws.write(bad, "content")


def test_write_read_and_nested_folders(ws):
    assert ws.write("src/game.js", "let a = 1;") == ("src/game.js", True)
    assert ws.write("src/game.js", "let a = 2;") == ("src/game.js", False)
    assert ws.read("src/game.js") == "let a = 2;"
    assert ws.files() == ["src/game.js"]
    assert (ws.root / "src" / "game.js").is_file()


def test_limits(ws):
    with pytest.raises(WorkspaceError, match="empty"):
        ws.write("a.txt", "")
    with pytest.raises(WorkspaceError, match="too large"):
        ws.write("a.txt", "x" * 101)
    for name in ("a.txt", "b.txt", "c.txt"):
        ws.write(name, "x")
    with pytest.raises(WorkspaceError, match="file limit"):
        ws.write("d.txt", "x")
    ws.write("a.txt", "overwrite is still fine")


def test_symlink_escape_is_blocked(ws, tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    (ws.root / "link.txt").symlink_to(outside)
    with pytest.raises(WorkspaceError, match="escapes"):
        ws.read("link.txt")


def test_dot_segments_are_normalized(ws):
    assert ws.normalize("./a/./b.txt") == "a/b.txt"


def test_read_missing(ws):
    with pytest.raises(WorkspaceError, match="no such file"):
        ws.read("nope.txt")
