"""Helping agents fix their own files: edit_file, placeholders, showing failed files."""
import asyncio

import pytest
from conftest import apply, needs_node, run
from test_verify import GOOD_GAME, check

from hivepuddle.models import Limits
from hivepuddle.verify import Verifier, find_placeholder
from hivepuddle.workspace import Workspace, WorkspaceError

# The exact line from the real run: a syntax error caused by a literal "\n" in the code.
BROKEN_LINE = "for (const key in keys) {\\n"
BROKEN_GAME = GOOD_GAME.replace("draw();\n</script>", "draw();\n" + BROKEN_LINE + "}\n</script>")


# ---------- workspace.edit ----------
@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "ws", Limits(file_chars=60))


def test_edit_replaces_exactly_one_fragment(ws):
    ws.write("a.js", "let a = 1;\nlet b = 2;\n")
    assert ws.edit("a.js", "let b = 2;", "let b = 3;") == ("a.js", 22)
    assert ws.read("a.js") == "let a = 1;\nlet b = 3;\n"
    ws.edit("a.js", "\nlet b = 3;", "")                         # deleting is allowed
    assert ws.read("a.js") == "let a = 1;\n"


@pytest.mark.parametrize("old, message", [
    ("", "old_text is empty"),
    ("let z", "not found"),
    ("let", "occurs 2 times"),
])
def test_edit_errors(ws, old, message):
    ws.write("a.js", "let a = 1;\nlet b = 2;\n")
    with pytest.raises(WorkspaceError, match=message):
        ws.edit("a.js", old, "x")
    assert ws.read("a.js") == "let a = 1;\nlet b = 2;\n"


def test_edit_limits(ws):
    with pytest.raises(WorkspaceError, match="no such file"):
        ws.edit("nope.js", "a", "b")
    ws.write("a.js", "x = 1")
    with pytest.raises(WorkspaceError, match="too large"):
        ws.edit("a.js", "1", "1" * 100)


# ---------- placeholders and HTML structure ----------
@pytest.mark.parametrize("text", [
    "/* ... full HTML content ... */",                          # from the real run
    "<body>\n<!-- ... -->\n</body>",
    "function f() {\n  // ...\n}",
    "// rest of the code",
    "<script>\n// ... remaining game logic here\n</script>",
    "Same as before, omitted for brevity.",
])
def test_placeholders_are_found(text):
    assert find_placeholder(text) is not None


@pytest.mark.parametrize("text", [
    GOOD_GAME,
    "<p>Loading...</p>",
    "const msg = 'Wait...'; // short pause",
    "for (let i = 0; i < n; i++) { total += i; }",
    "Use arrow keys... or WASD to move.",
])
def test_normal_text_is_not_a_placeholder(text):
    assert find_placeholder(text) is None


def test_placeholder_file_fails_check(tmp_path):
    result = check(tmp_path, {"index.html": "/* ... full HTML content ... */"}, "index.html")
    assert not result.ok and "placeholder" in result.summary()


def test_html_without_document_structure_fails(tmp_path):
    result = check(tmp_path, {"index.html": "Snake game coming soon"}, "index.html")
    assert not result.ok and "not an HTML document" in result.summary()


@needs_node
def test_node_error_label_hides_resolved_path(tmp_path):
    """macOS reports /private/var/... for files under /var/...; the label must stay clean."""
    real = tmp_path / "real"
    real.mkdir()
    (real / "x.js").write_text("let a = ;")
    link = tmp_path / "link"
    link.symlink_to(real)
    verifier = Verifier(Workspace(tmp_path / "ws"))
    error = asyncio.run(verifier._node_check(link / "x.js", "index.html <script> #1"))
    assert error.startswith("index.html <script> #1:1") and str(real) not in error


# ---------- the agent sees its broken file and can fix it ----------
@needs_node
def test_failed_write_shows_file_to_author(make_swarm):
    swarm, client = make_swarm(rounds=1)
    fb = apply(swarm, "agent_1", action="write_file", path="index.html", text=BROKEN_GAME)
    assert "FAILED" in fb and "shown to you in opened_file" in fb and "edit_file" in fb
    run(swarm)
    state = next(c["state"] for c in client.calls if c["agent"] == "agent_1")
    assert state["opened_file"]["content"] == BROKEN_GAME


def test_placeholder_write_is_flagged_and_shown(make_swarm):
    swarm, _ = make_swarm()
    big_game = GOOD_GAME.replace("</body>", "<p>" + "Eat the food. " * 80 + "</p></body>")
    apply(swarm, "agent_1", action="write_file", path="index.html", text=big_game)
    fb = apply(swarm, "agent_1", action="write_file", path="index.html",
               text="/* ... full HTML content ... */")
    assert "placeholder" in fb and "WARNING: the file shrank" in fb
    written = [e for e in swarm.event.read() if e["event"] == "file_written"]
    assert written[-1]["shrank_from"] == len(big_game)


def test_small_rewrite_has_no_shrink_warning(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="write_file", path="notes.md", text="a" * 500)
    assert "WARNING" not in apply(swarm, "agent_1", action="write_file", path="notes.md", text="b")


@needs_node
def test_edit_file_fixes_the_bug(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="write_file", path="index.html", text=BROKEN_GAME)
    fb = apply(swarm, "agent_1", action="edit_file", path="index.html",
               old_text=BROKEN_LINE + "}\n", text="")
    assert fb.startswith("OK: edit_file") and "check: passed" in fb
    assert swarm.workspace.read("index.html") == GOOD_GAME
    edited = next(e for e in swarm.event.read() if e["event"] == "file_edited")
    assert edited["ok"] is True and edited["old_text"] == BROKEN_LINE + "}\n"


def test_edit_file_rejections_are_explained(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="write_file", path="a.md", text="hello hello")
    assert "occurs 2 times" in apply(swarm, "agent_1", action="edit_file", path="a.md",
                                     old_text="hello", text="bye")
    assert "not found" in apply(swarm, "agent_1", action="edit_file", path="a.md",
                                old_text="xyz", text="bye")


@needs_node
def test_complete_with_failing_file_shows_it(make_swarm):
    swarm, client = make_swarm(rounds=1)
    apply(swarm, "agent_1", action="claim", task_id="root")
    apply(swarm, "agent_1", action="write_file", path="index.html", text=BROKEN_GAME)
    swarm.opened.clear()
    fb = apply(swarm, "agent_1", action="complete", task_id="root", text="done", path="index.html")
    assert fb.startswith("REJECTED") and "shown to you in opened_file" in fb
    run(swarm)
    state = next(c["state"] for c in client.calls if c["agent"] == "agent_1")
    assert state["opened_file"]["path"] == "index.html"


@needs_node
def test_real_run_replayed_with_fixes(make_swarm):
    """The run from 29 Oct, replayed: broken write, then (instead of a placeholder) a one-line
    fix with edit_file, then a text-only hand-in, which now still has to pass review."""
    def policy(agent, state):
        mine = state["your_tasks"]
        if agent == "agent_1":
            if not mine and state["tasks"]["root"]["status"] == "open":
                return {"action": "claim", "task_id": "root"}
            if not state["files"]:
                return {"action": "write_file", "path": "index.html", "text": BROKEN_GAME}
            opened = state.get("opened_file") or {}
            if BROKEN_LINE in opened.get("content", ""):
                return {"action": "edit_file", "path": "index.html",
                        "old_text": BROKEN_LINE + "}\n", "text": ""}
            if mine and mine[0]["status"] == "claimed":
                return {"action": "complete", "task_id": "root", "text": "All requirements met."}
            return {"action": "idle"}
        reviews = [k for k, t in state["tasks"].items()
                   if t["kind"] == "review" and t["status"] != "completed"]
        if not reviews:
            return {"action": "idle"}
        if state["tasks"][reviews[0]]["status"] == "open":
            return {"action": "claim", "task_id": reviews[0]}
        if state["tasks"][reviews[0]]["owner"] == agent:
            return {"action": "approve", "task_id": reviews[0]}
        return {"action": "idle"}

    swarm, _ = make_swarm(policy, rounds=10)
    summary = run(swarm)
    kinds = [e["event"] for e in swarm.event.read()]
    assert summary["completed"]
    assert kinds.index("file_edited") < kinds.index("task_submitted") < kinds.index("review_approved")
    assert swarm.workspace.read("index.html") == GOOD_GAME
