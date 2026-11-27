"""Executable tests, independent variants and hidden summaries (ideas from AgentCoder,
Large Language Monkeys and the 29 Oct runs)."""
import asyncio

import pytest
from conftest import apply, needs_browser, run

from hivepuddle import verify
from hivepuddle.cli import main
from hivepuddle.verify import Verifier
from hivepuddle.workspace import Workspace

# A tiny "game": after Start a square moves across the canvas.
GOOD_PAGE = """<!doctype html><html><body>
<p id="status">Press Start</p><button>Start</button><canvas width="60" height="20"></canvas>
<script>
let x = 0, timer = null;
const ctx = document.querySelector('canvas').getContext('2d');
document.querySelector('button').addEventListener('click', () => {
  if (timer) return;
  document.getElementById('status').textContent = 'Playing';
  timer = setInterval(() => { x = (x + 4) % 60; ctx.clearRect(0, 0, 60, 20); ctx.fillRect(x, 5, 5, 5); }, 40);
});
</script></body></html>"""

# The bug from the real run: the game is over right after Start.
BUGGY_PAGE = GOOD_PAGE.replace("document.getElementById('status').textContent = 'Playing';",
                               "document.getElementById('status').textContent = 'Game Over'; return;")

# A black-box test written from the goal only: it knows a Start button and a canvas exist.
SNAKE_TEST = """// page: index.html
await clickText('Start');
const before = canvasSnapshot();
await wait(300);
assert(canvasSnapshot() !== before, 'the canvas should keep changing after Start');
assert(!bodyText().includes('Game Over'), 'the game must not end right after Start');
"""


def run_one(tmp_path, files, test, page="index.html"):
    ws = Workspace(tmp_path / "ws")
    for path, content in files.items():
        ws.write(path, content)
    verifier = Verifier(ws)

    async def go():
        try:
            return await verifier.run_test(test, page)
        finally:
            await verifier.close()

    return asyncio.run(go())


# ---------- the test harness ----------
@needs_browser
def test_black_box_test_passes_and_fails(tmp_path):
    good = run_one(tmp_path / "a", {"index.html": GOOD_PAGE, "tests/t.test.js": SNAKE_TEST},
                   "tests/t.test.js")
    assert good.ok and good.passed == good.total == 2
    bad = run_one(tmp_path / "b", {"index.html": BUGGY_PAGE, "tests/t.test.js": SNAKE_TEST},
                  "tests/t.test.js")
    assert not bad.ok and bad.passed == 0
    assert "keep changing" in bad.summary() and "must not end" in bad.summary()


@needs_browser
def test_keys_dialogs_and_errors(tmp_path):
    page = """<!doctype html><body><p id="n">0</p><script>
    let n = 0; document.addEventListener('keydown', e => {
      if (e.keyCode === 38 && e.key === 'ArrowUp') { n++; document.getElementById('n').textContent = n; }
      if (n === 2) alert('two'); });</script></body>"""
    test = ("await press('ArrowUp'); await press('ArrowUp');\n"
            "assert(text('#n') === '2', 'two key presses');\n"
            "assert(dialogs().includes('two'), 'alert recorded, page not blocked');\n"
            "await clickText('Pause');")
    report = run_one(tmp_path, {"index.html": page, "tests/k.test.js": test}, "tests/k.test.js")
    assert report.passed == 2
    assert report.failures == ['test stopped with an error: clickText: no button labelled "Pause"']


@needs_browser
def test_test_without_asserts_and_missing_page(tmp_path):
    files = {"index.html": GOOD_PAGE, "tests/t.test.js": "await wait(10);"}
    assert "no assert" in run_one(tmp_path / "a", files, "tests/t.test.js").summary()
    missing = run_one(tmp_path / "b", files, "tests/t.test.js", page="v2/index.html")
    assert missing.skipped and "does not exist yet" in missing.summary()


@needs_browser
def test_hanging_test_times_out(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "TEST_TIMEOUT_MS", 800)
    files = {"index.html": GOOD_PAGE, "tests/t.test.js": "await wait(60000); assert(true);"}
    report = run_one(tmp_path, files, "tests/t.test.js")
    assert report.failures == ["test did not finish within 0 s"] or "did not finish" in report.summary()


def test_without_browser_tests_are_skipped(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.write("index.html", GOOD_PAGE)
    ws.write("tests/t.test.js", SNAKE_TEST)
    report = asyncio.run(Verifier(ws, mode="off").run_test("tests/t.test.js", "index.html"))
    assert report.skipped and report.ok is False


def test_test_file_syntax_is_checked(tmp_path):
    from conftest import HAS_NODE
    from test_verify import check
    ok = check(tmp_path / "a", {"tests/t.test.js": SNAKE_TEST}, "tests/t.test.js")
    assert ok.ok                                     # top-level await is fine in a test body
    if HAS_NODE:
        bad = check(tmp_path / "b", {"tests/t.test.js": "assert(1 === , 'x');"}, "tests/t.test.js")
        assert not bad.ok and "test syntax" in bad.checks


def test_test_page_header():
    assert verify.test_page("// page: game/main.html\nassert(1)") == "game/main.html"
    assert verify.test_page("assert(1)") == "index.html"


# ---------- tasks and independence ----------
def test_tests_and_variant_tasks_are_created(make_swarm):
    swarm, _ = make_swarm(tests=True, variants=2, agents=3, max_agents=5)
    assert swarm.tasks["tests"]["kind"] == "tests" and swarm.tasks["tests"]["parent"] == "root"
    assert swarm.tasks["variant_2"]["dir"] == "v2" and swarm.tasks["variant_1"]["kind"] == "variant"
    assert set(swarm.children("root")) == {"tests", "variant_1", "variant_2"}


def test_test_writer_cannot_build_or_peek(make_swarm):
    swarm, _ = make_swarm(tests=True, agents=3)
    apply(swarm, "agent_1", action="write_file", path="index.html", text=GOOD_PAGE)
    apply(swarm, "agent_2", action="claim", task_id="tests")
    assert "not building" not in apply(swarm, "agent_2", action="claim", task_id="tests")
    assert "finish them before you build" in apply(swarm, "agent_2", action="claim", task_id="root")
    assert "may only read files in tests/" in apply(swarm, "agent_2", action="read_file",
                                                    path="index.html")
    apply(swarm, "agent_2", action="write_file", path="tests/a.test.js", text=SNAKE_TEST)
    assert apply(swarm, "agent_2", action="read_file", path="tests/a.test.js").startswith("OK")
    apply(swarm, "agent_1", action="claim", task_id="root")
    swarm.tasks["tests"].update(status="open", owner=None)
    assert "not building" in apply(swarm, "agent_1", action="claim", task_id="tests")


def test_variant_authors_work_alone(make_swarm):
    swarm, _ = make_swarm(variants=3, agents=3)
    apply(swarm, "agent_1", action="claim", task_id="variant_1")
    apply(swarm, "agent_2", action="claim", task_id="variant_2")
    assert "already own a variant" in apply(swarm, "agent_1", action="claim", task_id="variant_3")
    apply(swarm, "agent_2", action="write_file", path="v2/index.html", text=GOOD_PAGE)
    assert "do not read other variants" in apply(swarm, "agent_1", action="read_file",
                                                 path="v2/index.html")
    assert "write only inside v1/" in apply(swarm, "agent_1", action="write_file",
                                            path="v2/index.html", text="x")
    assert "write only inside v1/" in apply(swarm, "agent_1", action="edit_file",
                                            path="v2/index.html", old_text="Start", text="Go")
    assert apply(swarm, "agent_3", action="read_file", path="v2/index.html").startswith("OK")


def test_variant_hand_in_rules(make_swarm):
    swarm, _ = make_swarm(variants=2, agents=3)
    apply(swarm, "agent_1", action="claim", task_id="variant_1")
    apply(swarm, "agent_1", action="write_file", path="index.html", text=GOOD_PAGE)
    assert "inside v1/" in apply(swarm, "agent_1", action="complete", task_id="variant_1",
                                 text="done", path="index.html")
    apply(swarm, "agent_1", action="write_file", path="v1/index.html", text=GOOD_PAGE)
    fb = apply(swarm, "agent_1", action="complete", task_id="variant_1", text="v1", path="v1/index.html")
    assert fb.startswith("OK") and swarm.tasks["variant_1"]["status"] == "completed"   # no review


def test_summary_hidden_while_in_review(make_swarm):
    swarm, client = make_swarm(rounds=1)
    apply(swarm, "agent_1", action="claim", task_id="root")
    apply(swarm, "agent_1", action="write_file", path="index.html", text=GOOD_PAGE)
    apply(swarm, "agent_1", action="complete", task_id="root",
          text="All requirements met, fully tested", path="index.html")
    run(swarm)
    for call in client.calls:
        shown = call["state"]["tasks"]["root"]["result"]
        assert "fully tested" not in shown and "hidden until reviewed" in shown


# ---------- tests in the swarm ----------
def apply_steps(swarm, steps):
    """Apply several decisions in ONE event loop (a browser cannot hop between loops)."""
    from hivepuddle.models import Decision

    async def go():
        out = []
        try:
            for agent, decision in steps:
                await swarm.apply(agent, Decision(**decision))
                out.append(swarm.feedback[agent])
        finally:
            await swarm.verifier.close()
        return out

    return asyncio.run(go())


@needs_browser
def test_writing_a_page_runs_its_tests(make_swarm):
    swarm, _ = make_swarm(verify="auto")
    fb = apply_steps(swarm, [
        ("agent_2", {"action": "write_file", "path": "tests/game.test.js", "text": SNAKE_TEST}),
        ("agent_1", {"action": "write_file", "path": "index.html", "text": BUGGY_PAGE}),
        ("agent_1", {"action": "edit_file", "path": "index.html",
                     "old_text": "'Game Over'; return;", "text": "'Playing';"}),
    ])
    assert "not run (index.html does not exist yet)" in fb[0]
    assert "tests: tests/game.test.js on index.html: 0/2 asserts passed" in fb[1]
    assert "must not end right after Start" in fb[1]
    assert "2/2 asserts passed" in fb[2]
    assert swarm.snapshot()["files"]["index.html"]["tests"] == "2/2 asserts passed"
    assert any(e["event"] == "tests_run" for e in swarm.event.read())


@needs_browser
def test_approve_blocked_while_tests_fail(make_swarm):
    swarm, _ = make_swarm(verify="auto")
    swarm.workspace.write("tests/game.test.js", SNAKE_TEST)
    swarm.workspace.write("index.html", BUGGY_PAGE)
    swarm.tasks["root"].update(status="in_review", owner="agent_1", file="index.html", result="done")
    swarm.tasks["review_x"] = {**swarm._new_task("Review index.html", None, "review", "root"),
                               "status": "claimed", "owner": "agent_3"}
    rid = "review_x"
    fb = apply_steps(swarm, [("agent_3", {"action": "approve", "task_id": rid})])[0]
    assert fb.startswith("REJECTED") and "tests fail on index.html" in fb
    assert swarm.tasks["root"]["status"] == "in_review"


@needs_browser
def test_end_to_end_bug_caught_by_independent_tests(make_swarm):
    """agent_1 builds, agent_2 writes tests without seeing the code, agent_3 reviews.
    The bug is caught by running the tests, not by anyone reading the code."""
    def policy(agent, state):
        tasks, mine, files = state["tasks"], state["your_tasks"], state["files"]
        if agent == "agent_2":
            if tasks["tests"]["status"] == "open":
                return {"action": "claim", "task_id": "tests"}
            if "tests/game.test.js" not in files:
                return {"action": "write_file", "path": "tests/game.test.js", "text": SNAKE_TEST}
            if tasks["tests"]["status"] == "claimed":
                return {"action": "complete", "task_id": "tests", "text": "2 black-box checks",
                        "path": "tests/game.test.js"}
            return {"action": "idle"}
        if agent == "agent_1":
            if tasks["root"]["status"] == "open":
                return {"action": "claim", "task_id": "root"}
            if "index.html" not in files:
                return {"action": "write_file", "path": "index.html", "text": BUGGY_PAGE}
            if "tests: " in state["last_action_result"] and "0/2" in state["last_action_result"]:
                return {"action": "edit_file", "path": "index.html",
                        "old_text": "'Game Over'; return;", "text": "'Playing';"}
            if mine and mine[0]["status"] == "claimed" and tasks["tests"]["status"] == "completed":
                return {"action": "complete", "task_id": "root", "text": "game", "path": "index.html"}
            if "tests" in files.get("index.html", {}) and files["index.html"]["tests"].startswith("0/"):
                return {"action": "write_file", "path": "index.html", "text": BUGGY_PAGE.replace(
                    "'Game Over'; return;", "'Playing';")}
            return {"action": "idle"}
        reviews = [k for k, t in tasks.items() if t["kind"] == "review" and t["status"] != "completed"]
        if not reviews:
            return {"action": "idle"}
        if tasks[reviews[0]]["status"] == "open":
            return {"action": "claim", "task_id": reviews[0]}
        return {"action": "approve", "task_id": reviews[0], "text": "tests pass"}

    swarm, _ = make_swarm(policy, agents=3, rounds=12, tests=True, verify="auto")
    summary = run(swarm)
    events = swarm.event.read()
    runs = [e for e in events if e["event"] == "tests_run"]
    assert summary["completed"] and summary["deliverable"] == "index.html"
    assert any(r["passed"] == 0 for e in runs for r in e["results"])      # the bug was caught
    assert any(r["passed"] == 2 for e in runs for r in e["results"])      # and then fixed
    assert not any(e["event"] == "file_read" and e["agent"] == "agent_2" and
                   e["path"] == "index.html" for e in events)


@needs_browser
def test_end_to_end_variants_best_one_wins(make_swarm):
    def policy(agent, state):
        tasks, files = state["tasks"], state["files"]
        if agent == "agent_3":                    # writes tests, later hands in root
            if tasks["tests"]["status"] == "open":
                return {"action": "claim", "task_id": "tests"}
            if "tests/game.test.js" not in files:
                return {"action": "write_file", "path": "tests/game.test.js", "text": SNAKE_TEST}
            if tasks["tests"]["status"] == "claimed":
                return {"action": "complete", "task_id": "tests", "text": "tests",
                        "path": "tests/game.test.js"}
            if tasks["root"]["status"] == "open":
                return {"action": "claim", "task_id": "root"}
            if tasks["root"]["status"] == "claimed" and all(
                    tasks[v]["status"] == "completed" for v in ("variant_1", "variant_2")):
                best = max(("v1/index.html", "v2/index.html"),
                           key=lambda p: int(files[p].get("tests", "0/").split("/")[0]))
                return {"action": "complete", "task_id": "root", "text": "best variant", "path": best}
            return {"action": "idle"}
        variant = {"agent_1": ("variant_1", "v1", BUGGY_PAGE), "agent_2": ("variant_2", "v2", GOOD_PAGE)}
        if agent in variant:
            tid, folder, page = variant[agent]
            if tasks[tid]["status"] == "open":
                return {"action": "claim", "task_id": tid}
            if f"{folder}/index.html" not in files:
                return {"action": "write_file", "path": f"{folder}/index.html", "text": page}
            if tasks[tid]["status"] == "claimed":
                return {"action": "complete", "task_id": tid, "text": "mine",
                        "path": f"{folder}/index.html"}
        reviews = [k for k, t in tasks.items() if t["kind"] == "review" and t["status"] != "completed"]
        if agent == "agent_4" and reviews:
            if tasks[reviews[0]]["status"] == "open":
                return {"action": "claim", "task_id": reviews[0]}
            return {"action": "approve", "task_id": reviews[0]}
        return {"action": "idle"}

    swarm, _ = make_swarm(policy, agents=4, max_agents=5, rounds=12, tests=True, variants=2,
                          verify="auto")
    summary = run(swarm)
    assert summary["completed"] and summary["deliverable"] == "v2/index.html"
    meta = swarm.snapshot()["files"]
    assert meta["v1/index.html"]["tests"].startswith("0/2")
    assert meta["v2/index.html"]["tests"].startswith("2/2")


# ---------- CLI ----------
def test_cli_tests_and_variants(tmp_path, monkeypatch):
    from test_reliability import _Capture
    monkeypatch.setattr("hivepuddle.cli.Swarm", _Capture)
    main(["--goal", "x", "--tests", "--variants", "2", "--out", str(tmp_path)])
    assert _Capture.last["tests"] is True and _Capture.last["variants"] == 2
    for bad in (["--variants", "6", "--max-agents", "12"], ["--variants", "5", "--max-agents", "5"]):
        with pytest.raises(SystemExit):
            main(["--goal", "x", "--out", str(tmp_path)] + bad)
