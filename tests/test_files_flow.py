"""Agents working with files: write, read, complete with a verified deliverable."""
from conftest import apply, needs_browser, needs_node, run
from test_verify import GOOD_GAME


def test_write_file_reports_check_and_logs_content(make_swarm):
    swarm, _ = make_swarm()
    fb = apply(swarm, "agent_1", action="write_file", path="notes.md", text="# Plan")
    assert fb.startswith("OK: write_file — created notes.md")
    fb = apply(swarm, "agent_2", action="write_file", path="notes.md", text="# Plan v2")
    assert "overwrote notes.md" in fb
    written = [e for e in swarm.event.read() if e["event"] == "file_written"]
    assert [e["content"] for e in written] == ["# Plan", "# Plan v2"]   # full history in log
    assert swarm.snapshot()["files"]["notes.md"]["last_writer"] == "agent_2"


def test_write_file_rejections(make_swarm):
    swarm, _ = make_swarm()
    assert "REJECTED" in apply(swarm, "agent_1", action="write_file", path="../x", text="x")
    assert "empty" in apply(swarm, "agent_1", action="write_file", path="a.txt", text="")
    big = "x" * (swarm.limits.file_chars + 1)
    assert "too large" in apply(swarm, "agent_1", action="write_file", path="a.txt", text=big)


def test_read_file_content_arrives_next_round(make_swarm):
    def policy(agent, state):
        if agent == "agent_1" and not state["files"]:
            return {"action": "write_file", "path": "data.txt", "text": "hello swarm"}
        if agent == "agent_2" and state["files"] and "opened_file" not in state:
            return {"action": "read_file", "path": "data.txt"}
        return {"action": "idle"}

    swarm, client = make_swarm(policy, rounds=4)
    run(swarm)
    states = [c["state"] for c in client.for_agent("agent_2")]
    opened = [s for s in states if "opened_file" in s]
    assert len(opened) == 1                                     # shown exactly once
    assert opened[0]["opened_file"] == {"path": "data.txt", "chars": 11, "content": "hello swarm"}
    assert "shown in opened_file" in opened[0]["last_action_result"]


def test_read_file_is_capped(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="write_file", path="big.txt", text="y" * 20_000)
    apply(swarm, "agent_2", action="read_file", path="big.txt")
    opened = swarm.opened["agent_2"]
    assert opened["chars"] == 20_000 and opened["content"].endswith("[truncated]")
    assert "no such file" in apply(swarm, "agent_2", action="read_file", path="nope.txt")


def test_long_summary_redirected_to_file(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="claim", task_id="root")
    fb = apply(swarm, "agent_1", action="complete", task_id="root", text="z" * 5000)
    assert "write_file" in fb and swarm.tasks["root"]["status"] == "claimed"


def test_complete_requires_existing_file(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="claim", task_id="root")
    fb = apply(swarm, "agent_1", action="complete", task_id="root", text="done", path="game.html")
    assert "no such file" in fb


@needs_node
def test_complete_blocked_by_broken_file_then_fixed(make_swarm):
    swarm, _ = make_swarm(review=False)
    apply(swarm, "agent_1", action="claim", task_id="root")
    broken = GOOD_GAME.replace("score++;", "score++ +;")
    fb = apply(swarm, "agent_1", action="write_file", path="index.html", text=broken)
    assert "OK" in fb and "FAILED" in fb                       # write is allowed, check reported
    fb = apply(swarm, "agent_1", action="complete", task_id="root", text="game", path="index.html")
    assert fb.startswith("REJECTED") and "failed verification" in fb
    assert swarm.tasks["root"]["status"] == "claimed"
    apply(swarm, "agent_1", action="write_file", path="index.html", text=GOOD_GAME)
    fb = apply(swarm, "agent_1", action="complete", task_id="root", text="game", path="index.html")
    assert fb.startswith("OK") and swarm.tasks["root"]["file"] == "index.html"


def _game_policy():
    """A scripted swarm that builds a game: split, write, review, assemble."""
    def policy(agent, state):
        tasks, files = state["tasks"], state["files"]
        subs = {t["title"]: k for k, t in tasks.items() if k != "root"}
        if agent == "agent_1":
            if tasks["root"]["owner"] is None:
                return {"action": "claim", "task_id": "root"}
            if not subs:
                return {"action": "announce", "text": "Write index.html"}
            if tasks[subs["Write index.html"]]["status"] != "completed":
                return {"action": "idle"}
            return {"action": "complete", "task_id": "root", "path": "index.html",
                    "text": "Clicker game in index.html"}
        if agent == "agent_2" and subs:
            tid = subs["Write index.html"]
            if tasks[tid]["status"] == "open":
                return {"action": "claim", "task_id": tid}
            if tasks[tid]["status"] == "claimed" and "index.html" not in files:
                return {"action": "write_file", "path": "index.html",
                        "text": GOOD_GAME.replace("score++;", "score++ +;")}   # first try: bug
            if tasks[tid]["status"] == "claimed" and "FAILED" in state["last_action_result"]:
                return {"action": "write_file", "path": "index.html", "text": GOOD_GAME}
            if tasks[tid]["status"] == "claimed":
                return {"action": "complete", "task_id": tid, "path": "index.html",
                        "text": "canvas clicker with score"}
        return {"action": "idle"}
    return policy


@needs_node
def test_end_to_end_game_static(make_swarm):
    swarm, _ = make_swarm(_game_policy(), rounds=12, review=False)
    summary = run(swarm)
    assert summary["completed"] and summary["deliverable"] == "index.html"
    assert (swarm.workspace.root / "index.html").read_text() == GOOD_GAME
    writes = [e for e in swarm.event.read() if e["event"] == "file_written"]
    # the agent saw FAILED in its feedback right after writing, and fixed the file
    assert [w["ok"] for w in writes] == [False, True]


@needs_browser
def test_end_to_end_game_with_browser(make_swarm):
    swarm, _ = make_swarm(_game_policy(), rounds=12, verify="auto", review=False)
    summary = run(swarm)
    assert summary["completed"]
    checks = [e["check"] for e in swarm.event.read() if e["event"] == "file_written"]
    assert "headless browser" in checks[-1]
