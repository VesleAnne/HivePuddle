"""Model failures, timeouts, thinking mode, and agents that forget what they own."""
import asyncio
import socket
import threading

import httpx
import pytest
from conftest import apply, run

from hivepuddle.cli import main
from hivepuddle.swarm import DEFAULT_TIMEOUT, Swarm


# ---------- failures are explained to the agent ----------
def test_timeout_is_reported_to_agent(make_swarm):
    replies = iter([httpx.ReadTimeout(""), {"action": "idle"}])
    swarm, client = make_swarm(lambda a, s: next(replies), agents=1, rounds=2)
    run(swarm)
    error = next(e for e in swarm.event.read() if e["event"] == "model_error")
    assert error["error_type"] == "ReadTimeout"            # no more empty error lines
    feedback = client.calls[1]["state"]["last_action_result"]
    assert feedback.startswith("FAILED") and "timeout" in feedback and "append_file" in feedback


def test_invalid_reply_is_reported_to_agent(make_swarm):
    replies = iter(["not json", {"action": "idle"}])
    swarm, client = make_swarm(lambda a, s: next(replies), agents=1, rounds=2)
    run(swarm)
    assert "not a valid JSON decision" in client.calls[1]["state"]["last_action_result"]


def test_failure_note_is_shown_once(make_swarm):
    replies = iter([RuntimeError("boom"), {"action": "idle"}, {"action": "idle"}])
    swarm, client = make_swarm(lambda a, s: next(replies), agents=1, rounds=3)
    run(swarm)
    feedback = [c["state"]["last_action_result"] for c in client.calls]
    assert feedback[1].startswith("FAILED") and "RuntimeError" in feedback[1]
    assert feedback[2].startswith("OK: idle")


def _silent_server():
    """A TCP server that accepts connections and never answers, like an overloaded Ollama."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    held = []

    def accept():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            held.append(conn)

    threading.Thread(target=accept, daemon=True).start()
    return srv, held


def test_real_client_timeout(tmp_path, monkeypatch):
    srv, held = _silent_server()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{srv.getsockname()[1]}")
    swarm = Swarm("fake", "GOAL", run_dir=tmp_path / "run", agents=1, rounds=1,
                  verify="off", echo=False, timeout=1)
    run(swarm)
    srv.close()
    for conn in held:
        conn.close()
    error = next(e for e in swarm.event.read() if e["event"] == "model_error")
    assert "Timeout" in error["error_type"] and error["seconds"] >= 1
    assert "no output for 1 s" in swarm.feedback["agent_1"]


def test_default_timeout_reaches_http_client(tmp_path):
    swarm = Swarm("fake", "GOAL", run_dir=tmp_path / "run", echo=False)
    assert swarm.client._client.timeout.read == DEFAULT_TIMEOUT == 900


# ---------- thinking mode ----------
@pytest.mark.parametrize("think, expected", [(None, {}), (False, {"think": False})])
def test_think_flag(make_swarm, think, expected):
    swarm, client = make_swarm(agents=1, rounds=1, think=think)
    run(swarm)
    assert client.calls[0]["kwargs"] == expected


# ---------- agents that forget what they own ----------
def test_claiming_own_task_gets_clear_guidance(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="claim", task_id="root")
    fb = apply(swarm, "agent_1", action="claim", task_id="root")
    assert "you already own root" in fb and "write_file" in fb
    fb = apply(swarm, "agent_2", action="claim", task_id="root")
    assert "claimed by agent_1" in fb


def test_your_tasks_in_prompt(make_swarm):
    swarm, client = make_swarm(rounds=1)
    apply(swarm, "agent_1", action="claim", task_id="root")
    apply(swarm, "agent_1", action="announce", text="Sub")
    sub = next(k for k in swarm.tasks if k != "root")
    apply(swarm, "agent_2", action="claim", task_id=sub)
    run(swarm)
    states = {c["agent"]: c["state"] for c in client.calls}
    mine1 = states["agent_1"]["your_tasks"]
    assert [t["task_id"] for t in mine1] == ["root"]
    assert sub in mine1[0]["next_step"]                     # parent waits for its child
    mine2 = states["agent_2"]["your_tasks"]
    assert mine2[0]["task_id"] == sub and "write_file" in mine2[0]["next_step"]


def test_agent_following_guidance_finishes(make_swarm):
    """Replays the failed run: an agent that keeps re-claiming its task, but now reads
    the guidance and moves on to write_file and complete."""
    def policy(agent, state):
        if agent != "agent_1":
            return {"action": "idle"}
        mine = state["your_tasks"]
        if not mine:
            return {"action": "claim", "task_id": "root"}
        if "already own" not in state["last_action_result"] and not state["files"]:
            return {"action": "claim", "task_id": "root"}       # the old confused move
        if not state["files"]:
            return {"action": "write_file", "path": "notes.md", "text": "# Result"}
        return {"action": "complete", "task_id": "root", "text": "done", "path": "notes.md"}

    swarm, _ = make_swarm(policy, rounds=6, review=False)
    summary = run(swarm)
    assert summary["completed"] and summary["deliverable"] == "notes.md"


# ---------- CLI ----------
class _Capture:
    """Stands in for Swarm in CLI tests and records how it was built."""
    last = None

    def __init__(self, model, goal, **kwargs):
        _Capture.last = {"goal": goal, **kwargs}
        self.workspace = type("W", (), {"root": "ws"})()
        self.event = type("E", (), {"path": __import__("pathlib").Path("events.jsonl")})()

    async def run(self):
        return {"completed": False, "deliverable": None, "files": []}


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setattr("hivepuddle.cli.Swarm", _Capture)
    return _Capture


def test_goal_file_keeps_backticks_and_newlines(tmp_path, capture):
    goal = "Build Snake.\n\nDeliver a single `index.html` file.\n- Use Canvas"
    path = tmp_path / "goal.txt"
    path.write_text(goal + "\n", encoding="utf-8")
    main(["--goal-file", str(path), "--out", str(tmp_path)])
    assert capture.last["goal"] == goal


def test_timeout_and_think_options(tmp_path, capture):
    main(["--goal", "x", "--timeout", "0", "--no-think", "--out", str(tmp_path)])
    assert capture.last["timeout"] is None and capture.last["think"] is False
    main(["--goal", "x", "--out", str(tmp_path)])
    assert capture.last["timeout"] == 900 and capture.last["think"] is None


@pytest.mark.parametrize("args", [
    ["--goal", "x", "--goal-file", "g.txt"],
    ["--goal-file", "does-not-exist.txt"],
    ["--timeout", "-1"],
])
def test_bad_cli_options(args, tmp_path, monkeypatch, capture):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        main(args)


def test_empty_goal_file(tmp_path, capture):
    path = tmp_path / "goal.txt"
    path.write_text("  \n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--goal-file", str(path)])


def test_asyncio_timeout_is_recognised(make_swarm):
    replies = iter([asyncio.TimeoutError(), {"action": "idle"}])
    swarm, client = make_swarm(lambda a, s: next(replies), agents=1, rounds=2)
    run(swarm)
    assert "timeout" in client.calls[1]["state"]["last_action_result"]
