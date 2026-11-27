"""Streaming replies, append_file, queue-free timing and near-duplicate task titles."""
import asyncio
import json
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from conftest import HAS_NODE, apply, needs_node, run
from test_verify import GOOD_GAME

from hivepuddle.models import Limits
from hivepuddle.swarm import Swarm
from hivepuddle.workspace import Workspace, WorkspaceError


# ---------- a tiny fake Ollama server that streams slowly ----------
def _ollama_server(pieces: list[str], pause: float, stall_after: int | None = None,
                   stall: float = 0.0):
    """Streams `pieces` as /api/chat NDJSON chunks, `pause` seconds apart.
    Optionally goes silent for `stall` seconds after chunk number `stall_after`."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for i, piece in enumerate(pieces):
                line = {"model": "fake", "created_at": "2026-10-28T00:00:00Z",
                        "message": {"role": "assistant", "content": piece}, "done": False}
                self.wfile.write((json.dumps(line) + "\n").encode())
                self.wfile.flush()
                time.sleep(stall if stall_after == i else pause)
            done = {"model": "fake", "created_at": "2026-10-28T00:00:00Z",
                    "message": {"role": "assistant", "content": ""}, "done": True,
                    "done_reason": "stop"}
            self.wfile.write((json.dumps(done) + "\n").encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _pieces(decision: dict, n: int) -> list[str]:
    text = json.dumps(decision)
    size = -(-len(text) // n)
    return [text[i:i + size] for i in range(0, len(text), size)]


def test_slow_but_steady_reply_is_not_cut_off(tmp_path, monkeypatch):
    """Total reply time (about 3 s) is far above the timeout (1 s), but tokens keep coming."""
    server = _ollama_server(_pieces({"action": "claim", "task_id": "root"}, 6), pause=0.5)
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.server_address[1]}")
    swarm = Swarm("fake", "GOAL", run_dir=tmp_path / "run", agents=1, rounds=1,
                  verify="off", echo=False, timeout=1)
    run(swarm)
    server.shutdown()
    events = swarm.event.read()
    reply = next(e for e in events if e["event"] == "model_reply")
    assert reply["seconds"] >= 2
    assert not any(e["event"] == "model_error" for e in events)
    assert swarm.tasks["root"]["owner"] == "agent_1"


def test_silence_mid_stream_times_out(tmp_path, monkeypatch):
    server = _ollama_server(_pieces({"action": "idle"}, 3), pause=0.1, stall_after=0, stall=3)
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.server_address[1]}")
    swarm = Swarm("fake", "GOAL", run_dir=tmp_path / "run", agents=1, rounds=1,
                  verify="off", echo=False, timeout=1)
    run(swarm)
    server.shutdown()
    error = next(e for e in swarm.event.read() if e["event"] == "model_error")
    assert "Timeout" in error["error_type"]
    assert swarm.feedback["agent_1"].startswith("FAILED: timeout")


def test_stream_is_requested_and_joined(make_swarm):
    swarm, client = make_swarm(lambda a, s: ['{"action": "cl', 'aim", "task_', 'id": "root"}'],
                               agents=1, rounds=1)
    run(swarm)
    assert client.calls[0]["stream"] is True
    assert swarm.tasks["root"]["owner"] == "agent_1"


def test_error_in_the_middle_of_a_stream(make_swarm):
    replies = iter([['{"action": "id', httpx.ReadTimeout("")], {"action": "idle"}])
    swarm, client = make_swarm(lambda a, s: next(replies), agents=1, rounds=2)
    run(swarm)
    assert client.calls[1]["state"]["last_action_result"].startswith("FAILED: timeout")


# ---------- timing excludes the queue ----------
class _SlowClient:
    """Every reply takes `delay` seconds of actual generation."""

    def __init__(self, delay):
        self.delay = delay

    async def chat(self, **kwargs):
        async def stream():
            await asyncio.sleep(self.delay)
            yield types.SimpleNamespace(message=types.SimpleNamespace(content='{"action": "idle"}'))
        return stream()


def test_reported_seconds_exclude_waiting_in_queue(tmp_path):
    swarm = Swarm("fake", "GOAL", run_dir=tmp_path / "run", agents=3, rounds=1,
                  verify="off", echo=False, client=_SlowClient(1.2), concurrency=1)
    run(swarm)
    seconds = [e["seconds"] for e in swarm.event.read() if e["event"] == "model_reply"]
    assert seconds == [1, 1, 1]          # with the queue counted it would be 1, 2, 4


# ---------- append_file ----------
@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "ws", Limits(max_files=2, file_chars=20))


def test_workspace_append(ws):
    assert ws.append("a.txt", "12345") == ("a.txt", True, 5)
    assert ws.append("a.txt", "678") == ("a.txt", False, 8)
    assert ws.read("a.txt") == "12345678"
    with pytest.raises(WorkspaceError, match="too large"):
        ws.append("a.txt", "x" * 13)
    assert ws.read("a.txt") == "12345678"                      # unchanged after refusal
    with pytest.raises(WorkspaceError, match="empty"):
        ws.append("a.txt", "")
    with pytest.raises(WorkspaceError):
        ws.append("../x.txt", "x")
    ws.append("b.txt", "x")
    with pytest.raises(WorkspaceError, match="file limit"):
        ws.append("c.txt", "x")


@needs_node
def test_append_reports_partial_file_then_passes(make_swarm):
    swarm, _ = make_swarm()
    head, tail = GOOD_GAME[:400], GOOD_GAME[400:]
    fb = apply(swarm, "agent_1", action="write_file", path="index.html", text=head)
    assert "FAILED" in fb                                      # unfinished script
    fb = apply(swarm, "agent_1", action="append_file", path="index.html", text=tail)
    assert fb.startswith("OK: append_file") and f"now {len(GOOD_GAME)} chars" in fb
    assert "check: passed" in fb
    assert swarm.workspace.read("index.html") == GOOD_GAME
    appended = next(e for e in swarm.event.read() if e["event"] == "file_appended")
    assert appended["content"] == tail and appended["total_chars"] == len(GOOD_GAME)


def test_append_partial_note(make_swarm):
    swarm, _ = make_swarm()
    fb = apply(swarm, "agent_1", action="append_file", path="d.json", text='{"a": ')
    assert "unfinished file often fails" in fb


def test_end_to_end_game_written_in_three_parts(make_swarm):
    """The slow-machine strategy: claim, write part 1, append parts 2 and 3, complete."""
    third = len(GOOD_GAME) // 3
    parts = [GOOD_GAME[:third], GOOD_GAME[third:2 * third], GOOD_GAME[2 * third:]]

    def policy(agent, state):
        if agent != "agent_1":
            return {"action": "idle"}
        if not state["your_tasks"]:
            return {"action": "claim", "task_id": "root"}
        size = state["files"].get("index.html", {}).get("chars", 0)
        if size == 0:
            return {"action": "write_file", "path": "index.html", "text": parts[0]}
        if size == len(parts[0]):
            return {"action": "append_file", "path": "index.html", "text": parts[1]}
        if size == len(parts[0]) + len(parts[1]):
            return {"action": "append_file", "path": "index.html", "text": parts[2]}
        return {"action": "complete", "task_id": "root", "text": "game", "path": "index.html"}

    swarm, _ = make_swarm(policy, rounds=8, review=False)
    summary = run(swarm)
    assert summary["completed"] and summary["deliverable"] == "index.html"
    assert swarm.workspace.read("index.html") == GOOD_GAME
    if HAS_NODE:
        last = [e for e in swarm.event.read() if e["event"] == "file_appended"][-1]
        assert last["ok"] is True


# ---------- near-duplicate tasks ----------
def test_near_duplicate_from_the_real_run_is_rejected(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="announce",
          text="Create the main structure of the Snake game, including the HTML, CSS, "
               "and JavaScript setup.")
    first = next(k for k in swarm.tasks if k != "root")
    fb = apply(swarm, "agent_2", action="announce",
               text="Create the game structure and basic HTML/CSS layout for the Snake game.")
    assert fb.startswith("REJECTED") and f"very similar to {first}" in fb
    assert len(swarm.tasks) == 2
    event = [e for e in swarm.event.read() if e["event"] == "rejected_duplicate"][-1]
    assert event["similar_to"] == first


@pytest.mark.parametrize("a, b", [
    ("Implement snake movement", "Implement snake collision"),
    ("Create the main structure of the Snake game", "Create the game loop and snake movement logic"),
    ("Write the README", "Write unit tests"),
])
def test_different_tasks_are_allowed(make_swarm, a, b):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="announce", text=a)
    assert apply(swarm, "agent_2", action="announce", text=b).startswith("OK")


def test_completed_tasks_do_not_block_similar_titles(make_swarm):
    swarm, _ = make_swarm(review=False)
    apply(swarm, "agent_1", action="announce", text="Build the snake game HTML layout and styles")
    tid = next(k for k in swarm.tasks if k != "root")
    apply(swarm, "agent_1", action="claim", task_id=tid)
    apply(swarm, "agent_1", action="complete", task_id=tid, text="done")
    fb = apply(swarm, "agent_2", action="announce", text="Build the snake game HTML layout and style")
    assert fb.startswith("OK")
