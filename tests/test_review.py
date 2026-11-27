"""Peer review: work handed in with a file is done only when another agent approves it."""
import pytest
from conftest import apply, run
from test_reliability import _Capture  # noqa: F401  (fixture helper)
from test_verify import GOOD_GAME

from hivepuddle.cli import main

BUGGY_GAME = GOOD_GAME.replace("let score = 0, x = 50, y = 50;",
                               "let score = 0, x = 50, y = 50; // direction = {x: 0, y: 0}")


def _submit(swarm, author="agent_1", task="root", path="index.html", content=GOOD_GAME):
    apply(swarm, author, action="claim", task_id=task)
    apply(swarm, author, action="write_file", path=path, text=content)
    fb = apply(swarm, author, action="complete", task_id=task, text="the game", path=path)
    review_id = next(k for k, t in swarm.tasks.items()
                     if t["kind"] == "review" and t["review_of"] == task and t["status"] == "open")
    return fb, review_id


def test_complete_with_file_goes_to_review(make_swarm):
    swarm, _ = make_swarm()
    fb, review_id = _submit(swarm)
    assert fb.startswith("OK: complete") and f"submitted for review as {review_id}" in fb
    assert swarm.tasks["root"]["status"] == "in_review"
    review = swarm.tasks[review_id]
    assert review["status"] == "open" and "index.html" in review["title"]
    assert review["parent"] is None                       # not a child: root is not blocked twice
    events = [e["event"] for e in swarm.event.read()]
    assert "task_submitted" in events and "task_completed" not in events


def test_complete_without_file_is_reviewed_too(make_swarm):
    """The loophole from the real run: handing in only a summary must not skip review."""
    swarm, client = make_swarm(rounds=1)
    apply(swarm, "agent_1", action="claim", task_id="root")
    summary = "All requirements met. Tested on mobile. Code runs with no errors."
    fb = apply(swarm, "agent_1", action="complete", task_id="root", text=summary)
    assert "submitted for review" in fb and swarm.tasks["root"]["status"] == "in_review"
    review_id = next(k for k, t in swarm.tasks.items() if t["kind"] == "review")
    assert "Review the result from root" in swarm.tasks[review_id]["title"]
    apply(swarm, "agent_2", action="claim", task_id=review_id)
    run(swarm)
    reviewer = next(c["state"] for c in client.calls if c["agent"] == "agent_2")
    assert reviewer["opened_file"]["path"] == "(result of root)"
    assert reviewer["opened_file"]["content"] == summary
    assert "do not trust the author's summary" in reviewer["your_tasks"][0]["next_step"]
    apply(swarm, "agent_2", action="approve", task_id=review_id)
    assert swarm.tasks["root"]["status"] == "completed"


def test_author_cannot_review_own_work(make_swarm):
    swarm, _ = make_swarm()
    _, review_id = _submit(swarm)
    fb = apply(swarm, "agent_1", action="claim", task_id=review_id)
    assert fb.startswith("REJECTED") and "another agent must review" in fb


def test_reviewer_sees_file_and_next_step(make_swarm):
    swarm, client = make_swarm(rounds=1)
    _, review_id = _submit(swarm)
    fb = apply(swarm, "agent_2", action="claim", task_id=review_id)
    assert "shown in opened_file" in fb
    run(swarm)
    state = next(c["state"] for c in client.calls if c["agent"] == "agent_2")
    assert state["opened_file"]["path"] == "index.html"
    assert state["opened_file"]["content"] == GOOD_GAME
    step = state["your_tasks"][0]["next_step"]
    assert f"approve {review_id}" in step and f"reject {review_id}" in step
    author = next(c["state"] for c in client.calls if c["agent"] == "agent_1")
    assert author["your_tasks"][0]["status"] == "in_review"


def test_approve_completes_the_work_and_ends_the_run(make_swarm):
    def policy(agent, state):
        tasks = state["tasks"]
        if agent == "agent_1":
            if not state["your_tasks"] and tasks["root"]["status"] == "open":
                return {"action": "claim", "task_id": "root"}
            if not state["files"]:
                return {"action": "write_file", "path": "index.html", "text": GOOD_GAME}
            if tasks["root"]["status"] == "claimed":
                return {"action": "complete", "task_id": "root", "text": "game", "path": "index.html"}
            return {"action": "idle"}
        reviews = [k for k, t in tasks.items() if t["kind"] == "review"]
        if not reviews:
            return {"action": "idle"}
        if tasks[reviews[0]]["status"] == "open":
            return {"action": "claim", "task_id": reviews[0]}
        return {"action": "approve", "task_id": reviews[0], "text": "meets the goal"}

    swarm, _ = make_swarm(policy, rounds=10)
    summary = run(swarm)
    assert summary["completed"] and summary["deliverable"] == "index.html"
    events = swarm.event.read()
    approved = next(e for e in events if e["event"] == "review_approved")
    assert approved["agent"] == "agent_2" and approved["notes"] == "meets the goal"
    done = next(e for e in events if e["event"] == "task_completed" and e["task_id"] == "root")
    assert done["agent"] == "agent_1" and done["approved_by"] == "agent_2"


def test_reject_sends_work_back_with_notes(make_swarm):
    swarm, client = make_swarm(rounds=1)
    _, review_id = _submit(swarm)
    apply(swarm, "agent_2", action="claim", task_id=review_id)
    assert "concrete notes" in apply(swarm, "agent_2", action="reject", task_id=review_id, text="")
    fb = apply(swarm, "agent_2", action="reject", task_id=review_id,
               text="The game ends right after Start: the snake has no initial direction.")
    assert fb.startswith("OK: reject") and "back to agent_1" in fb
    root = swarm.tasks["root"]
    assert root["status"] == "claimed" and root["owner"] == "agent_1" and root["rejections"] == 1
    assert swarm.tasks[review_id]["status"] == "completed"
    run(swarm)
    author = next(c["state"] for c in client.calls if c["agent"] == "agent_1")
    assert "no initial direction" in author["inbox"][0]
    assert "no initial direction" in author["your_tasks"][0]["next_step"]
    assert "no initial direction" in author["tasks"]["root"]["review_notes"]


def test_resubmission_creates_a_new_review(make_swarm):
    swarm, _ = make_swarm()
    _, first = _submit(swarm)
    apply(swarm, "agent_2", action="claim", task_id=first)
    apply(swarm, "agent_2", action="reject", task_id=first, text="fix the start")
    fb = apply(swarm, "agent_1", action="complete", task_id="root", text="fixed", path="index.html")
    second = next(k for k, t in swarm.tasks.items() if t["kind"] == "review" and t["status"] == "open")
    assert second != first and f"submitted for review as {second}" in fb
    submitted = [e for e in swarm.event.read() if e["event"] == "task_submitted"]
    assert [e["attempt"] for e in submitted] == [1, 2]


def test_rejection_limit_then_accepted(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="claim", task_id="root")
    apply(swarm, "agent_1", action="write_file", path="index.html", text=GOOD_GAME)
    for _ in range(swarm.limits.max_rejections):
        apply(swarm, "agent_1", action="complete", task_id="root", text="game", path="index.html")
        rid = next(k for k, t in swarm.tasks.items() if t["kind"] == "review" and t["status"] == "open")
        apply(swarm, "agent_2", action="claim", task_id=rid)
        apply(swarm, "agent_2", action="reject", task_id=rid, text="not good enough")
    fb = apply(swarm, "agent_1", action="complete", task_id="root", text="game", path="index.html")
    assert "accepted without another review after 3 rejections" in fb
    assert swarm.tasks["root"]["status"] == "completed"


def test_review_misuse(make_swarm):
    swarm, _ = make_swarm()
    _, review_id = _submit(swarm)
    assert "claim" in apply(swarm, "agent_2", action="approve", task_id=review_id)   # not claimed
    assert "not a review task" in apply(swarm, "agent_2", action="approve", task_id="root")
    apply(swarm, "agent_2", action="claim", task_id=review_id)
    assert "use approve or reject" in apply(swarm, "agent_2", action="complete",
                                            task_id=review_id, text="ok")
    assert "cannot have sub-tasks" in apply(swarm, "agent_2", action="announce",
                                            task_id=review_id, text="x")
    assert "claim" in apply(swarm, "agent_3", action="approve", task_id=review_id)


def test_approve_refused_if_file_broke_meanwhile(make_swarm):
    swarm, _ = make_swarm()
    _, review_id = _submit(swarm, path="data.json", content='{"a": 1}')
    apply(swarm, "agent_2", action="claim", task_id=review_id)
    apply(swarm, "agent_3", action="write_file", path="data.json", text='{"a": ')
    fb = apply(swarm, "agent_2", action="approve", task_id=review_id)
    assert fb.startswith("REJECTED") and "no longer passes" in fb
    assert swarm.tasks["root"]["status"] == "in_review"


def test_parent_waits_for_child_in_review(make_swarm):
    swarm, _ = make_swarm()
    apply(swarm, "agent_1", action="claim", task_id="root")
    apply(swarm, "agent_1", action="announce", text="Write the game file")
    sub = next(k for k in swarm.tasks if k != "root")
    _submit(swarm, author="agent_2", task=sub)
    fb = apply(swarm, "agent_1", action="complete", task_id="root", text="done")
    assert fb.startswith("REJECTED") and sub in fb


def test_similarity_ignores_review_tasks(make_swarm):
    swarm, _ = make_swarm()
    _submit(swarm, author="agent_1", task="root")
    fb = apply(swarm, "agent_2", action="announce", text="Review index.html from root against the goal")
    assert fb.startswith("OK")


@pytest.mark.parametrize("kwargs", [{"review": False}, {"max_agents": 1, "agents": 1}])
def test_review_switched_off(make_swarm, kwargs):
    swarm, _ = make_swarm(**kwargs)
    apply(swarm, "agent_1", action="claim", task_id="root")
    apply(swarm, "agent_1", action="write_file", path="a.md", text="# done")
    apply(swarm, "agent_1", action="complete", task_id="root", text="done", path="a.md")
    assert swarm.tasks["root"]["status"] == "completed"
    assert not any(t["kind"] == "review" for t in swarm.tasks.values())


def test_snake_bug_found_and_fixed_by_review(make_swarm):
    """The scenario from the real run: a buggy game is handed in, a peer who was not
    assigned any role takes the review, rejects it with notes, the author fixes it."""
    fixed = {"done": False}

    def policy(agent, state):
        tasks, mine = state["tasks"], state["your_tasks"]
        if agent == "agent_1":
            if not mine and tasks["root"]["status"] == "open":
                return {"action": "claim", "task_id": "root"}
            if not state["files"]:
                return {"action": "write_file", "path": "index.html", "text": BUGGY_GAME}
            if not mine or mine[0]["status"] != "claimed":
                return {"action": "idle"}                     # waiting for the review
            if "initial direction" in mine[0]["next_step"] and not fixed["done"]:
                fixed["done"] = True                          # act on the reviewer's notes
                return {"action": "write_file", "path": "index.html", "text": GOOD_GAME}
            return {"action": "complete", "task_id": "root", "text": "game", "path": "index.html"}
        reviews = [k for k, t in tasks.items() if t["kind"] == "review" and t["status"] != "completed"]
        if not reviews:
            return {"action": "idle"}
        rid = reviews[0]
        if tasks[rid]["status"] == "open":
            return {"action": "claim", "task_id": rid}
        if tasks[rid]["owner"] != agent:
            return {"action": "idle"}
        content = (state.get("opened_file") or {}).get("content", "")
        if "direction = {x: 0, y: 0}" in content:
            return {"action": "reject", "task_id": rid,
                    "text": "The snake has no initial direction, so the game ends right after Start."}
        if content:
            return {"action": "approve", "task_id": rid, "text": "Start works now"}
        return {"action": "read_file", "path": "index.html"}

    swarm, _ = make_swarm(policy, rounds=20)
    summary = run(swarm)
    events = swarm.event.read()
    kinds = [e["event"] for e in events]
    assert summary["completed"]
    assert kinds.index("review_rejected") < kinds.index("review_approved")
    assert swarm.workspace.read("index.html") == GOOD_GAME
    reviewer = next(e for e in events if e["event"] == "review_rejected")["agent"]
    assert reviewer == "agent_2"                     # nobody was told to be the tester


def test_cli_no_review(tmp_path, monkeypatch):
    monkeypatch.setattr("hivepuddle.cli.Swarm", _Capture)
    main(["--goal", "x", "--out", str(tmp_path)])
    assert _Capture.last["review"] is True
    main(["--goal", "x", "--no-review", "--out", str(tmp_path)])
    assert _Capture.last["review"] is False
