"""Core swarm rules: context, feedback, anti-herding, task hierarchy, spawn purpose."""
from conftest import apply, run


def test_num_ctx_and_truncated_results(make_swarm):
    swarm, client = make_swarm(rounds=1)
    for i in range(19):
        swarm.tasks[f"task_{i}"] = {**swarm._new_task(f"T{i}" + "x" * 240, "root"),
                                    "status": "completed", "owner": "agent_1",
                                    "result": "R" * 4000}
    summary = run(swarm)
    assert all(c["options"]["num_ctx"] == 16384 for c in client.calls)
    shown = client.calls[0]["state"]["tasks"]["task_0"]["result"]
    assert shown.endswith("[truncated]") and len(shown) < 330
    assert len(summary["tasks"]["task_0"]["result"]) == 4000
    assert client.calls[0]["prompt_chars"] // 3 < 16384


def test_feedback_reaches_agent(make_swarm):
    def policy(agent, state):
        if agent == "agent_1":
            return {"action": "claim", "task_id": "nope"}
        return {"action": "claim", "task_id": "root"}

    swarm, client = make_swarm(policy, rounds=2)
    run(swarm)
    first, second = client.for_agent("agent_1")
    assert "first round" in first["state"]["last_action_result"]
    assert second["state"]["last_action_result"].startswith("REJECTED")
    assert "unknown task_id" in second["state"]["last_action_result"]
    assert client.for_agent("agent_2")[1]["state"]["last_action_result"].startswith("OK")


def test_per_agent_sampling(make_swarm):
    swarm, client = make_swarm(agents=4, rounds=1)
    run(swarm)
    options = [c["options"] for c in client.calls]
    assert len({o["temperature"] for o in options}) == 4
    assert len({o["seed"] for o in options}) == 4


def test_conflict_winner_varies_and_is_reproducible(make_swarm):
    claim_root = lambda a, s: {"action": "claim", "task_id": "root"}  # noqa: E731
    winners = set()
    for seed in range(30):
        swarm, _ = make_swarm(claim_root, agents=4, rounds=1, seed=seed)
        run(swarm)
        winners.add(swarm.tasks["root"]["owner"])
    assert winners == {"agent_1", "agent_2", "agent_3", "agent_4"}

    a, _ = make_swarm(claim_root, agents=4, rounds=1, seed=7)
    b, _ = make_swarm(claim_root, agents=4, rounds=1, seed=7)
    run(a)
    run(b)
    assert a.tasks["root"]["owner"] == b.tasks["root"]["owner"]
    losers = [fb for ag, fb in a.feedback.items() if ag != a.tasks["root"]["owner"]]
    assert all("claimed by" in fb for fb in losers)


def test_parent_blocked_until_children_done(make_swarm):
    swarm, _ = make_swarm(review=False)
    assert "unknown parent" in apply(swarm, "agent_1", action="announce", task_id="ghost", text="X")
    apply(swarm, "agent_1", action="announce", text="Level1")
    l1 = next(k for k in swarm.tasks if k != "root")
    assert swarm.tasks[l1]["parent"] == "root"
    apply(swarm, "agent_1", action="announce", task_id=l1, text="Level2")
    l2 = next(k for k in swarm.tasks if swarm.tasks[k]["parent"] == l1)

    apply(swarm, "agent_2", action="claim", task_id=l1)
    assert l2 in apply(swarm, "agent_2", action="complete", task_id=l1, text="r")
    apply(swarm, "agent_1", action="claim", task_id=l2)
    apply(swarm, "agent_1", action="complete", task_id=l2, text="r")
    assert apply(swarm, "agent_2", action="complete", task_id=l1, text="r").startswith("OK")
    assert "already completed" in apply(swarm, "agent_1", action="announce", task_id=l1, text="Late")
    assert "REJECTED" in apply(swarm, "agent_1", action="announce", text="")


def test_root_completion_ends_run_early(make_swarm):
    def policy(agent, state):
        tasks = state["tasks"]
        if agent == "agent_1":
            if tasks["root"]["owner"] is None:
                return {"action": "claim", "task_id": "root"}
            if len(tasks) == 1:
                return {"action": "announce", "text": "Sub A"}
            return {"action": "complete", "task_id": "root", "text": "synthesis"}
        subs = [k for k in tasks if k != "root"]
        if not subs:
            return {"action": "idle"}
        if tasks[subs[0]]["status"] == "open":
            return {"action": "claim", "task_id": subs[0]}
        return {"action": "complete", "task_id": subs[0], "text": "result A"}

    swarm, _ = make_swarm(policy, rounds=10, review=False)
    summary = run(swarm)
    events = swarm.event.read()
    assert summary["completed"]
    assert any(e["event"] == "complete_rejected" and "sub-tasks" in e["reason"] for e in events)
    assert sum(e["event"] == "round" for e in events) < 10


def test_spawned_agent_keeps_purpose(make_swarm):
    def policy(agent, state):
        if agent == "agent_1" and len(state["agents"]) == 1:
            return {"action": "spawn", "text": "critic: check results"}
        return {"action": "idle"}

    swarm, client = make_swarm(policy, agents=1, rounds=4)
    run(swarm)
    child = client.for_agent("agent_2")
    assert len(child) == 3
    assert "requested your creation" in child[0]["state"]["inbox"][0]
    assert child[2]["state"]["inbox"] == []
    assert all("critic: check results" in c["state"]["your_purpose"] for c in child)


def test_agent_limit(make_swarm):
    swarm, _ = make_swarm(lambda a, s: {"action": "spawn", "text": "more"},
                          agents=2, max_agents=3, rounds=3)
    run(swarm)
    assert len(swarm.agents) == 3


def test_long_message_is_cut_not_rejected(make_swarm):
    swarm, _ = make_swarm()
    fb = apply(swarm, "agent_1", action="send", target="agent_2", text="m" * 5000)
    assert fb.startswith("OK") and "cut to 2000" in fb
    assert len(swarm.mailboxes["agent_2"][0]) < 2100


def test_bad_model_output_becomes_idle(make_swarm):
    replies = iter([RuntimeError("boom"), "not json", '{"action":"fly"}', {"action": "idle"}])
    swarm, _ = make_swarm(lambda a, s: next(replies), agents=1, rounds=4)
    run(swarm)
    assert sum(e["event"] == "model_error" for e in swarm.event.read()) == 3


def test_long_text_does_not_break_validation(make_swarm):
    swarm, _ = make_swarm(lambda a, s: {"action": "announce", "text": "t" * 9000},
                          agents=1, rounds=1)
    run(swarm)
    events = swarm.event.read()
    assert not any(e["event"] == "model_error" for e in events)
    assert len(next(e for e in events if e["event"] == "task_announced")["title"]) == 250


def test_worst_case_prompt_fits_context(make_swarm):
    """Full task board + 40 files with long check reports + a big opened file."""
    swarm, client = make_swarm(rounds=1)
    for i in range(19):
        swarm.tasks[f"task_{i}"] = {**swarm._new_task("x" * 250, "root"),
                                    "status": "completed", "owner": "agent_1",
                                    "result": "R" * 4000, "file": f"dir_{i}/file_{i}.html",
                                    "review_notes": "n" * 2000}
    for i in range(40):
        path = f"some_folder/file_number_{i}.html"
        swarm.workspace.write(path, "y" * 100)
        swarm.file_meta[path] = {"last_writer": "agent_1", "check": "FAILED: " + "e" * 600}
    swarm.opened["agent_1"] = {"path": "big.txt", "chars": 50_000,
                               "content": "z" * swarm.limits.read_chars}
    run(swarm)
    worst = max(c["prompt_chars"] for c in client.calls)
    print(f"worst-case prompt: {worst} chars")
    assert worst / 3 < 16384 * 0.9   # ~3 chars per token for this JSON, 10% headroom
