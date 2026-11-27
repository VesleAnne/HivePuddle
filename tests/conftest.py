"""Shared test helpers: a fake Ollama client that returns scripted decisions."""
import asyncio
import json
import shutil
import types

import pytest

from hivepuddle.swarm import Swarm

HAS_NODE = shutil.which("node") is not None


def _has_browser() -> bool:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch().close()
        return True
    except Exception:
        return False


HAS_BROWSER = _has_browser()
needs_node = pytest.mark.skipif(not HAS_NODE, reason="Node.js not installed")
needs_browser = pytest.mark.skipif(not HAS_BROWSER, reason="Playwright Chromium not available")


class FakeClient:
    """Mimics ollama.AsyncClient.chat. `policy(agent, state)` returns a dict, a raw
    string, or an Exception to raise. Every call is recorded."""

    def __init__(self, policy):
        self.policy = policy
        self.calls: list[dict] = []

    async def chat(self, model, messages, format, options, **kwargs):
        state = json.loads(messages[1]["content"])
        self.calls.append({"agent": state["you"], "state": state, "options": options,
                           "kwargs": {k: v for k, v in kwargs.items() if k != "stream"},
                           "stream": kwargs.get("stream", False),
                           "prompt_chars": sum(len(m["content"]) for m in messages)})
        out = self.policy(state["you"], state)
        if isinstance(out, Exception):
            raise out
        # A list is streamed piece by piece; an Exception inside it is raised mid-stream.
        pieces = out if isinstance(out, list) else [out if isinstance(out, str) else json.dumps(out)]

        def chunk(text):
            return types.SimpleNamespace(message=types.SimpleNamespace(content=text))

        if not kwargs.get("stream"):
            return chunk("".join(p for p in pieces if isinstance(p, str)))

        async def stream():
            for piece in pieces:
                if isinstance(piece, Exception):
                    raise piece
                yield chunk(piece)

        return stream()

    def for_agent(self, agent: str) -> list[dict]:
        return [c for c in self.calls if c["agent"] == agent]


@pytest.fixture
def make_swarm(tmp_path):
    counter = {"n": 0}

    def factory(policy=lambda a, s: {"action": "idle"}, **kwargs):
        counter["n"] += 1
        client = FakeClient(policy)
        kwargs.setdefault("agents", 2)
        kwargs.setdefault("max_agents", 4)
        kwargs.setdefault("rounds", 8)
        kwargs.setdefault("seed", 1)
        kwargs.setdefault("verify", "static")
        swarm = Swarm("fake", "GOAL", run_dir=tmp_path / f"run{counter['n']}",
                      client=client, echo=False, **kwargs)
        return swarm, client

    return factory


def run(swarm) -> dict:
    return asyncio.run(swarm.run())


def apply(swarm, agent, **decision) -> str:
    from hivepuddle.models import Decision
    asyncio.run(swarm.apply(agent, Decision(**decision)))
    return swarm.feedback[agent]
