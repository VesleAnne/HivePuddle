"""The swarm runtime: shared state, rounds, and the rules every action must pass."""
import asyncio
import json
import os
import random
import re
from pathlib import Path
from uuid import uuid4

import httpx
from ollama import AsyncClient
from pydantic import ValidationError

from hivepuddle.events import EventLog
from hivepuddle.models import Decision, Limits
from hivepuddle.prompts import INSTRUCTIONS, build_state
from hivepuddle.verify import TEST_SUFFIX, TestReport, Verifier, VerifyMode, test_page
from hivepuddle.workspace import Workspace, WorkspaceError

SNAPSHOT_CHECK_CHARS = 120   # per-file check summary in the shared snapshot
SHRINK_MIN_CHARS = 1000        # warn when a file of at least this size ...
SHRINK_RATIO = 0.25           # ... is overwritten with less than this share of its size
DEFAULT_TIMEOUT = 900        # seconds of silence from the model before a call is abandoned

# Near-duplicate task titles: two titles count as the same task when they share at least
# SIMILAR_MIN_SHARED meaningful words and their word sets overlap by SIMILAR_JACCARD or more.
SIMILAR_JACCARD = 0.5
SIMILAR_MIN_SHARED = 3
_STOPWORDS = {"a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "with", "including",
              "into", "by", "at", "from", "as", "is", "be", "this", "that", "it", "its", "all"}


def _title_words(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", title.casefold()) if w not in _STOPWORDS}


class Swarm:
    def __init__(self, model: str, goal: str, *, run_dir: str | Path,
                 agents: int = 3, max_agents: int = 5, rounds: int = 8,
                 num_ctx: int = 16384, seed: int | None = None,
                 verify: VerifyMode = "auto", limits: Limits | None = None,
                 client=None, concurrency: int = 1, echo: bool = True,
                 timeout: float | None = DEFAULT_TIMEOUT, think: bool | None = None,
                 review: bool = True, tests: bool = False, variants: int = 0):
        self.model, self.goal = model, goal
        self.max_agents, self.rounds, self.num_ctx = max_agents, rounds, num_ctx
        self.limits = limits = limits or Limits()
        self.seed = seed if seed is not None else random.randrange(1_000_000)
        self.rng = random.Random(self.seed)

        self.run_dir = Path(run_dir)
        self.event = EventLog(self.run_dir / "events.jsonl", echo=echo)
        self.workspace = Workspace(self.run_dir / "workspace", limits)
        self.verifier = Verifier(self.workspace, mode=verify)

        self.timeout = timeout          # max silence while streaming; None = wait forever
        self.think = think              # None = model default; False disables reasoning
        self.review = review            # files handed in with `complete` need a peer's approval
        if client is None:
            client = AsyncClient(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                                 timeout=timeout)
        self.client = client
        self.concurrent = asyncio.Semaphore(concurrency)

        self.agents: list[str] = []
        self.mailboxes: dict[str, list[str]] = {}
        self.purposes: dict[str, str] = {}
        self.feedback: dict[str, str] = {}
        self.sampling: dict[str, dict] = {}
        self.opened: dict[str, dict] = {}        # agent -> file it asked to read
        self.file_meta: dict[str, dict] = {}     # path -> last writer + check result
        self.failed: dict[str, str] = {}         # agent -> why its last model call failed
        for i in range(agents):
            self._add_agent(f"agent_{i + 1}", purpose="")
        self.tasks: dict[str, dict] = {"root": self._new_task(goal, parent=None)}
        self.variants = variants
        if tests:
            self.tasks["tests"] = self._new_task(
                "Write browser tests for the goal in tests/<name>.test.js. Write them from the "
                "goal alone (black-box): you may not read the implementation while you own this "
                "task. Every requirement you can observe on the page deserves an assert.",
                parent="root", kind="tests")
        for k in range(1, variants + 1):
            self.tasks[f"variant_{k}"] = {**self._new_task(
                f"Variant {k}: write your own complete version of the deliverable in folder "
                f"v{k}/ (main page v{k}/index.html). Work alone: do not read other variants.",
                parent="root", kind="variant"), "dir": f"v{k}"}

    # ---------- helpers ----------
    @staticmethod
    def _new_task(title: str, parent: str | None, kind: str = "work",
                  review_of: str | None = None) -> dict:
        # status: open -> claimed -> (in_review ->) completed
        return {"title": title, "status": "open", "owner": None, "parent": parent,
                "result": "", "file": None, "kind": kind, "review_of": review_of,
                "rejections": 0, "review_notes": ""}

    def _add_agent(self, name: str, purpose: str) -> None:
        index = len(self.agents)
        self.agents.append(name)
        self.mailboxes[name] = []
        self.purposes[name] = purpose
        self.feedback[name] = "none (first round)"
        # Different temperature and seed per agent, so identical snapshots
        # do not produce identical decisions.
        self.sampling[name] = {"temperature": round(0.2 + 0.15 * (index % 4), 2),
                               "seed": self.seed + index + 1}

    def children(self, task_id: str) -> list[str]:
        return [tid for tid, t in self.tasks.items() if t["parent"] == task_id]

    def snapshot(self) -> dict:
        """Compact copy of the shared state for prompts."""
        limit = self.limits.snapshot_result_chars
        tasks = {}
        for tid, t in self.tasks.items():
            result = t["result"]
            if t["status"] == "in_review":
                result = "(hidden until reviewed: judge the work, not the author's summary)"
            if len(result) > limit:
                result = result[:limit] + "…[truncated]"
            tasks[tid] = {"title": t["title"], "status": t["status"], "owner": t["owner"],
                          "parent": t["parent"], "children": self.children(tid),
                          "result": result, "file": t["file"], "kind": t["kind"]}
            if t["kind"] == "review":
                tasks[tid]["review_of"] = t["review_of"]
            if t["review_notes"] and t["status"] != "completed":   # only notes still to act on
                tasks[tid]["review_notes"] = t["review_notes"][:limit]
        files = {}
        for path in self.workspace.files():
            meta = dict(self.file_meta.get(path, {}))
            if len(meta.get("check", "")) > SNAPSHOT_CHECK_CHARS:
                meta["check"] = meta["check"][:SNAPSHOT_CHECK_CHARS] + "…"
            files[path] = {"chars": len(self.workspace.read(path)), **meta}
        return {"agents": list(self.agents), "tasks": tasks, "files": files}

    # ---------- decision ----------
    async def decide(self, agent: str, inbox: list[str], snapshot: dict) -> Decision:
        state = build_state(
            goal=self.goal, agent=agent, purpose=self.purposes[agent],
            last_action_result=self.feedback[agent], agents=snapshot["agents"],
            tasks=snapshot["tasks"], files=snapshot["files"],
            your_tasks=self.your_tasks(agent, snapshot["tasks"]),
            inbox=inbox[-self.limits.inbox_size:], opened_file=self.opened.pop(agent, None))
        kwargs = {}
        if self.think is not None:
            kwargs["think"] = self.think
        loop = asyncio.get_running_loop()
        started = None
        try:
            async with self.concurrent:
                started = loop.time()           # count our own call only, not the queue
                # Streaming: the HTTP timeout now means "no new tokens for N seconds",
                # so a slow but steady reply (a whole game file) is never cut off.
                stream = await self.client.chat(
                    model=self.model,
                    messages=[{"role": "system", "content": INSTRUCTIONS},
                              {"role": "user", "content": json.dumps(state, ensure_ascii=False)}],
                    format=Decision.model_json_schema(),
                    options={"num_ctx": self.num_ctx, **self.sampling[agent]},
                    stream=True,
                    **kwargs,
                )
                parts = []
                async for chunk in stream:
                    parts.append(chunk.message.content or "")
                content = "".join(parts)
                seconds = round(loop.time() - started)
            self.event("model_reply", agent=agent, seconds=seconds, chars=len(content))
            return Decision.model_validate_json(content)
        except Exception as exc:
            seconds = round(loop.time() - started) if started is not None else 0
            self.failed[agent] = self._explain_failure(exc, seconds)
            self.event("model_error", agent=agent, error_type=type(exc).__name__,
                       error=str(exc)[:250], seconds=seconds, explanation=self.failed[agent])
            return Decision(action="idle")

    def _explain_failure(self, exc: Exception, seconds: int) -> str:
        """A short, actionable explanation the agent will see next round."""
        if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError, TimeoutError)):
            silence = f"{self.timeout:g} s" if self.timeout else "too long"
            return (f"timeout: the model stopped responding while you were answering (no "
                    f"output for {silence}; {seconds} s in total). If you were writing a large file, "
                    "write the first part with write_file and add the rest with append_file "
                    "in later rounds.")
        if isinstance(exc, ValidationError):
            return "your reply was not a valid JSON decision for the schema; answer with one action."
        if isinstance(exc, httpx.ConnectError):
            return "the model server could not be reached."
        return f"your reply failed ({type(exc).__name__})."

    def your_tasks(self, agent: str, tasks: dict) -> list[dict]:
        """Tasks this agent currently owns, with the obvious next step for each."""
        mine = []
        for tid, t in tasks.items():
            if t["owner"] != agent or t["status"] not in ("claimed", "in_review"):
                continue
            t = {**self.tasks[tid], "children": t["children"]}   # full record, not the snapshot
            pending = [c for c in t["children"] if tasks[c]["status"] != "completed"]
            if t["status"] == "in_review":
                step = "a peer is reviewing it; help with other open work meanwhile"
            elif t["kind"] == "review":
                target = self.tasks[t["review_of"]]
                what = (f"{target['file']} (shown in opened_file; use read_file to see it again)"
                        if target["file"] else
                        "the submitted result (shown in opened_file; if it refers to files, "
                        "read them with read_file)")
                step = (f"compare {what} with the goal and with task {t['review_of']}; do not "
                        f"trust the author's summary, check the work itself; then approve {tid}, "
                        f"or reject {tid} with concrete notes on what to fix")
            elif t["kind"] == "tests":
                step = ("write black-box tests from the goal into tests/<name>.test.js (first "
                        "line: // page: index.html), then complete tests with the test file's "
                        "path; you may not read the implementation")
            elif t["kind"] == "variant":
                step = (f"write your complete version into {t['dir']}/index.html, then complete "
                        f"{tid} with that path; do not read other variants")
            elif pending:
                step = f"wait for or help with sub-tasks {', '.join(pending)}, then complete {tid}"
            elif tid == "root" and self.variants:
                step = ("choose the variant whose page passes the most tests (files[...].tests "
                        "shows the results) and complete root with that page's path")
            elif t["review_notes"]:
                step = (f"a reviewer asked for changes: {t['review_notes']} - fix the file, "
                        f"then complete {tid} again with its path")
            else:
                step = (f"write the result with write_file (large files: first part, then "
                        f"append_file), then complete {tid} with its path")
            mine.append({"task_id": tid, "title": t["title"], "status": t["status"],
                         "next_step": step})
        return mine

    # ---------- rules ----------
    async def apply(self, agent: str, d: Decision) -> None:
        """Apply one decision and record feedback for the agent."""
        if agent in self.failed:      # the model call failed; tell the agent what happened
            self.feedback[agent] = "FAILED: " + self.failed.pop(agent)
            return
        handler = getattr(self, f"_do_{d.action}")
        ok, message = await handler(agent, d)
        self.feedback[agent] = f"{'OK' if ok else 'REJECTED'}: {d.action} — {message}"

    def _reject(self, kind: str, agent: str, message: str, **data) -> tuple[bool, str]:
        self.event(kind, agent=agent, reason=message, **data)
        return False, message

    async def _do_announce(self, agent: str, d: Decision):
        parent = d.task_id or "root"
        title = d.text.strip()[: self.limits.title_chars]
        if not title:
            return self._reject("announce_rejected", agent, "announce needs a non-empty text (title)")
        if parent not in self.tasks:
            return self._reject("announce_rejected", agent, f'unknown parent task_id "{parent}"')
        if self.tasks[parent]["status"] == "completed":
            return self._reject("announce_rejected", agent, f"parent {parent} is already completed")
        if self.tasks[parent]["kind"] == "review":
            return self._reject("announce_rejected", agent, "review tasks cannot have sub-tasks")
        if any(t["title"].casefold() == title.casefold() for t in self.tasks.values()):
            return self._reject("rejected_duplicate", agent, "a task with this title already exists")
        similar = self._similar_task(title)
        if similar:
            return self._reject("rejected_duplicate", agent,
                                f'very similar to {similar} "{self.tasks[similar]["title"]}"; '
                                "claim or help with that task instead. If yours is really "
                                "different, use a more specific title", similar_to=similar)
        if len(self.tasks) >= self.limits.max_tasks:
            return self._reject("rejected_task_limit", agent,
                                f"task limit ({self.limits.max_tasks}) reached; work on existing tasks")
        task_id = "task_" + uuid4().hex[:8]
        self.tasks[task_id] = self._new_task(title, parent)
        self.event("task_announced", agent=agent, task_id=task_id, parent=parent, title=title)
        return True, f"created {task_id} under {parent}"

    def _similar_task(self, title: str) -> str | None:
        """Id of an existing, unfinished task whose title means nearly the same, if any."""
        words = _title_words(title)
        for tid, task in self.tasks.items():
            if tid == "root" or task["status"] == "completed" or task["kind"] == "review":
                continue
            other = _title_words(task["title"])
            shared = words & other
            if len(shared) >= SIMILAR_MIN_SHARED and \
                    len(shared) / len(words | other) >= SIMILAR_JACCARD:
                return tid
        return None

    async def _do_claim(self, agent: str, d: Decision):
        task = self.tasks.get(d.task_id)
        if not task:
            return self._reject("claim_rejected", agent, f'unknown task_id "{d.task_id}"',
                                task_id=d.task_id)
        if task["status"] == "claimed" and task["owner"] == agent:
            return self._reject("claim_rejected", agent,
                                f"you already own {d.task_id}; do not claim it again. Next: "
                                f"write the result with write_file (large files: first part, "
                                f"then append_file), then complete {d.task_id}",
                                task_id=d.task_id, status="own")
        if task["status"] != "open":
            owner = f" by {task['owner']}" if task["owner"] else ""
            return self._reject("claim_rejected", agent, f"{d.task_id} is {task['status']}{owner}",
                                task_id=d.task_id, status=task["status"])
        conflict = self._claim_conflict(agent, d.task_id, task)
        if conflict:
            return self._reject("claim_rejected", agent, conflict, task_id=d.task_id,
                                status="independence")
        if task["kind"] == "review":
            target = self.tasks[task["review_of"]]
            if target["owner"] == agent:
                return self._reject("claim_rejected", agent,
                                    f"you wrote {task['review_of']}; another agent must review it",
                                    task_id=d.task_id, status="own_work")
            task.update(status="claimed", owner=agent)
            if target["file"]:
                self._open_for(agent, target["file"])
            else:
                self.opened[agent] = {"path": f"(result of {task['review_of']})",
                                      "chars": len(target["result"]),
                                      "content": target["result"][: self.limits.read_chars]}
            self.event("task_claimed", agent=agent, task_id=d.task_id, review_of=task["review_of"])
            shown = target["file"] or "the submitted result"
            return True, (f"you now review {task['review_of']}; {shown} is shown in "
                          f"opened_file next round; then approve or reject {d.task_id}")
        task.update(status="claimed", owner=agent)
        self.event("task_claimed", agent=agent, task_id=d.task_id)
        return True, f"you now own {d.task_id}; complete it with a concrete result"

    def _owned(self, agent: str, kinds: tuple[str, ...]) -> list[str]:
        return [tid for tid, t in self.tasks.items() if t["owner"] == agent
                and t["status"] in ("claimed", "in_review") and t["kind"] in kinds]

    def _claim_conflict(self, agent: str, task_id: str, task: dict) -> str | None:
        """Independence rules: test writers do not build, variant authors work alone."""
        if task["kind"] == "tests" and self._owned(agent, ("work", "variant")):
            return ("tests must be written by an agent that is not building the deliverable; "
                    "finish or leave your own work first")
        if task["kind"] in ("work", "variant") and self._owned(agent, ("tests",)):
            return "you are writing the tests; finish them before you build anything"
        if task["kind"] == "variant" and self._owned(agent, ("variant",)):
            return "you already own a variant; variants must be written by different agents"
        return None

    def _read_conflict(self, agent: str, path: str) -> str | None:
        if self._owned(agent, ("tests",)) and not path.startswith("tests/"):
            return ("while you write the tests you may only read files in tests/: tests must "
                    "come from the goal, not from the implementation")
        for tid in self._owned(agent, ("variant",)):
            own = self.tasks[tid]["dir"] + "/"
            if any(path.startswith(f"v{k}/") for k in range(1, self.variants + 1)) \
                    and not path.startswith(own):
                return f"you are writing {tid}; do not read other variants"
        return None

    # ---------- tests ----------
    def _test_files(self) -> list[str]:
        return [f for f in self.workspace.files() if f.endswith(TEST_SUFFIX)]

    def _test_targets(self, test_rel: str) -> list[str]:
        page = test_page(self.workspace.read(test_rel))
        pages = [page] + [f"v{k}/{page}" for k in range(1, self.variants + 1)]
        return [p for p in pages if self.workspace.exists(p)] or [page]

    def _tests_for_page(self, page: str) -> list[str]:
        return [t for t in self._test_files() if page in self._test_targets(t)]

    async def _run_tests(self, pairs: list[tuple[str, str]]) -> list[TestReport]:
        reports = [await self.verifier.run_test(test, page) for test, page in pairs]
        for page in {p for _, p in pairs}:
            mine = [r for r in reports if r.page == page and r.skipped is None]
            if mine:
                passed = sum(r.passed for r in mine)
                total = sum(r.total for r in mine)
                failing = sum(not r.ok for r in mine)
                self.file_meta.setdefault(page, {})["tests"] = (
                    f"{passed}/{total} asserts passed" + (f", {failing} test file(s) failing"
                                                          if failing else ""))
        if reports:
            self.event("tests_run", results=[{"test": r.test, "page": r.page, "passed": r.passed,
                                              "total": r.total, "failures": r.failures,
                                              "skipped": r.skipped} for r in reports])
        return reports

    async def _tests_after_write(self, path: str, check_ok: bool) -> str:
        """Run the relevant tests after a file changed; return a feedback suffix."""
        if not check_ok:
            return ""
        if path.endswith(TEST_SUFFIX):
            pairs = [(path, page) for page in self._test_targets(path)]
        elif path.endswith((".html", ".htm")):
            pairs = [(test, path) for test in self._tests_for_page(path)]
        else:
            return ""
        if not pairs:
            return ""
        reports = await self._run_tests(pairs)
        text = " | ".join(r.summary() for r in reports)
        return f"; tests: {text[: self.limits.check_chars]}"

    def _open_for(self, agent: str, path: str) -> None:
        """Show a file to an agent in its next prompt (as read_file would)."""
        try:
            content = self.workspace.read(path)
        except WorkspaceError:
            return
        limit = self.limits.read_chars
        shown = content if len(content) <= limit else content[:limit] + "\n…[truncated]"
        self.opened[agent] = {"path": path, "chars": len(content), "content": shown}

    async def _do_complete(self, agent: str, d: Decision):
        text = d.text.strip()
        task = self.tasks.get(d.task_id)
        if not task:
            return self._reject("complete_rejected", agent, f'unknown task_id "{d.task_id}"',
                                task_id=d.task_id)
        if task["status"] != "claimed" or task["owner"] != agent:
            return self._reject("complete_rejected", agent,
                                f"{d.task_id} is not claimed by you (status {task['status']})",
                                task_id=d.task_id)
        if task["kind"] == "review":
            return self._reject("complete_rejected", agent,
                                f"{d.task_id} is a review: use approve or reject instead",
                                task_id=d.task_id)
        if not text:
            return self._reject("complete_rejected", agent, "complete needs a summary in text",
                                task_id=d.task_id)
        if len(text) > self.limits.result_chars:
            return self._reject("complete_rejected", agent,
                                f"summary too long ({len(text)} > {self.limits.result_chars}); "
                                "put the full output in a file with write_file and pass its path",
                                task_id=d.task_id)
        pending = [c for c in self.children(d.task_id) if self.tasks[c]["status"] != "completed"]
        if pending:
            return self._reject("complete_rejected", agent,
                                f"sub-tasks not completed yet: {', '.join(pending)}",
                                task_id=d.task_id)
        path = None
        if d.path.strip():
            try:
                path = self.workspace.normalize(d.path)
            except WorkspaceError as exc:
                return self._reject("complete_rejected", agent, str(exc), task_id=d.task_id)
            if not self.workspace.exists(path):
                return self._reject("complete_rejected", agent, f"no such file: {path}",
                                    task_id=d.task_id)
            check = await self.verifier.check(path)
            self.file_meta.setdefault(path, {})["check"] = check.summary(self.limits.check_chars)
            if not check.ok:
                self._open_for(agent, path)
                return self._reject("complete_rejected", agent,
                                    f"{path} failed verification (the file is shown to you in "
                                    f"opened_file next round): "
                                    f"{check.summary(self.limits.check_chars)}",
                                    task_id=d.task_id, path=path)
        if task["kind"] == "variant" and not (path or "").startswith(task["dir"] + "/"):
            return self._reject("complete_rejected", agent,
                                f"{d.task_id} must be handed in with a file inside {task['dir']}/",
                                task_id=d.task_id)
        if self._review_needed(task):
            return self._submit_for_review(agent, d.task_id, text, path)
        note = ""
        if self.review and task["rejections"] >= self.limits.max_rejections:
            note = f" (accepted without another review after {task['rejections']} rejections)"
        task.update(status="completed", result=text, file=path, review_notes="")
        self.event("task_completed", agent=agent, task_id=d.task_id, result=text, file=path)
        return True, f"{d.task_id} completed" + (f" with {path}" if path else "") + note

    def _review_needed(self, task: dict) -> bool:
        # Tests and variants are judged by running the tests; only the final choice is reviewed.
        if task["kind"] in ("tests", "variant"):
            return False
        if not self.review or task["rejections"] >= self.limits.max_rejections:
            return False
        return self.max_agents > 1          # with a single possible agent nobody could review

    def _submit_for_review(self, agent: str, task_id: str, text: str, path: str | None):
        task = self.tasks[task_id]
        task.update(status="in_review", result=text, file=path)
        review_id = "review_" + uuid4().hex[:8]
        short = task["title"] if len(task["title"]) <= 80 else task["title"][:80] + "…"
        what = path or "the result"
        title = (f'Review {what} from {task_id} ("{short}") against the goal: '
                 "approve it or reject it with concrete notes")[: self.limits.title_chars]
        self.tasks[review_id] = self._new_task(title, parent=None, kind="review",
                                               review_of=task_id)
        self.event("task_submitted", agent=agent, task_id=task_id, file=path,
                   review_task=review_id, attempt=task["rejections"] + 1)
        return True, (f"{task_id} submitted for review as {review_id}; another agent will "
                      "approve it or send it back with notes")

    async def _do_approve(self, agent: str, d: Decision):
        return await self._finish_review(agent, d, approve=True)

    async def _do_reject(self, agent: str, d: Decision):
        return await self._finish_review(agent, d, approve=False)

    async def _finish_review(self, agent: str, d: Decision, approve: bool):
        kind = "approve_rejected" if approve else "reject_rejected"
        review = self.tasks.get(d.task_id)
        if not review or review["kind"] != "review":
            return self._reject(kind, agent, f'{d.task_id or "task_id"} is not a review task; '
                                "use the id of a review_... task you claimed", task_id=d.task_id)
        if review["status"] != "claimed" or review["owner"] != agent:
            return self._reject(kind, agent, f"claim {d.task_id} before reviewing it",
                                task_id=d.task_id)
        target_id = review["review_of"]
        target = self.tasks[target_id]
        notes = d.text.strip()[: self.limits.review_notes_chars]
        if approve:
            check = (await self.verifier.check(target["file"])
                     if target["file"] and self.workspace.exists(target["file"]) else None)
            if check is not None and not check.ok:
                return self._reject(kind, agent,
                                    f"{target['file']} no longer passes the automatic check "
                                    f"({check.summary(self.limits.check_chars)}); reject it instead",
                                    task_id=d.task_id)
            if target["file"] and self.workspace.exists(target["file"]):
                tests = self._tests_for_page(target["file"])
                reports = await self._run_tests([(t, target["file"]) for t in tests])
                failing = [r for r in reports if r.skipped is None and not r.ok]
                if failing:
                    text = " | ".join(r.summary() for r in failing)
                    return self._reject(kind, agent,
                                        f"tests fail on {target['file']}: "
                                        f"{text[: self.limits.check_chars]}; reject it with these "
                                        "failures as notes", task_id=d.task_id)
            review.update(status="completed", result=notes or "approved")
            target.update(status="completed", review_notes="")
            self.event("review_approved", agent=agent, task_id=d.task_id, review_of=target_id,
                       notes=notes)
            self.event("task_completed", agent=target["owner"], task_id=target_id,
                       result=target["result"], file=target["file"], approved_by=agent)
            return True, f"approved {target_id}; it is now completed"
        if not notes:
            return self._reject(kind, agent, "reject needs concrete notes in text: what is wrong "
                                "and what to change", task_id=d.task_id)
        review.update(status="completed", result=f"changes requested: {notes}")
        target["rejections"] += 1
        target.update(status="claimed", review_notes=notes)
        self.mailboxes[target["owner"]].append(
            f"{agent} reviewed {target_id} and asked for changes: {notes}")
        self.event("review_rejected", agent=agent, task_id=d.task_id, review_of=target_id,
                   notes=notes, rejections=target["rejections"])
        return True, f"sent {target_id} back to {target['owner']} with your notes"

    def _write_conflict(self, agent: str, rel: str) -> str | None:
        try:
            path = self.workspace.normalize(rel)
        except WorkspaceError:
            return None                          # the write itself will explain the bad path
        for tid in self._owned(agent, ("variant",)):
            own = self.tasks[tid]["dir"] + "/"
            if any(path.startswith(f"v{k}/") for k in range(1, self.variants + 1)) \
                    and not path.startswith(own):
                return f"you are writing {tid}; write only inside {own}"
        return None

    async def _do_write_file(self, agent: str, d: Decision):
        conflict = self._write_conflict(agent, d.path)
        if conflict:
            return self._reject("write_rejected", agent, conflict, path=d.path)
        before = self._size(d.path)
        try:
            path, created = self.workspace.write(d.path, d.text)
        except WorkspaceError as exc:
            return self._reject("write_rejected", agent, str(exc), path=d.path)
        check = await self.verifier.check(path)
        summary = check.summary(self.limits.check_chars)
        self.file_meta[path] = {"last_writer": agent, "check": summary}
        warning = ""
        if before >= SHRINK_MIN_CHARS and len(d.text) < before * SHRINK_RATIO:
            warning = (f" WARNING: the file shrank from {before} to {len(d.text)} chars; if you "
                       "meant to change only part of it, use edit_file. Every earlier version "
                       "is kept in the event log.")
        self.event("file_written", agent=agent, path=path, created=created,
                   chars=len(d.text), check=summary, ok=check.ok, shrank_from=before or None,
                   content=d.text)
        verb = "created" if created else "overwrote"
        tests = await self._tests_after_write(path, check.ok)
        return True, (f"{verb} {path} ({len(d.text)} chars); check: {summary}" + tests
                      + self._after_failed_check(agent, path, check) + warning)

    def _size(self, rel: str) -> int:
        try:
            return len(self.workspace.read(rel))
        except WorkspaceError:
            return 0

    def _after_failed_check(self, agent: str, path: str, check) -> str:
        """Show a failing file to its writer, so it can fix it instead of guessing."""
        if check.ok:
            return ""
        self._open_for(agent, path)
        return (f". {path} is shown to you in opened_file next round: fix the reported "
                "problem with edit_file (replace just the broken fragment)")

    async def _do_edit_file(self, agent: str, d: Decision):
        conflict = self._write_conflict(agent, d.path)
        if conflict:
            return self._reject("edit_rejected", agent, conflict, path=d.path)
        try:
            path, total = self.workspace.edit(d.path, d.old_text, d.text)
        except WorkspaceError as exc:
            return self._reject("edit_rejected", agent, str(exc), path=d.path)
        check = await self.verifier.check(path)
        summary = check.summary(self.limits.check_chars)
        self.file_meta[path] = {"last_writer": agent, "check": summary}
        self.event("file_edited", agent=agent, path=path, old_text=d.old_text, new_text=d.text,
                   total_chars=total, check=summary, ok=check.ok)
        tests = await self._tests_after_write(path, check.ok)
        return True, (f"edited {path}, now {total} chars; check: {summary}" + tests
                      + self._after_failed_check(agent, path, check))

    async def _do_append_file(self, agent: str, d: Decision):
        conflict = self._write_conflict(agent, d.path)
        if conflict:
            return self._reject("append_rejected", agent, conflict, path=d.path)
        try:
            path, created, total = self.workspace.append(d.path, d.text)
        except WorkspaceError as exc:
            return self._reject("append_rejected", agent, str(exc), path=d.path)
        check = await self.verifier.check(path)
        summary = check.summary(self.limits.check_chars)
        self.file_meta[path] = {"last_writer": agent, "check": summary}
        self.event("file_appended", agent=agent, path=path, created=created, chars=len(d.text),
                   total_chars=total, check=summary, ok=check.ok, content=d.text)
        note = "" if check.ok else " (an unfinished file often fails the check; finish it first)"
        tests = await self._tests_after_write(path, check.ok)
        return True, (f"appended {len(d.text)} chars to {path}, now {total} chars; "
                      f"check: {summary}{tests}{note}")

    async def _do_read_file(self, agent: str, d: Decision):
        try:
            path = self.workspace.normalize(d.path)
            conflict = self._read_conflict(agent, path)
            if conflict:
                return self._reject("read_rejected", agent, conflict, path=path)
            content = self.workspace.read(path)
        except WorkspaceError as exc:
            return self._reject("read_rejected", agent, str(exc), path=d.path)
        limit = self.limits.read_chars
        shown = content if len(content) <= limit else content[:limit] + "\n…[truncated]"
        self.opened[agent] = {"path": path, "chars": len(content), "content": shown}
        self.event("file_read", agent=agent, path=path, chars=len(content))
        return True, f"{path} ({len(content)} chars) is shown in opened_file"

    async def _do_send(self, agent: str, d: Decision):
        text = d.text.strip()
        if d.target not in self.mailboxes or d.target == agent or not text:
            return self._reject("send_rejected", agent,
                                "send needs an existing peer id (not yourself) and non-empty text",
                                target=d.target)
        note = ""
        if len(text) > self.limits.message_chars:
            text = text[: self.limits.message_chars]
            note = f" (cut to {self.limits.message_chars} chars; share long content via a file)"
        self.mailboxes[d.target].append(f"{agent}: {text}")
        self.event("message_sent", sender=agent, recipient=d.target, text=text)
        return True, f"message delivered to {d.target}, they read it next round{note}"

    async def _do_spawn(self, agent: str, d: Decision):
        text = d.text.strip()
        if len(self.agents) >= self.max_agents:
            return self._reject("spawn_rejected", agent, f"agent limit ({self.max_agents}) reached")
        if not text:
            return self._reject("spawn_rejected", agent, "spawn needs a non-empty text (purpose)")
        child = f"agent_{len(self.agents) + 1}"
        self._add_agent(child, purpose=f"created by {agent}: {text}")
        self.mailboxes[child].append(f"{agent} requested your creation: {text}")
        self.event("agent_spawned", agent=agent, child=child, purpose=text)
        return True, f"spawned {child}"

    async def _do_idle(self, agent: str, d: Decision):
        self.event("idle", agent=agent)
        return True, "idled"

    # ---------- main loop ----------
    async def run(self) -> dict:
        self.event("start", model=self.model, goal=self.goal, agents=self.agents,
                   seed=self.seed, num_ctx=self.num_ctx, verify=self.verifier.mode,
                   timeout=self.timeout, think=self.think, review=self.review,
                   tests="tests" in self.tasks, variants=self.variants,
                   sampling=self.sampling)
        try:
            if "tests" in self.tasks and not await self.verifier.browser_available():
                self.event("warning", text="--tests needs a headless browser, which is not "
                           "available: tests will be written but not run. Install it with: "
                           "pip install -e \".[browser]\" && playwright install chromium")
            for number in range(1, self.rounds + 1):
                self.event("round", number=number)
                participants = list(self.agents)
                snapshot = self.snapshot()
                choices = await asyncio.gather(*[
                    self.decide(a, self.mailboxes[a][:], snapshot) for a in participants])
                for a in participants:
                    self.mailboxes[a].clear()
                order = list(zip(participants, choices, strict=True))
                self.rng.shuffle(order)       # nobody wins every conflict by list position
                for a, decision in order:
                    await self.apply(a, decision)
                if self.tasks["root"]["status"] == "completed":
                    break
        finally:
            await self.verifier.close()
        summary = {"completed": self.tasks["root"]["status"] == "completed",
                   "deliverable": self.tasks["root"]["file"],
                   "files": self.workspace.files(), "tasks": self.tasks,
                   "agents": self.agents, "purposes": self.purposes}
        self.event("finished", **summary)
        return summary
