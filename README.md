# HivePuddle

A bounded, terminal-based experiment in self-organizing LLM agents, running entirely on a local [Ollama](https://ollama.com) model.

There is no manager agent. A few equal peers share one goal, split it into tasks, claim and complete them, message each other, spawn new peers, and write files into a shared workspace. Every decision is logged, so you can study *how* the swarm worked — or failed to.

> Research prototype. Expect the swarm to chatter, stall or produce weak results; revealing that behaviour is the point.

## Install

Requires Python 3.12+ and a running Ollama server.

```bash
ollama pull qwen3:4b

git clone <this repo> && cd hivepuddle
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

Optional extras:

```bash
pip install -e ".[browser]" && playwright install chromium   # headless-browser checks for HTML
pip install -e ".[dev]"                                      # pytest
```

[Node.js](https://nodejs.org) is optional too: if `node` is on your PATH, JavaScript (including inline `<script>` blocks) gets a syntax check.

## Run

```bash
hivepuddle --model qwen3:4b --rounds 8
hivepuddle --goal "Write a casual browser game: a single index.html" --rounds 20 --seed 42
hivepuddle --model qwen3:14b --goal-file goal.txt --rounds 20 --no-think
python -m hivepuddle --help
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--model` | `qwen3:4b` | Any model from `ollama list` (env `HIVE_MODEL`) |
| `--goal` | sample goal | Title of the root task |
| `--goal-file` | — | Read the goal from a text file instead (best for long goals) |
| `--agents` | 3 | Agents at start |
| `--max-agents` | 5 | Cap including spawned agents (max 12) |
| `--rounds` | 8 | Round limit (max 40) |
| `--num-ctx` | 16384 | Context window per model call, tokens (env `HIVE_NUM_CTX`) |
| `--seed` | random | Reproducible sampling and conflict order |
| `--verify` | `auto` | `auto`, `static`, `browser` or `off` (see below) |
| `--timeout` | 900 | Seconds the model may stay silent while streaming a reply; `0` = no limit (env `HIVE_TIMEOUT`) |
| `--no-think` | off | Disable step-by-step reasoning of thinking models such as qwen3; much faster |
| `--no-review` | off | Complete tasks with files immediately, without peer review |
| `--tests` | off | Add a task to write browser tests; they run automatically (needs a browser, see Verification) |
| `--variants` | 0 | Build N independent versions in `v1/`, `v2/`…; the best by tests is handed in (0–5) |
| `--out` | `runs` | Folder for run directories |

Environment: `OLLAMA_HOST` (default `http://localhost:11434`), `HIVE_CONCURRENCY` (model calls served in parallel, default 1).

For code-heavy goals, a code-tuned model of 7B parameters or more works noticeably better than a 4B general model.

**Long goals:** put them in a file and use `--goal-file`. In zsh and bash, backticks inside double quotes are executed as a command, so `` --goal "write `index.html`" `` silently loses the file name.

**Slow models:** replies are streamed, so `--timeout` only fires when the model produces nothing for that long; a slow but steady reply is never cut off. Each reply is logged as `model_reply` with its duration, which shows how fast your machine is. If a model stalls, the agent is told so and is asked to write large files in parts with `append_file`. Fewer agents (`--agents 2`) and a smaller context (`--num-ctx 8192`) make every round faster.

## Output

Each run gets its own folder:

```text
runs/20261028-145938/
├── events.jsonl     every decision and state change, one JSON object per line
└── workspace/       files the agents wrote (e.g. index.html — open it in a browser)
```

`events.jsonl` keeps the full content of every `write_file`, so earlier versions of a file are never lost.

## How it works

The swarm runs in rounds. In each round every agent sees the same snapshot (goal, tasks, files, its inbox, the result of its last action) and returns one decision as JSON, constrained by a schema. The runtime then applies the decisions one at a time, in shuffled order, and rejects anything that breaks the rules. The run ends when the root task is completed or the round limit is reached.

| Action | Fields | Rule |
| --- | --- | --- |
| `announce` | `text` = title, `task_id` = parent | No duplicate titles; at most 20 tasks |
| `claim` | `task_id` | Only an open task; first claim wins |
| `complete` | `task_id`, `text` = summary, `path` = deliverable | Own claimed task; all sub-tasks completed; the file must pass verification. The task then goes to review |
| `write_file` | `path`, `text` = full content | Inside the workspace; at most 50,000 characters and 40 files |
| `append_file` | `path`, `text` = next part | Adds to the end of a file, so large files can be written over several rounds |
| `edit_file` | `path`, `old_text` = exact fragment, `text` = replacement | `old_text` must occur exactly once; the cheapest way to fix a bug |
| `read_file` | `path` | Content is shown to the agent next round |
| `send` | `target`, `text` | Existing peer, not yourself |
| `approve` | `task_id` = review task, `text` = note | Only the agent who claimed the review; the reviewed task becomes completed |
| `reject` | `task_id` = review task, `text` = notes | Notes are required; the work goes back to its author with them |
| `spawn` | `text` = purpose | Below `--max-agents`; the purpose stays with the new agent |
| `idle` | — | Always allowed |

### Peer review

Handed-in work is not done until another agent accepts it, whether it comes with a file or only with a summary. `complete` moves the task to `in_review`, and a review task appears on the board: *Review index.html from task_x against the goal*. Nobody is assigned to review; any agent except the author can claim it, and the file is shown to that agent in the next round. The reviewer then uses `approve`, or `reject` with concrete notes, which reach the author through `your_tasks` and the inbox. After three rejections the next submission is accepted without review, so the swarm cannot loop forever. Use `--no-review` to compare runs without this rule.

The automatic checks catch broken code; review is there to catch code that runs but does not do what the goal asks. While work is in review, the author's summary is hidden from everyone, so the reviewer judges the work rather than the author's claims.

### Executable tests and independent variants

Two options make the swarm do more than one model alone can. Both follow published results: separating test writing from coding ([AgentCoder](https://arxiv.org/abs/2312.13010)) and generating several candidates and picking the one that passes the tests ([Large Language Monkeys](https://arxiv.org/abs/2407.21787)).

`--tests` adds a task: *write browser tests for the goal*. Whoever takes it cannot read the implementation and cannot build anything while writing them, so the tests come from the goal, not from the code. A test is `tests/<name>.test.js`, the body of an async function run inside the page:

```js
// page: index.html
await clickText('Start');
const before = canvasSnapshot();
await wait(300);
assert(canvasSnapshot() !== before, 'the canvas should keep changing after Start');
assert(!bodyText().includes('Game Over'), 'the game must not end right after Start');
```

Helpers: `clickText(label)`, `click(selector)`, `press(key)`, `wait(ms)`, `bodyText()`, `text(selector)`, `exists(selector)`, `canvasSnapshot()`, `dialogs()` and `assert(condition, message)`. Tests run whenever a page or a test changes; the results go to the writer and appear on the board (`files[...].tests`). A reviewer cannot approve work while its tests fail.

`--variants N` adds N tasks, *write your own version in v1/*, *in v2/*… Each is written by a different agent, who may not read the others. The tests run on every variant, and the owner of the root task hands in the variant that passes the most of them; that final choice is reviewed.

A typical run with both: `hivepuddle --goal-file goal.txt --tests --variants 2 --agents 4 --max-agents 5 --rounds 25`.

Agents are told the outcome of their previous action (`OK: …` / `REJECTED: …`), including verification errors, so they can correct themselves.

## Verification

Files are checked when written (the report goes back to the writer) and again when a task is completed with them (a failing file blocks completion).

| File | Static check (no code is executed) | Browser check |
| --- | --- | --- |
| `.py` | `compile()` | — |
| `.json` | `json.loads()` | — |
| `.js` | `node --check` | — |
| `.html` | looks like an HTML document; inline scripts via `node --check`; referenced local files exist | page served from the workspace and loaded in headless Chromium; uncaught exceptions, `console.error` and missing files reported |

Every file is also scanned for placeholders such as `/* ... full HTML content ... */` or `// rest of the code`, which fail the check. When a file fails, it is shown to its writer in the next round so it can be fixed with `edit_file`, and overwriting a large file with a much smaller one triggers a warning.

The browser is Playwright's bundled Chromium. If that is not available (for example, Playwright no longer supports it on macOS 13), HivePuddle falls back to an installed Google Chrome, then Microsoft Edge. Set `HIVE_BROWSER_CHANNEL=chrome` to force one.

`--verify auto` uses the browser check when Playwright and Chromium are installed and falls back to static checks otherwise. `--verify browser` fails if the browser is unavailable.

Verification proves that a file loads without errors, not that it does what the goal asked. Completion is still the agents' own judgement.

## Project layout

```text
src/hivepuddle/
├── cli.py        command-line entry point
├── swarm.py      rounds, shared state, action rules
├── prompts.py    instructions and the per-agent view
├── models.py     Decision schema and limits
├── workspace.py  sandboxed file storage
├── verify.py     static and browser checks
└── events.py     JSONL event log
tests/            pytest suite with a scripted fake model (no Ollama needed)
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite replaces Ollama with a fake client that returns scripted decisions. Tests that need Node.js or Chromium are skipped when those are missing.

## Limitations

- Single process, in-memory state; the event log is not a recovery mechanism.
- Every agent sees the whole task board; there is no local neighbourhood or gossip yet.
- An unclaimed sub-task blocks its parent forever; there is no `abandon` action yet.
- Ollama and model behaviour are not covered by the tests.
