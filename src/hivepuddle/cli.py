"""Command-line entry point: `hivepuddle ...` or `python -m hivepuddle ...`."""
import argparse
import asyncio
import os
from datetime import datetime
from pathlib import Path

from hivepuddle.swarm import DEFAULT_TIMEOUT, Swarm

DEFAULT_GOAL = "Propose and compare three methods for the self-organization of an LLM swarm."


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hivepuddle",
                                description="Run a bounded peer-agent swarm on a local Ollama model.")
    p.add_argument("--model", default=os.getenv("HIVE_MODEL", "qwen3:4b"),
                   help="Ollama model name (see `ollama list`)")
    goal = p.add_mutually_exclusive_group()
    goal.add_argument("--goal", default=None, help="title of the root task")
    goal.add_argument("--goal-file", default=None,
                      help="read the goal from a text file (safest for long goals)")
    p.add_argument("--agents", type=int, default=3, help="agents at start")
    p.add_argument("--max-agents", type=int, default=5, help="cap including spawned agents")
    p.add_argument("--rounds", type=int, default=8, help="round limit")
    p.add_argument("--num-ctx", type=int, default=int(os.getenv("HIVE_NUM_CTX", "16384")),
                   help="Ollama context window in tokens (default 16384)")
    p.add_argument("--seed", type=int, default=None,
                   help="seed for reproducible sampling and conflict order")
    p.add_argument("--verify", choices=["auto", "static", "browser", "off"], default="auto",
                   help="file checks: auto = static + headless browser if Playwright is installed")
    p.add_argument("--timeout", type=float, default=float(os.getenv("HIVE_TIMEOUT", DEFAULT_TIMEOUT)),
                   help="seconds the model may stay silent while answering before the call is "
                        f"abandoned, 0 = no limit (default {DEFAULT_TIMEOUT})")
    p.add_argument("--no-think", action="store_true",
                   help="turn off step-by-step reasoning of thinking models such as qwen3 (faster)")
    p.add_argument("--no-review", action="store_true",
                   help="complete tasks with files immediately, without peer review")
    p.add_argument("--tests", action="store_true",
                   help="add a task to write browser tests; they run automatically (needs Playwright)")
    p.add_argument("--variants", type=int, default=0,
                   help="number of independent versions of the deliverable to build (0-5)")
    p.add_argument("--out", default="runs", help="folder for run directories (default: runs)")
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (1 <= args.agents <= args.max_agents <= 12 and 1 <= args.rounds <= 40):
        parser.error("use 1 <= agents <= max-agents <= 12 and 1 <= rounds <= 40")
    if args.num_ctx < 2048:
        parser.error("--num-ctx must be at least 2048")
    if args.timeout < 0:
        parser.error("--timeout must be 0 (no limit) or positive")
    if not 0 <= args.variants <= 5:
        parser.error("--variants must be between 0 and 5")
    if args.variants and args.variants >= args.max_agents:
        parser.error("--variants needs more agents: use --max-agents greater than --variants")
    if args.goal_file:
        try:
            goal = Path(args.goal_file).read_text(encoding="utf-8").strip()
        except OSError as exc:
            parser.error(f"cannot read --goal-file: {exc}")
        if not goal:
            parser.error("--goal-file is empty")
    else:
        goal = (args.goal or DEFAULT_GOAL).strip()

    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    swarm = Swarm(args.model, goal, run_dir=run_dir, agents=args.agents,
                  max_agents=args.max_agents, rounds=args.rounds, num_ctx=args.num_ctx,
                  seed=args.seed, verify=args.verify,
                  timeout=args.timeout or None, think=False if args.no_think else None,
                  review=not args.no_review, tests=args.tests, variants=args.variants,
                  concurrency=int(os.getenv("HIVE_CONCURRENCY", "1")))
    summary = asyncio.run(swarm.run())

    print()
    print(f"Goal completed: {'yes' if summary['completed'] else 'no'}")
    if summary["deliverable"]:
        print(f"Deliverable:    {(swarm.workspace.root / summary['deliverable'])}")
    print(f"Workspace:      {swarm.workspace.root} ({len(summary['files'])} files)")
    print(f"Event log:      {swarm.event.path.resolve()}")


if __name__ == "__main__":
    main()
