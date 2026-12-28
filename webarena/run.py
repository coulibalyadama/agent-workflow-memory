"""Run WebArena tasks with or without Agent Workflow Memory (AWM).

For each task: 1) the agent solves it, 2) a judge decides if it succeeded,
3) successful runs are turned into workflows that help with the next tasks.
"""
import argparse
import json
import sys

import openai

from workflow_agent import llm
from workflow_agent.agent import run_task
from workflow_agent.benchmark import SITES, load_tasks, setup
from workflow_agent.judge import judge
from workflow_agent.memory import add_example, build_memory
from workflow_agent.results import RESULTS, load_runs, report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--website", choices=SITES, default="reddit")
    p.add_argument("--memory", choices=["none", "lm", "rule"], default="lm",
                   help="none: baseline; lm: the model writes workflows; rule: keep whole successful runs")
    p.add_argument("--judge", choices=["model", "gt"], default="model",
                   help="gt uses the real score to pick successes (cheating: upper bound only)")
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--limit", type=int, help="only the first N tasks")
    p.add_argument("--tasks", type=int, nargs="+", help="only these task ids")
    p.add_argument("--think", action="store_true", help="use Qwen's thinking mode (slower)")
    p.add_argument("--name", help="results folder name")
    p.add_argument("--report", action="store_true", help="only print the results")
    args = p.parse_args()
    if args.report:
        return report()

    llm.THINK = args.think
    setup(args.website)
    folder = RESULTS / (args.name or f"{args.website}-{args.memory}")
    folder.mkdir(parents=True, exist_ok=True)

    # Refuse to mix different settings in one folder.
    config = {"model": llm.model_name(), **{k: getattr(args, k) for k in ("website", "memory", "judge", "max_steps", "think")}}
    config_file = folder / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        sys.exit(f"{folder} was made with other settings; choose another --name.")
    config_file.write_text(json.dumps(config, indent=2))

    # Resume: skip finished tasks and reload what was learned.
    runs, examples = load_runs(folder), {}
    memory_file = folder / "memory.txt"
    memory = memory_file.read_text() if memory_file.exists() else ""
    for run in runs:
        if run["judged"]:
            add_example(examples, run)
    finished = {run["task_id"] for run in runs}

    # WebArena tasks change the site, so they run in order, one at a time.
    tasks = [t for t in load_tasks(args.website) if not args.tasks or t["task_id"] in args.tasks][: args.limit]
    crashes_in_a_row = 0
    for i, task in enumerate(tasks, 1):
        if task["task_id"] in finished:
            continue
        try:
            run, last_page = run_task(task, memory, args.max_steps)
            run["judged"] = None
            if args.memory != "none":
                run["judged"] = run["reward"] > 0 if args.judge == "gt" else judge(run, last_page)
        except openai.OpenAIError:
            raise  # model problem: stop instead of recording false failures
        except Exception as e:
            crashes_in_a_row += 1
            print(f"[{i}/{len(tasks)}] task {task['task_id']} crashed, not scored: {type(e).__name__}: {str(e)[:200]}")
            if crashes_in_a_row == 3:
                sys.exit("3 crashes in a row: check that the website is running, then run the same command again.")
            continue
        crashes_in_a_row = 0

        if run["judged"] and add_example(examples, run):
            memory = build_memory(examples, args.memory, memory)
            memory_file.write_text(memory)
        with open(folder / "tasks.jsonl", "a") as f:
            f.write(json.dumps(run) + "\n")
        print(f"[{i}/{len(tasks)}] task {run['task_id']}: reward {run['reward']:.0f}, judged {run['judged']}, "
              f"{len(run['steps'])} steps, {run['seconds']}s, {len(examples)} examples in memory", flush=True)
    report()


if __name__ == "__main__":
    main()
