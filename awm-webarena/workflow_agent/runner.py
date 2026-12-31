"""Run each task in its own process, so that a frozen browser cannot block the experiment."""
import multiprocessing
import os
import signal
import time
from pathlib import Path

import openai

from . import llm

TASK_SECONDS = int(os.environ.get("TASK_SECONDS", 900))


def _child(pipe, site, task, memory, max_steps, think):
    from . import agent, benchmark

    llm.THINK = think
    try:
        benchmark.setup(site)
        pipe.send(("done", agent.run_task(task, memory, max_steps, lambda step: pipe.send(("action", step)))))
    except openai.OpenAIError as e:
        pipe.send(("model error", f"{type(e).__name__}: {e}"))
    except BaseException as e:
        pipe.send(("crash", f"{type(e).__name__}: {str(e)[:200]}"))


def _stop(pid):
    """Stop a process and everything it started (the browser runs in separate groups)."""
    children = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            parent = int(stat.read_text().rpartition(")")[2].split()[1])
        except OSError:
            continue  # ended meanwhile
        children.setdefault(parent, []).append(int(stat.parent.name))
    family = [pid]
    for member in family:
        family += children.get(member, [])
    for member in family:
        try:
            os.kill(member, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _check_model():
    """If the model is what froze, stop everything instead of recording false failures."""
    llm.client().with_options(timeout=min(120, TASK_SECONDS), max_retries=0).chat.completions.create(
        model=llm.model_name(), messages=[{"role": "user", "content": "Say OK."}], max_tokens=5)


def run_with_limit(site, task, memory, max_steps):
    """Return (run, last page). A task that takes too long is a failure, with reward 0."""
    context = multiprocessing.get_context("spawn")
    pipe, child_pipe = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(child_pipe, site, task, memory, max_steps, llm.THINK))
    start = time.time()
    process.start()
    child_pipe.close()
    steps = []
    try:
        while pipe.poll(max(0, start + TASK_SECONDS - time.time())):
            try:
                kind, value = pipe.recv()
            except EOFError:
                raise RuntimeError("the task's process stopped") from None
            if kind == "action":
                steps.append(value)
            elif kind == "done":
                return value
            elif kind == "model error":
                raise openai.OpenAIError(value)
            else:
                raise RuntimeError(value)
        _stop(process.pid)
        _check_model()
        if steps:
            steps[-1]["error"] = f"The task was stopped after {TASK_SECONDS} s."
        return {
            "task_id": task["task_id"],
            "template": task["intent_template_id"],
            "goal": task["intent"],
            "reward": 0.0,
            "seconds": round(time.time() - start, 1),
            "timed_out": True,
            "steps": steps,
        }, ""
    finally:
        if process.is_alive():
            _stop(process.pid)
        process.join()
