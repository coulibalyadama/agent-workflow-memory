"""The workflow memory: turns successful runs into workflows."""
import re

from . import prompts
from .llm import chat


def useful_steps(run):
    """Drop steps that failed or only scrolled/waited."""
    return [s for s in run["steps"] if not s["error"] and not re.match(r"(scroll|noop)\(", s["action"])]


def add_example(examples, run):
    """Keep the shortest successful run per task template. True if it changed."""
    steps, old = useful_steps(run), examples.get(run["template"])
    if not steps or (old and len(useful_steps(old)) <= len(steps)):
        return False
    examples[run["template"]] = run
    return True


def build_memory(examples, method, old_memory=""):
    examples_text = "\n\n".join(
        f"Query: {run['goal']}\nActions:\n"
        + "\n\n".join(
            f"<reason>\n{s['reason']}\n</reason>\n<action>\n{s['action']}\n</action>" for s in useful_steps(run)
        )
        for run in examples.values()
    )
    if method == "rule":
        return examples_text
    prompt = prompts.INDUCE.format(example=prompts.INDUCE_EXAMPLE, runs=examples_text)
    workflows = chat([{"role": "user", "content": prompt}], max_tokens=2048)
    return workflows if "<action>" in workflows else old_memory
