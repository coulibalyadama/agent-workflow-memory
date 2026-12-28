"""The judge: decides whether a run succeeded, so that AWM can learn from it."""
import re

from . import prompts
from .llm import chat_with_page


def judge(run, page):
    """Does the model think the run succeeded? Never looks at the real score."""
    if not run["steps"]:
        return False
    actions = "\n".join(f"{i}. {s['action']}" for i, s in enumerate(run["steps"], 1))

    def build(short_page):
        user = prompts.JUDGE_INPUT.format(goal=run["goal"], actions=actions, page=short_page)
        return [{"role": "system", "content": prompts.JUDGE}, {"role": "user", "content": user}]

    _, reply = chat_with_page(build, page)
    status = re.findall(r"status\W+(success|failure)", reply, re.I)
    return bool(status) and status[-1].lower() == "success"
