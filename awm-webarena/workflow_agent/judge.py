"""The judge: decides whether a run succeeded, so that AWM can learn from it."""
import ast
import re

from . import prompts
from .llm import chat_with_page


def response(action):
    """What the agent told the user in its last action, if anything."""
    try:
        calls = [n for n in ast.walk(ast.parse(action)) if isinstance(n, ast.Call)]
        for call in calls:
            if call.func.id == "send_msg_to_user":
                return str(ast.literal_eval(call.args[0]))
            if call.func.id == "report_infeasible":
                return f"This task is not possible. {ast.literal_eval(call.args[0])}"
    except (SyntaxError, ValueError, AttributeError, IndexError):
        pass
    return "None"


def judge(run, page):
    """Does the model think the run succeeded? Never looks at the real score. Returns (verdict, explanation)."""
    if not run["steps"]:
        return False, ""
    last = run["steps"][-1]
    actions = "\n".join(f"{i}. {s['action']}" for i, s in enumerate(run["steps"], 1))

    def build(short_page):
        user = prompts.JUDGE_INPUT.format(goal=run["goal"], actions=actions, page=short_page,
                                           thought=last["reason"], response=response(last["action"]))
        return [{"role": "system", "content": prompts.JUDGE}, {"role": "user", "content": user}]

    _, reply = chat_with_page(build, page)
    status = re.findall(r"status\W+(success|failure)", reply, re.I)
    return bool(status) and status[-1].lower() == "success", reply
