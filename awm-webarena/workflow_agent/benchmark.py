"""The WebArena benchmark: site addresses, official scorer and task list."""
import importlib.resources
import json
import os
import sys

from .llm import chat

SITES = ["shopping", "shopping_admin", "reddit", "gitlab", "map"]


def setup(site):
    """Point BrowserGym at the site and the official scorer at the local model."""
    url = os.environ.get(f"WA_{site.upper()}")
    if not url:
        sys.exit(f"Set WA_{site.upper()} to the site's address, e.g. export WA_REDDIT=http://localhost:9999")
    for name in ["SHOPPING", "SHOPPING_ADMIN", "REDDIT", "GITLAB", "WIKIPEDIA", "MAP", "HOMEPAGE"]:
        # WebArena wants every address, even for sites that are not used.
        os.environ.setdefault(f"WA_{name}", f"http://{name.lower().replace('_', '-')}.invalid")
        os.environ[name] = os.environ[f"WA_{name}"]

    from webarena.evaluation_harness import helper_functions

    # A few tasks are scored by GPT-4 in WebArena; use the local model instead.
    helper_functions.generate_from_openai_chat_completion = lambda messages, **_: chat(messages, 768)
    score_only_answers()


def score_only_answers():
    """BrowserGym scores after every action, with "whatever" as the answer when the agent has not answered yet.
    The model that scores can accept it, which ends the task with a false success: score such steps 0."""
    from webarena.browser_env.actions import ActionTypes
    from webarena.evaluation_harness.evaluators import StringEvaluator

    official = StringEvaluator.__call__
    if getattr(official, "only_answers", False):
        return

    def score(self, trajectory, *args, **kwargs):
        if trajectory[-1]["action_type"] != ActionTypes.STOP:
            return 0.0
        return official(self, trajectory, *args, **kwargs)

    score.only_answers = True
    StringEvaluator.__call__ = score


def load_tasks(site):
    import webarena

    tasks = json.loads(importlib.resources.files(webarena).joinpath("test.raw.json").read_text())
    return [t for t in tasks if t["sites"] == [site]]
