"""The agent: reads a page, chooses an action, and solves one task in the browser."""
import re
import time
from functools import cache

from . import prompts
from .llm import chat, chat_with_page


@cache
def action_set():
    from browsergym.core.action.highlevel import HighLevelActionSet

    return HighLevelActionSet(["chat", "infeas", "bid", "nav"], multiaction=True, demo_mode="off")


def to_browser_code(action):
    # BrowserGym gives a click 0.5 s, including the loading of the next page. On slower pages
    # it reports an error although the click worked, which misleads the model.
    return action_set().to_python_code(action).replace("timeout=500", "timeout=5000")


def page_text(obs):
    from browsergym.utils.obs import flatten_axtree_to_str

    tree = flatten_axtree_to_str(obs["axtree_object"])
    # The browser repeats every text as InlineTextBox lines: about a quarter of the page.
    lines = [line for line in tree.split("\n") if not line.lstrip().startswith("InlineTextBox ")]
    return f"URL: {obs['url']}\n" + "\n".join(lines)


def parse(reply):
    """Read <reason> and <action> from a reply; raise ValueError if unusable."""
    found = {
        tag: "\n".join(re.findall(rf"<{tag}>(.*?)</{tag}>", reply, re.S)).strip()
        for tag in ("reason", "action")
    }
    action = re.sub(r"^```\w*\n?|\n?```$", "", found["action"]).strip()
    if not action:
        raise ValueError("The answer has no <action>...</action> block.")
    try:
        action_set().to_python_code(action)
    except Exception as e:
        raise ValueError(f"Invalid action: {e}") from e
    return found["reason"], action


def choose_action(goal, page, steps, memory):
    """Ask for the next action, giving the model two chances to fix a bad answer."""
    # The part that stays the same comes first, so the server can reuse its cache.
    system = prompts.AGENT.format(actions=action_set().describe(with_long_description=False))
    if memory:
        system += prompts.MEMORY.format(memory=memory)
    history = "\n".join(
        f"{i}. On {s['url']}\n{s['reason'][:400]}\n{s['action']}" + (f"\nERROR: {s['error'][:300]}" if s["error"] else "")
        for i, s in enumerate(steps, 1)
    )

    def build(short_page):
        user = prompts.STEP.format(goal=goal, history=history or "(none)", page=short_page)
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    messages, reply = chat_with_page(build, page)
    for attempt in range(3):
        try:
            return parse(reply)
        except ValueError as e:
            if attempt < 2:
                messages += [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": f"{e}\nAnswer again in the required format."},
                ]
                reply = chat(messages)
    return None


def wait_for_lists(env):
    """Read a page only once its lists are loaded: Shopping and CMS fetch them after the page itself."""
    browser = env.unwrapped
    wait_dom = browser._wait_dom_loaded

    def wait():
        wait_dom()
        try:
            browser.page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass  # a page that never stops loading: read it as it is

    browser._wait_dom_loaded = wait


def run_task(task, memory, max_steps, on_action=lambda step: None):
    import gymnasium as gym
    import browsergym.webarena  # noqa: F401  (registers the tasks)

    env = gym.make(
        f"browsergym/webarena.{task['task_id']}",
        disable_env_checker=True,
        viewport={"width": 1500, "height": 1280},
        slow_mo=0,  # BrowserGym's default waits 1 s after every browser operation
        action_mapping=to_browser_code,
    )
    if task["sites"] != ["reddit"]:  # Reddit pages arrive complete
        wait_for_lists(env)
    steps, reward, start = [], 0.0, time.time()
    try:
        obs, _ = env.reset()
        for _ in range(max_steps):
            choice = choose_action(task["intent"], page_text(obs), steps, memory)
            if choice is None:
                break
            steps.append({"url": obs["url"], "reason": choice[0], "action": choice[1], "error": ""})
            on_action(steps[-1])
            obs, reward, done, _, _ = env.step(choice[1])
            steps[-1]["error"] = obs["last_action_error"]
            if done:
                break
        return {
            "task_id": task["task_id"],
            "template": task["intent_template_id"],
            "goal": task["intent"],
            "reward": float(reward),
            "seconds": round(time.time() - start, 1),
            "steps": steps,
        }, page_text(obs)
    finally:
        env.close()
