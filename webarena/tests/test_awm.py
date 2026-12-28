"""End-to-end tests: real browser and official WebArena scorer, fake website and fake model."""
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import fake_reddit  # noqa: E402
from workflow_agent import agent, llm, memory, results  # noqa: E402


def find(pattern, page):
    match = re.search(rf"\[(\w+)\] {pattern}", page)
    return match and match.group(1)


def scripted_answer(messages):
    """Solves the 'change my bio' tasks, with one badly formatted answer on the way."""
    text = messages[-1]["content"]
    if "expert in evaluating" in messages[0]["content"]:
        return "Thoughts: looks good\nStatus: success"
    if "extract the common workflows" in text:
        return "Workflow 1: Edit bio\n<reason>open editor</reason>\n<action>\nclick('edit-id')\n</action>"
    if "Showerthoughts" in text or "Worcester" in text:
        return "<reason>None.</reason><action>send_msg_to_user('0')</action>"
    if box := find("textbox 'Biography'", text):
        bio = re.search(r'bio to "(.*?)"', text).group(1)
        return f"<reason>Fill it.</reason>\n<action>\nfill('{box}', '{bio}')\nclick('{find("button 'Save'", text)}')\n</action>"
    if link := find("link 'Edit biography'", text):
        return f"<reason>Open the editor.</reason><action>click('{link}')</action>"
    if len(messages) == 2:
        return "I will open the profile."  # no <action>: must be asked again
    return f"<reason>Open the profile.</reason><action>click('{find("link 'Marvels", messages[1]['content'])}')</action>"


class Model(BaseHTTPRequestHandler):
    requests, max_chars = [], 10**9

    def log_message(self, *_):
        pass

    def send(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(200, {"object": "list", "data": [{"id": "fake", "object": "model", "created": 0, "owned_by": "x"}]})

    def do_POST(self):
        messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
        if sum(len(m["content"]) for m in messages) > Model.max_chars:
            return self.send(400, {"error": {"message": "exceeds the maximum context length"}})
        Model.requests.append(messages)
        message = {"role": "assistant", "content": scripted_answer(messages)}
        self.send(200, {"id": "1", "object": "chat.completion", "created": 0, "model": "fake",
                        "choices": [{"index": 0, "finish_reason": "stop", "message": message}]})


@pytest.fixture
def servers():
    Model.requests, Model.max_chars = [], 10**9
    both = [ThreadingHTTPServer(("127.0.0.1", 0), Model), fake_reddit.serve()]
    for s in both:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    env = {**os.environ, "LLM_BASE_URL": f"http://127.0.0.1:{both[0].server_port}/v1",
           "WA_REDDIT": f"http://127.0.0.1:{both[1].server_port}"}
    yield env
    for s in both:
        s.shutdown()


def run(env, cwd, *args):
    out = subprocess.run([sys.executable, ROOT / "run.py", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
    return out.returncode, out.stdout + out.stderr


def test_learns_and_resumes(servers, tmp_path):
    code, out = run(servers, tmp_path, "--tasks", "28", "399", "400")
    assert code == 0, out
    folder = tmp_path / "results/reddit-lm"
    runs = results.load_runs(folder)
    assert [r["reward"] for r in runs] == [1.0, 1.0, 1.0], out  # official scorer agrees
    assert "Edit bio" in (folder / "memory.txt").read_text()
    agent_prompts = [m for m in Model.requests if "solve a web task" in m[0]["content"]]
    assert "Workflows from earlier" not in agent_prompts[0][0]["content"]  # starts empty
    assert "Edit bio" in agent_prompts[-1][0]["content"]  # later tasks see the workflow

    calls = len(Model.requests)
    code, out = run(servers, tmp_path, "--tasks", "28", "399", "400")
    assert code == 0 and len(Model.requests) == calls, out  # nothing is run twice
    code, out = run(servers, tmp_path, "--tasks", "28", "--max-steps", "3")
    assert code != 0 and "other settings" in out


def test_baseline_never_judges_or_learns(servers, tmp_path):
    code, out = run(servers, tmp_path, "--memory", "none", "--tasks", "399")
    assert code == 0, out
    assert results.load_runs(tmp_path / "results/reddit-none")[0]["reward"] == 1.0
    assert not (tmp_path / "results/reddit-none/memory.txt").exists()
    assert not any("expert in evaluating" in m[0]["content"] for m in Model.requests)


def test_long_page_is_shortened(servers, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", servers["LLM_BASE_URL"])
    llm.client.cache_clear(), llm.model_name.cache_clear()
    Model.max_chars = 9_000
    page = "[7] link 'MarvelsGrantMan136'\n" + "x" * 30_000
    assert agent.choose_action("Change bio", page, [], "")[1] == "click('7')"


def test_end_of_long_page_is_kept():
    page = "top\n" + "x" * 100_000 + "\n[9] link 'Edit biography'"
    short = llm.shorten(page, 1000)
    assert short.startswith("top") and short.endswith("'Edit biography'") and len(short) < 1100


def test_parse():
    assert agent.parse("<reason>r</reason><action>\n```\nclick('1')\n```\n</action>") == ("r", "click('1')")
    for bad in ("no tags", "<action></action>", "<action>explode('1')</action>"):
        with pytest.raises(ValueError):
            agent.parse(bad)


def test_examples_keep_shortest_and_skip_failed_steps():
    step = lambda action, error="": {"reason": "", "action": action, "error": error}
    long = {"template": 1, "goal": "long", "steps": [step("click('1')"), step("click('2')"), step("click('3')")]}
    short = {"template": 1, "goal": "short", "steps": [step("click('1')"), step("scroll(0, 5)"), step("click('9')", "bad")]}
    examples = {}
    assert memory.add_example(examples, long) and memory.add_example(examples, short)
    assert not memory.add_example(examples, long)
    text = memory.build_memory(examples, "rule")
    assert "short" in text and "click('9')" not in text and "scroll" not in text


def test_comparison_is_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(results, "RESULTS", tmp_path)
    # 40 common tasks: both succeed on 0-4, AWM wins 15 (10-24), loses 5 (5-9). Task 99 is in one run only.
    wins = {"none": set(range(10)), "lm": {*range(5), *range(10, 25)}}
    for mode, solved in wins.items():
        folder = tmp_path / f"reddit-{mode}"
        folder.mkdir()
        config = {"model": "m", "website": "reddit", "memory": mode, "max_steps": 10, "think": False}
        (folder / "config.json").write_text(json.dumps(config))
        ids = [*range(40)] + ([99] if mode == "lm" else [])
        rows = [{"task_id": i, "reward": float(i in solved), "seconds": 1, "judged": None,
                 "steps": [0] * (4 if mode == "none" else 3)} for i in ids]
        (folder / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    results.report()
    result = json.loads((tmp_path / "comparison.json").read_text())["reddit-lm vs reddit-none"]
    assert (result["success_baseline"], result["success_awm"], result["gain_points"]) == (25, 50, 25)
    assert result["gain_relative_percent"] == 100 and result["p_value"] == 0.0414
    assert result["tasks_won"] == [*range(10, 25)] and result["tasks_lost"] == [*range(5, 10)]
    assert result["steps_when_both_succeed"] == {"baseline": 4, "awm": 3}
    assert result["gain_after_n_tasks"] == {"10": -50, "20": 25, "30": 33.3, "40": 25}
    assert "1 tasks are in only one" in capsys.readouterr().out
