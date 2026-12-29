# AWM on WebArena, with a local Qwen3.5-9B

A short rewrite of the WebArena part of
[Agent Workflow Memory](https://github.com/zorazrw/agent-workflow-memory). No OpenAI key needed.

For each task, in order:

1. **Solve:** the agent reads the page as text and acts in a real browser.
2. **Judge:** the model decides whether the run succeeded, without seeing the real score.
3. **Learn:** successful runs become workflows, which are added to the prompt for the next tasks.

| File | Purpose |
|---|---|
| `run.py` | the command to launch: options and main loop (solve, judge, learn) |
| `workflow_agent/agent.py` | the agent: chooses actions and solves one task in the browser |
| `workflow_agent/judge.py` | the judge: decides whether a run succeeded |
| `workflow_agent/memory.py` | the memory: turns successful runs into workflows |
| `workflow_agent/benchmark.py` | the benchmark: site addresses, official scorer, task list |
| `workflow_agent/results.py` | the results: summary table, AWM against the baseline |
| `workflow_agent/llm.py` | calls to the model server |
| `workflow_agent/prompts.py` | all prompts |
| `slurm/` | scripts for a Slurm cluster, and the Reddit site without Docker |
| `reddit.sh` | starts a clean copy of the Reddit site (Docker) |
| `tests/` | end-to-end tests with a fake site and a fake model |

## Setup

Use Python 3.10 to 3.12 (3.13 failed to install one dependency).

```bash
pip install -r requirements.txt
```

```bash
playwright install chromium
```

**Model server, 24 GB GPU (vLLM):**

```bash
vllm serve Qwen/Qwen3.5-9B --port 8000 --max-model-len 32768 --language-model-only
```

**Model server, 8 to 12 GB GPU (llama.cpp, 4-bit):**

```bash
llama-server -hf unsloth/Qwen3.5-9B-GGUF:Q4_K_M -c 32768 -np 1 -ngl 99 --port 8000
```

Any other OpenAI-compatible server works too: set `LLM_BASE_URL` and `LLM_MODEL`.

## Run the experiment

The tasks change the website, so **run `./reddit.sh` before each of the two runs**.

```bash
export WA_REDDIT=http://localhost:9999
```

Baseline, without memory:

```bash
./reddit.sh && python run.py --memory none
```

AWM:

```bash
./reddit.sh && python run.py --memory lm
```

Compare:

```bash
python run.py --report
```

This prints the averages and the gain of AWM over the baseline, and saves the comparison in
`results/comparison.json`: gain, tasks won and lost, p-value (below 0.05: unlikely to be luck), steps,
and how the gain evolves as tasks go by. Only tasks finished by both runs are compared.

If a run stops, start the same `python run.py` command again, **without** `./reddit.sh`: it continues
where it stopped. Try `--limit 5` first. Results are in `results/<run>/`: `tasks.jsonl` has every step,
`memory.txt` has the learned workflows.

## On a Slurm cluster (P100)

One job runs everything on one P100 node: the Reddit site (with Apptainer: no Docker, no administrator
rights), Qwen (8-bit, with llama.cpp: the P100 is too old for vLLM) and the agent. Modules and folders are
in `slurm/config.sh`. Submit from the project folder.

Install, **once** (needs about 17 GB in your home folder):

```bash
sbatch slurm/setup.sbatch
```

Try 5 tasks:

```bash
sbatch slurm/awm.sbatch --memory none --limit 5 --name trial
```

Then the baseline and AWM. You can submit both at once; they run one after the other:

```bash
sbatch slurm/awm.sbatch --memory none
```

```bash
sbatch slurm/awm.sbatch --memory lm
```

Each job starts with a clean site and deletes it at the end. If a job reaches its time limit, submit the
same command again: finished tasks are kept, but the site is clean again, without the changes made by the
earlier tasks.

## Options

| Option | Meaning |
|---|---|
| `--memory none / lm / rule` | baseline / the model writes workflows / keep whole successful runs, with no extra model call |
| `--judge gt` | learn from the real score. This is cheating: use it only as an upper bound |
| `--think` | Qwen's thinking mode: slower, may be more accurate |
| `--max-steps` | steps per task (default 10, as in the original code) |
| `--website` | another WebArena site; set `WA_SHOPPING`, `WA_GITLAB`, ... |

## Differences from the original code

These apply to the baseline and to AWM alike, so comparing the two is fair. Don't compare the
numbers directly with the paper's GPT-4 results.

- The judge's verdicts reach the memory. In the original `pipeline.py`, the judge and `induce_prompt.py` use different file names by default, so they don't.
- Memory starts empty. The original ships with example solutions already filled in.
- Pages are text only; no screenshots. Repeated text is removed, and only the middle of very long pages is cut.
- The Reddit site is the smaller official image from WebArena-Verified (4.6 GB instead of about 50 GB).
- The agent can also open a URL, go back, and report a task as impossible.
- The agent sees its earlier reasoning, not only its earlier actions.
- The judge reads the final page, not only the agent's last thought.
- Memory keeps the shortest success per task template, and is rebuilt only when that changes.
- Where WebArena's scorer calls GPT-4 (2 of the 106 Reddit tasks, 118 of all 812), the local model answers instead.
- Only tasks that use a single website are run (106 for Reddit).

Tasks run one at a time on purpose: BrowserGym lists each Reddit task as depending on the one before it.

## Tests

```bash
pip install pytest && python -m pytest tests
```
