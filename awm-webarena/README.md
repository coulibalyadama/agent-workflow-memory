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
| `workflow_agent/runner.py` | runs each task in its own process; a task that freezes is stopped after 15 minutes (`TASK_SECONDS`) and scored 0 |
| `workflow_agent/judge.py` | the judge: decides whether a run succeeded |
| `workflow_agent/memory.py` | the memory: turns successful runs into workflows |
| `workflow_agent/benchmark.py` | the benchmark: site addresses, official scorer, task list |
| `workflow_agent/results.py` | the results: summary table, AWM against the baseline |
| `workflow_agent/llm.py` | calls to the model server |
| `workflow_agent/prompts.py` | all prompts |
| `slurm/` | one job file per site for a Slurm cluster |
| `tests/` | end-to-end tests with a fake site and a fake model |

## Results

Success rate of Qwen3.5-9B (8-bit) on the 475 single-website tasks of three WebArena sites, one run each:

| Site | Tasks | Without AWM | With AWM | Gain (points) | Won / lost | p |
|---|---|---|---|---|---|---|
| Reddit | 106 | 37.7% | **53.8%** | +16.0 | 23 / 6 | 0.002 |
| CMS | 182 | 32.4% | **40.1%** | +7.7 | 29 / 15 | 0.049 |
| Shopping | 187 | 37.4% | **41.7%** | +4.3 | 19 / 11 | 0.20 |
| **All** | **475** | **35.6%** | **43.8%** | **+8.2** | **71 / 32** | **0.0002** |

- AWM helps clearly on Reddit and overall. The gain is fragile on CMS and not significant on Shopping.
- The number of steps does not go down: about 6 per task in both cases.
- The judge agrees with the real score for 67% of the tasks, so AWM also learns from some failed runs.
- The p-values are a little optimistic, because many tasks look alike.
- Ten CMS tasks (four without AWM, six with it) were run once more after a browser crash or freeze. The six with
  AWM used the final memory. Task 111 froze again without AWM and counts as a failure.

## Run on a Slurm cluster

There is one file per site: `slurm/reddit.sbatch`, `slurm/cms.sbatch` and `slurm/shopping.sbatch`. Each job runs
everything on one V100 node: the site (with Apptainer: no Docker, no administrator rights), Qwen (llama.cpp) and
the agent. The partition, modules and folders are at the top of each file.

Submit from the project folder. Try 5 tasks first:

```bash
sbatch slurm/reddit.sbatch --memory none --limit 5 --name test-reddit
```

Then the baseline and AWM:

```bash
sbatch slurm/reddit.sbatch --memory none
```

```bash
sbatch slurm/reddit.sbatch --memory lm
```

Do the same with `cms.sbatch` and `shopping.sbatch`. You can submit everything at once: jobs of one site run one
after the other, and different sites run at the same time.

Follow a job (the number is the one that `sbatch` prints):

```bash
tail -F awm-reddit_NUMBER.out
```

Compare, when the jobs are finished:

```bash
module load python/3.11.13 && source ~/envs/awm/bin/activate && python3 run.py --report
```

**Good to know**

- The first job installs what is missing in your home folder: Python packages, browser, llama.cpp, Qwen (9.5 GB)
  and its site (Reddit 4.6 GB, CMS 1.2 GB, Shopping 5.4 GB).
- A full run took between 2 and 5 hours per site.
- **If a job stops, submit the same command again.** Finished tasks are kept, but the site is clean again, without
  the changes made by the earlier tasks.
- A task that crashes is not recorded, so it runs again with the same command. A task that freezes is recorded with
  score 0 and `"timed_out": true`: remove its line from `tasks.jsonl` to run it again. Do it for both runs.
- Do not change the code while a job is running: every task reads the files again.
- `shopping_admin` is WebArena's name for CMS. Its results are in `results/cms-none` and `results/cms-lm`.

## Results files

Each run has its folder, `results/<run>/`:

| File | Content |
|---|---|
| `tasks.jsonl` | one line per task: score, judge's verdict and explanation, and every step |
| `memory.txt` | the workflows learned so far (AWM only) |
| `config.json` | the settings; a run with other settings needs another `--name` |

`--report` also saves `results/comparison.json`: gain, tasks won and lost, p-value (below 0.05: unlikely to be
luck), steps, and how the gain evolves as tasks go by. Only tasks finished by both runs are compared.

## Run without a cluster (Reddit)

You need Python 3.10 to 3.12, Docker and a GPU.

```bash
pip install -r requirements.txt && playwright install chromium
```

Start Qwen, with vLLM (24 GB GPU):

```bash
vllm serve Qwen/Qwen3.5-9B --port 8000 --max-model-len 32768 --language-model-only
```

or with llama.cpp (8 to 12 GB GPU, 4-bit):

```bash
llama-server -hf unsloth/Qwen3.5-9B-GGUF:Q4_K_M -c 32768 -np 1 -ngl 99 --port 8000
```

Any other OpenAI-compatible server works too: set `LLM_BASE_URL` and `LLM_MODEL`.

Start a clean site. The tasks change it, so **do this before each of the two runs**, and wait until
http://localhost:9999 answers:

```bash
docker rm -f awm-reddit; docker run --name awm-reddit -p 127.0.0.1:9999:80 -d am1n3e/webarena-verified-reddit:0.1.0
```

Run the baseline, then AWM after restarting the site:

```bash
WA_REDDIT=http://localhost:9999 python run.py --memory none
```

```bash
WA_REDDIT=http://localhost:9999 python run.py --memory lm
```

If a run stops, start the same `python run.py` command again, without restarting the site.

## Options

| Option | Meaning |
|---|---|
| `--memory none / lm / rule` | baseline / the model writes workflows / keep whole successful runs, with no extra model call |
| `--judge gt` | learn from the real score. This is cheating: use it only as an upper bound |
| `--think` | Qwen's thinking mode: slower, may be more accurate |
| `--max-steps` | steps per task (default 10, as in the original code) |
| `--limit`, `--tasks` | only the first N tasks / only these task numbers |
| `--name` | name of the results folder |
| `--website` | the WebArena site; the job files set it |

## Differences from the original code

The baseline and AWM share the same agent, sites and scorer, so comparing the two is fair. Don't compare the
numbers directly with the paper's GPT-4 results.

- The judge's verdicts reach the memory. In the original `pipeline.py`, the judge and `induce_prompt.py` use different file names by default, so they don't.
- Memory starts empty. The original ships with example solutions already filled in.
- Pages are text only; no screenshots. Repeated text is removed, and only the middle of very long pages is cut.
- The sites are the smaller images from WebArena-Verified.
- The agent can also open a URL, go back, and report a task as impossible.
- The agent sees its earlier reasoning, not only its earlier actions.
- The judge reads the final page, as well as the agent's last thought and response. Its explanation is saved as `judge_said`.
- Memory keeps the shortest success per task template, and is rebuilt only when that changes.
- Where WebArena's scorer calls GPT-4 (2 Reddit, 26 CMS and 34 Shopping tasks), the local model answers instead. It is called only when the agent has answered: BrowserGym otherwise scores a placeholder, which can give false successes.
- On Shopping and CMS, the agent waits until the page's lists are loaded.
- Only tasks that use a single website are run. GitLab was not tried: its image is large (22 GB). The map needs about 60 GB of extra data.

Tasks run one at a time on purpose: BrowserGym lists each Reddit task as depending on the one before it.

## Tests

```bash
pip install pytest && python -m pytest tests
```
