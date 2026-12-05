# COMP 480/580 Assignment 2: MinHash for Efficient Agent Trajectories

Yin Min Thant (yt52)

MinHash-based task-level and content-level reuse for the Spartacus agent, evaluated with
`gemini-3.5-flash-lite` on 8 datasets: tickets, bugs, docs, citations, hosts, configs, code and
revisions.

## Files

| File | What it does |
|---|---|
| `minhash.py` | MinHash and LSH: three-word shingles, 128 hash functions, banded LSH index |
| `policy.py` | Task-level reuse: decides whether an incoming task can reuse a verified answer |
| `content.py` | Content-level reuse: replaces repeated or near-duplicate tool outputs with an exact diff |
| `experiments/run_agent.py` | Runs Spartacus on the tasks in one of the four configurations and grades each answer with the dataset's `verify.py` |
| `experiments/evaluate.py` | Builds the tables and plots from the saved runs |
| `results/runs/` | One JSON record per task and configuration from the runs in the report |
| `results/*.png`, `results/summary.csv` | The plots and the results table |
| `results/log_full_<configuration>.txt` | One line per task (pass/fail, reuse, requests, tool calls, tokens, time) for each configuration |

Spartacus, the datasets and the verifiers are not modified.

## Setup

1. Put the assignment repository and the Spartacus harness next to the code. They are not
   included in this repository:

   ```
   comp580-assignment2/
   ├── minhash.py
   ├── policy.py
   ├── content.py
   ├── experiments/
   ├── results/
   ├── Assignment2_COMP_580-main/   # assignment repo (datasets + verifiers), unchanged
   └── Spartacus-main/              # https://github.com/sahiljoshi515/Spartacus, unchanged
   ```

2. Python 3.12. The code uses only the standard library, plus `matplotlib` for the plots:

   ```sh
   pip install matplotlib
   ```

3. A Gemini API key, either as an environment variable:

   ```sh
   export GEMINI_API_KEY=...              # PowerShell: $env:GEMINI_API_KEY="..."
   ```

   or in Spartacus' key file `~/.config/spartacus/env` as a line `GEMINI_API_KEY=...`.

## Reproducing the experiments

Run from the repository root. Each command runs every incoming task of the 8 datasets
(420 tasks: 70 tickets, 60 bugs, 60 docs, 70 citations, 40 each for hosts, configs, code and
revisions):

```sh
cd experiments
python run_agent.py --pass baseline --limit 0 --workers 4   # Spartacus without MinHash
python run_agent.py --pass task     --limit 0 --workers 8   # task-level reuse only
python run_agent.py --pass content  --limit 0 --workers 4   # content-level reuse only
python run_agent.py --pass combined --limit 0 --workers 8   # both
cd ..
python experiments/evaluate.py
```

`evaluate.py` prints the results table and writes:

- `results/summary.csv`: accuracy, reused tasks, model requests, tool calls, input tokens and time,
  per dataset and configuration
- `results/tradeoff.png`: efficiency vs correctness
- `results/threshold_sweep.png`: impact of the similarity threshold
- `results/per_dataset.png`: input tokens and accuracy per dataset
- `results/overhead.png`: MinHash overhead vs time saved

Notes:

- A finished task is saved in `results/runs/<configuration>/<dataset>/<tid>.json` and is never run
  again. The records from the report are included, so `python experiments/evaluate.py` alone
  reproduces the report's tables and plots without any API calls. To rerun everything from
  scratch, delete `results/runs/` first.
- `--limit N` runs only the first N incoming tasks of each dataset, and `--datasets tickets hosts ...`
  limits the datasets. If you change `--limit`, set `TASKS_PER_DATASET` in `evaluate.py` to the same
  number (`None` = every task).
- In `task` and `combined`, `--workers` is the number of datasets run in parallel. Within a dataset,
  tasks run in order so that a task can reuse the verified answer of an earlier one.
- The threshold plot replays the 420 tasks through `policy.py` at thresholds 0 to 1, using the
  baseline runs for tasks that are not reused. It needs no extra agent runs.
- `run_agent.py` gives Spartacus a `bash` tool that runs through the system's `bash`, with the same
  name, schema and output cap as Spartacus' own. On Windows, Spartacus' `bash` runs through
  `cmd.exe`, which breaks the multi-line commands the model writes. All four configurations use the
  same tool. It also lets Spartacus' HTTP retry loop retry 8 times instead of 5, for rate limits.
- The agent runs at temperature 0.4 (the Spartacus default), so repeated runs differ slightly.

## How the three files fit the harness

Neither optimization needs changes to Spartacus.

**Task-level reuse** runs before the agent starts:

```python
import policy as P

pol = P.new_policy()                                   # dataset is inferred from the path
P.load_history(pol, "<dataset>/env/history.jsonl")     # indexes history, calibrates the threshold

decision = P.lookup(pol, task)                         # task = the parsed task.json
if decision["reuse"]:
    answer = decision["answer"]                        # write to answer.json, no agent run
else:
    answer = run_agent(task)
    P.record_result(pol, task, answer, verified)       # indexed only if verify.py passed it
```

`P.solve(pol, task, run_agent, verify)` does the same in one call.

**Content-level reuse** wraps the agent's reading tools through `Harness(extra_tools=...)`. A tool
with the same name replaces the built-in one:

```python
import content
from spartacus import Harness, tools

cache = content.new_cache()                            # one cache per task
wrapped = []
for t in tools.core_tools(workdir):
    if t.name in ("read_file", "grep", "list_files", "bash"):
        wrapped.append(tools.Tool(t.name, t.spec, content.wrap_tool(cache, t.run, t.name)))
agent = Harness(workdir, model="gemini-3.5-flash-lite", extra_tools=wrapped)
```

`policy.py` and `content.py` only import `minhash.py`, so the three files work together from one
folder. No code reads the datasets' `hidden/` folders; only the provided `verify.py` does.
