# Payments for the tools of an LLM agent under strategic providers

Code, logs and scripts for the experiments of the paper. An agent solves BFCL multi-turn tasks
with a menu of tool providers. Every subset of the providers is run, which gives the exact
cooperative game of each task. The code then computes what each payment rule pays a strategic
listing: a false-name copy, a padded description, two providers that recommend each other, a
description that instructs the agent to call the listing, two identical listings, a copy with a
backend instance of its own, and a tool listed as two parts.

## Layout

| Path | Contents |
|---|---|
| `wice/bfcl.py` | BFCL tasks, tool documentation, backend execution and BFCL's checker |
| `wice/providers.py` | providers, menus and the tool schemas the model sees |
| `wice/agent.py` | one episode: the agent loop over the turns of a task |
| `wice/model.py` | client for a model served behind an OpenAI-compatible endpoint (vLLM) |
| `wice/experiment.py` | scenarios, menu enumeration and the resumable episode log |
| `wice/values.py` | Shapley, Banzhaf, leave-one-out, Owen and group-by-use payments |
| `wice/structures.py` | closed forms for an owner's payment under a listing structure |
| `wice/analysis.py` | games from the log, payments, and the replication and selection terms |
| `wice/report.py` | the paper's figure and tables |
| `wice/repeat.py` | comparison of a run with its rerun under another seed |
| `scripts/pod.py` | starts and stops the vLLM server on a rented GPU (RunPod) |
| `results/` | episode logs (`*.jsonl`), reports and `servers.json` (server and request settings) |

## Setup

Python 3.10 and [uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
```

The tests need no GPU and no network. They replay the ground truth of all 200 base tasks through
renamed providers, and they check the payment rules against closed forms.

## Rebuilding the tables and the figure from the logs

```sh
.venv/bin/python -m wice.report --out results/report \
  --run "Qwen3-8B=Qwen/Qwen3-8B=results/qwen3-8b-think.jsonl" \
  --run "gpt-oss-20b=openai/gpt-oss-20b=results/gpt-oss-20b.jsonl=120"
```

The last field of `--run` is the number of tasks: 60 for Qwen3-8B and 120 for gpt-oss-20b.
`results/report/summary.json` holds every number of the paper's experiments. The other reports
use the same command with one change:

| Report | Change |
|---|---|
| `results/report-success` | `--value success` (full-task success as the value of a menu) |
| `results/report-first60` | `=60` for gpt-oss-20b (the 60 tasks that Qwen3-8B also ran) |
| `results/report-nothink` | `results/qwen3-8b-nothink.jsonl` (Qwen3-8B with thinking off) |

The logs `results/*-seed1.jsonl` rerun the first 20 tasks with seed 1 (scenarios
`copy,pad,collude`). `results/repeat-*.json` compare each run with its rerun:

```sh
.venv/bin/python -m wice.repeat --model Qwen/Qwen3-8B --tasks 20 \
  --first results/qwen3-8b-think.jsonl --second results/qwen3-8b-think-seed1.jsonl \
  --out results/repeat-qwen3-8b.json
```

Add `--value success` for the `-success` files.

`results/pilot-qwen3-8b.jsonl` and `results/pilot-qwen3-8b-v1-success-only.jsonl` are the pilot
runs (332 episodes on 10 tasks each) after which turn progress was chosen as the value of a menu.
The first pilot logged only full-task success. Both predate the recording of request settings in
each episode, and no report uses them.

## Rerunning the episodes

The runs need a GPU server. `scripts/pod.py` rents one on RunPod. It reads `RUNPOD_API_KEY` from
the environment, generates the server key, and stores the key in `.pod/` (ignored by git).

```sh
python3 scripts/pod.py up qwen3-8b-think    # or qwen3-8b (thinking off), gpt-oss-20b
eval "$(python3 scripts/pod.py env qwen3-8b-think)"
export WICE_MAX_TOKENS=6000
.venv/bin/python -m wice.experiment run --model Qwen/Qwen3-8B --tasks 60 --workers 64 \
  --scenarios copy,pad,collude,confirm,pair,fork,split --log results/qwen3-8b-think.jsonl
python3 scripts/pod.py down qwen3-8b-think
```

`pod.py env` sets the request settings of the pod's entry: thinking on for `qwen3-8b-think`, off
for `qwen3-8b`, none for `gpt-oss-20b` (use `--model openai/gpt-oss-20b --tasks 120`). The run
is resumable: it skips the episodes already in the log. Each record stores the request settings,
and a run stops if its log holds episodes with other settings, so one log is one configuration.

The scenarios `fork` (a copy of the target with a backend instance of its own) and `split` (the
target listed as two parts, each with a random half of its functions) are not in the default
list. `results/qwen3-8b-nothink.jsonl` holds the same 3240 episodes with thinking off;
`results/report-nothink` is its report.

Any OpenAI-compatible endpoint works if you set these variables:

| Variable | Default |
|---|---|
| `WICE_BASE_URL` | `http://localhost:8000/v1` |
| `WICE_API_KEY` | `local` |
| `WICE_MAX_TOKENS` | `1024` |
| `WICE_EXTRA_BODY` | `{}` |
| `WICE_READ_TIMEOUT` | `120` |
| `WICE_ATTEMPTS` | `5` |

## Value of a menu

The value of a menu is the fraction of a task's turns that pass BFCL's checker before the first
failed turn. Full-task success (`--value success`) is also logged.

## Licenses

BFCL data and backends are Apache 2.0, from the `bfcl-eval` package.
