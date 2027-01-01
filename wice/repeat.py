"""Run-to-run variation: the same menus run twice, with two seeds.

    python -m wice.repeat --model openai/gpt-oss-20b --tasks 20 \
        --first results/gpt-oss-20b.jsonl --second results/gpt-oss-20b-seed1.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np

from wice.analysis import episode_value, game, load
from wice.experiment import SCENARIOS, select_tasks
from wice.values import shapley


def menu_key(record: dict) -> str:
    """The signature without the model and seed: names alone do not identify a menu, because
    scenarios share names and differ in descriptions."""
    _, _, task, providers = json.loads(record["signature"])
    return json.dumps([task, providers])


def compare(
    first: dict, second: dict, model: str, n_tasks: int, seeds=(0, 1), value: str = "progress"
) -> dict:
    by_menu = [
        {menu_key(r): episode_value(r, value) for r in log.values()} for log in (first, second)
    ]
    common = [k for k in by_menu[1] if k in by_menu[0]]
    diff = np.array([by_menu[0][k] - by_menu[1][k] for k in common])
    variant = []
    # What r adds to the value of the full menu, v(N) - v(N without r), on each seed.
    gain = {scenario: [[], []] for scenario in SCENARIOS}
    for task in select_tasks(n_tasks):
        for scenario in SCENARIOS:
            games = [
                game(log, model, seed, task, scenario, value)
                for log, seed in zip((first, second), seeds)
            ]
            if any(g is None for g in games):
                continue
            values = [shapley(g[0])[-1] for g in games]
            variant.append(values[0] - values[1])
            n = len(games[0][0]).bit_length() - 1
            for k, (v, _) in enumerate(games):
                gain[scenario][k].append(v[-1] - v[(1 << (n - 1)) - 1])
    return {
        "menus": len(common),
        "identical_value_fraction": float(np.mean(diff == 0)),
        "mean_abs_value_difference": float(np.abs(diff).mean()),
        "mean_abs_shapley_of_r_difference": float(np.abs(np.array(variant)).mean()),
        "gain_of_full_menu": {
            scenario: {"tasks": len(a), "first": float(np.mean(a)), "second": float(np.mean(b))}
            for scenario, (a, b) in gain.items()
            if a
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--value", choices=("progress", "success"), default="progress")
    args = parser.parse_args()
    result = compare(load(args.first), load(args.second), args.model, args.tasks, value=args.value)
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
