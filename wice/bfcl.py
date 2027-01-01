"""Access to the BFCL multi-turn tasks, tool documentation, execution and checker."""

import json
from dataclasses import dataclass
from importlib import resources

from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker

# Backends that run offline and are used by the base category.
BACKENDS = (
    "GorillaFileSystem",
    "MathAPI",
    "MessageAPI",
    "TwitterAPI",
    "TicketAPI",
    "TradingBot",
    "TravelAPI",
    "VehicleControlAPI",
)

CATEGORY = "multi_turn_base"
MAX_STEPS_PER_TURN = 20


@dataclass(frozen=True)
class Task:
    id: str
    turns: list  # list of lists of user messages
    initial_config: dict
    involved: tuple
    excluded: tuple
    ground_truth: list  # list (turns) of lists of call strings


def _data_file(*parts: str):
    return resources.files("bfcl_eval").joinpath("data", *parts)


def _read_jsonl(path) -> list:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_tasks() -> list:
    name = f"BFCL_v4_{CATEGORY}.json"
    rows = _read_jsonl(_data_file(name))
    answers = {r["id"]: r["ground_truth"] for r in _read_jsonl(_data_file("possible_answer", name))}
    return [
        Task(
            id=r["id"],
            turns=r["question"],
            initial_config=r["initial_config"],
            involved=tuple(r["involved_classes"]),
            excluded=tuple(r.get("excluded_function", [])),
            ground_truth=answers[r["id"]],
        )
        for r in rows
    ]


def load_docs(backend: str) -> list:
    return _read_jsonl(_data_file("multi_turn_func_doc", MULTI_TURN_FUNC_DOC_FILE_MAPPING[backend]))


def execute(calls: list, task: Task, backends: list, run_id: str) -> list:
    """Execute canonical call strings against the run's backend instances, which persist
    across calls with the same run_id."""
    results, _ = multi_turn_utils.execute_multi_turn_func_call(
        func_call_list=calls,
        initial_config=task.initial_config,
        involved_classes=list(backends),
        model_name=run_id,
        test_entry_id=task.id,
    )
    return results


def check(decoded: list, task: Task, run_id: str, turns: int | None = None) -> dict:
    """BFCL's multi-turn checker on the canonical calls that reached the task's backends,
    over the first `turns` turns (all by default)."""
    k = len(task.ground_truth) if turns is None else turns
    return multi_turn_checker(
        decoded[:k], task.ground_truth[:k], _as_entry(task), CATEGORY, f"{run_id}_check{k}"
    )


def turns_passed(decoded: list, task: Task, run_id: str) -> int:
    """The number of leading turns that pass BFCL's checker. A failed turn fails every longer
    prefix, so the scan stops at the first failure."""
    for k in range(1, len(task.ground_truth) + 1):
        if not check(decoded, task, run_id, k)["valid"]:
            return k - 1
    return len(task.ground_truth)


def release(run_id: str) -> None:
    # BFCL keeps backend instances in its module globals, keyed by run; free them after a run.
    # list() takes the keys in one step, so threads that add their own runs do not interfere.
    g = vars(multi_turn_utils)
    for key in [k for k in list(g) if k.startswith(run_id)]:
        g.pop(key, None)


def _as_entry(task: Task) -> dict:
    return {
        "id": task.id,
        "initial_config": task.initial_config,
        "involved_classes": list(task.involved),
    }
