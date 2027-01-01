from tests.test_agent import TASKS, Replay
from wice.agent import run_episode
from wice.providers import Provider


def test_every_task_succeeds_when_its_ground_truth_is_replayed_under_new_names():
    failures = []
    for i, task in enumerate(TASKS.values()):
        menu = tuple(Provider(f"vendor{j}", b) for j, b in enumerate(task.involved))
        if not run_episode(Replay(task, None), task, menu, f"all{i:04d}").success:
            failures.append(task.id)
    assert failures == []
