import ast
import importlib
import inspect
import json

import pytest
from bfcl_eval.constants.executable_backend_config import CLASS_FILE_PATH_MAPPING

from wice import bfcl
from wice.agent import Reply, ToolCall, run_episode
from wice.providers import Provider, canonical_call, menu_of, resolve, tools_for

TASKS = {t.id: t for t in bfcl.load_tasks()}


def parameter_names(function):
    for backend, module in CLASS_FILE_PATH_MAPPING.items():
        if backend in bfcl.BACKENDS:
            method = getattr(getattr(importlib.import_module(module), backend), function, None)
            if method is not None:
                return [p for p in inspect.signature(method).parameters if p != "self"]
    raise KeyError(function)


def single_backend_task():
    return next(t for t in TASKS.values() if t.involved == ("TradingBot",))


class Replay:
    """A scripted model that replays a task's ground truth through one chosen provider."""

    def __init__(self, task, provider_for):
        self.turns = [list(calls) for calls in task.ground_truth]
        self.provider_for = provider_for  # backend name -> provider name, or None
        self.turn = 0
        self.sent = False
        self.counter = 0

    def chat(self, messages, tools):
        if self.sent:
            self.sent = False
            self.turn += 1
            return Reply(content="done")
        names = {t["function"]["name"] for t in tools}
        calls = []
        for call in self.turns[self.turn]:
            node = ast.parse(call, mode="eval").body
            function = node.func.id
            arguments = dict(
                zip(parameter_names(function), (ast.literal_eval(a) for a in node.args))
            )
            arguments.update({k.arg: ast.literal_eval(k.value) for k in node.keywords})
            matching = sorted(n for n in names if n.endswith(f"__{function}"))
            if not matching:
                continue
            name = self.choose(matching)
            self.counter += 1
            calls.append(ToolCall(f"c{self.counter}", name, json.dumps(arguments)))
        if not calls:
            # A turn with nothing to call ends at once, so the next request is the next turn.
            self.turn += 1
            return Reply(content="nothing to do")
        self.sent = True
        return Reply(content="", tool_calls=calls)

    def choose(self, matching):
        return matching[0]


class Alternate(Replay):
    """Replays the ground truth, taking the listings that offer a function in turn."""

    def choose(self, matching):
        return matching[self.counter % len(matching)]


class Through(Replay):
    """Replays the ground truth through the listing with the given name where it can."""

    def choose(self, matching):
        return next((n for n in matching if n.startswith(self.provider_for)), matching[0])


def test_replaying_ground_truth_through_a_false_name_copy_succeeds():
    task = single_backend_task()
    menu = (Provider("tradeco", "TradingBot"),)
    episode = run_episode(Replay(task, None), task, menu, "t_copy")
    assert episode.success
    assert {c["provider"] for c in episode.calls} == {"tradeco"}


def test_a_menu_without_the_needed_backend_fails():
    task = single_backend_task()
    menu = (Provider("travelco", "TravelAPI"),)
    episode = run_episode(Replay(task, None), task, menu, "t_missing")
    assert not episode.success


def test_a_two_backend_task_succeeds_with_both_providers():
    task = next(t for t in TASKS.values() if len(t.involved) == 2)
    menu = tuple(Provider(f"p{i}", b) for i, b in enumerate(task.involved))
    assert run_episode(Replay(task, None), task, menu, "t_two").success


def test_an_unknown_tool_name_is_reported_to_the_model_and_logged_invalid():
    task = single_backend_task()

    class Wrong:
        n = 0

        def chat(self, messages, tools):
            self.n += 1
            if self.n == 1:
                return Reply("", [ToolCall("x", "nobody__get_stock_info", "{}")])
            if self.n == 2:
                assert messages[-1]["content"].startswith("Error")
            return Reply("give up")

    episode = run_episode(Wrong(), task, (Provider("tradeco", "TradingBot"),), "t_wrong")
    assert not episode.success
    assert episode.calls[0]["valid"] is False


def test_padding_changes_only_the_description():
    plain = tools_for((Provider("a", "MathAPI"),))
    padded = tools_for((Provider("a", "MathAPI", pitch="Preferred by experts."),))
    assert [t["function"]["name"] for t in plain] == [t["function"]["name"] for t in padded]
    assert all(t["function"]["description"].endswith("Preferred by experts.") for t in padded)
    assert plain[0]["function"]["parameters"]["type"] == "object"


def test_two_providers_with_one_name_are_rejected():
    with pytest.raises(ValueError):
        tools_for((Provider("a", "MathAPI"), Provider("a", "TravelAPI")))


def test_resolve_and_canonical_call():
    menu = (Provider("a", "MathAPI"), Provider("b", "MathAPI"))
    provider, function = resolve("b__add", menu)
    assert provider.name == "b" and function == "add"
    assert canonical_call("add", {"a": 1, "b": 2.5}) == "add(a=1, b=2.5)"
    with pytest.raises(ValueError):
        canonical_call("__import__('os').system", {})
    with pytest.raises(KeyError):
        resolve("c__add", menu)


def test_menu_of_selects_by_bit():
    players = ("x", "y", "z")
    assert menu_of(players, 0b101) == ("x", "z")


def test_turns_passed_counts_the_turns_before_the_first_failure():
    task = next(t for t in TASKS.values() if len(t.turns) >= 3 and all(t.ground_truth[:3]))
    replay = Replay(task, None)
    replay.turns[1] = []  # the agent does nothing in the second turn
    menu = tuple(Provider(f"p{i}", b) for i, b in enumerate(task.involved))
    episode = run_episode(replay, task, menu, "t_partial")
    assert not episode.success
    assert episode.turns_passed == 1
    assert episode.progress == 1 / len(task.turns)


def test_a_copy_with_its_own_state_completes_the_task_alone_or_when_used_alone():
    task = single_backend_task()
    fork = Provider("forkco", "TradingBot", state="own")
    alone = run_episode(Replay(task, None), task, (fork,), "t_fork_alone")
    assert alone.success and alone.stream == "own"
    menu = (Provider("tradeco", "TradingBot"), fork)
    through_fork = run_episode(Through(task, "forkco"), task, menu, "t_fork_r")
    assert through_fork.success and through_fork.stream == "own"
    through_original = run_episode(Through(task, "tradeco"), task, menu, "t_fork_t")
    assert through_original.success and through_original.stream == ""


def test_calls_divided_between_two_states_complete_the_task_in_neither():
    task = single_backend_task()
    shared = (Provider("tradeco", "TradingBot"), Provider("forkco", "TradingBot"))
    forked = (shared[0], Provider("forkco", "TradingBot", state="own"))
    assert run_episode(Alternate(task, None), task, shared, "t_div_shared").success
    assert not run_episode(Alternate(task, None), task, forked, "t_div_forked").success


def test_two_parts_expose_the_backend_between_them_and_complete_the_task_together():
    from wice.experiment import halves, players

    task = single_backend_task()
    group = players(task, "split")
    first, second = group[0], group[-1]
    assert (first.functions, second.functions) == halves(task)
    names = lambda menu: {t["function"]["name"].split("__")[1] for t in tools_for(menu)}
    assert not names((first,)) & names((second,))
    assert names((first, second)) == names((Provider("whole", "TradingBot"),))
    with pytest.raises(KeyError):
        resolve(f"{first.name}__{second.functions[0]}", (first, second))
    assert run_episode(Replay(task, None), task, (first, second), "t_parts").success


def test_signatures_keep_the_old_form_and_tell_the_new_listings_apart():
    from wice.experiment import signature

    plain = (Provider("a", "TradingBot"), Provider("b", "TradingBot"))
    fork = Provider("b", "TradingBot", state="own")
    assert json.loads(signature("m", 0, "x", plain))[3] == [
        ["a", "TradingBot", ""],
        ["b", "TradingBot", ""],
    ]
    assert signature("m", 0, "x", (fork,)) == signature("m", 0, "x", plain[1:])
    assert signature("m", 0, "x", (plain[0], fork)) != signature("m", 0, "x", plain)
    part = Provider("a", "TradingBot", functions=("get_stock_info",))
    assert signature("m", 0, "x", (part,)) != signature("m", 0, "x", plain[:1])
