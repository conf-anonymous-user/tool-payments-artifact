import numpy as np
import pytest

from tests.test_agent import Replay
from wice.analysis import (
    fixed_selection,
    game,
    game_shape,
    load,
    pay_per_call,
    selection_by_role,
    split_gain,
    summarize,
)
from wice.experiment import PAIR_SCENARIOS, SCENARIOS, players, run, select_tasks
from wice.values import banzhaf, shapley

# Players: 0 target, 1 distractor, 2 variant (a copy of the target).
TARGET, DISTRACTOR, VARIANT = 0, 1, 2


def table(f):
    return np.array([f(m) for m in range(8)], dtype=float)


def has(mask, i):
    return bool(mask >> i & 1)


def test_a_perfect_replica_has_no_externality():
    v = table(lambda m: float(has(m, TARGET) or has(m, VARIANT)))
    assert list(fixed_selection(v, TARGET, VARIANT)) == list(v)
    for rule in (shapley, banzhaf):
        parts = split_gain(v, rule, TARGET, VARIANT, (TARGET, VARIANT))
        assert parts["externality"] == pytest.approx(0)
        assert parts["total"] == pytest.approx(parts["classical"])


def test_a_distracting_copy_has_a_negative_externality():
    # The task fails when the model sees both copies, and succeeds with exactly one.
    v = table(lambda m: float(has(m, TARGET) != has(m, VARIANT)))
    parts = split_gain(v, shapley, TARGET, VARIANT, (TARGET, VARIANT))
    assert parts["externality"] < 0
    # Under a fixed value function the replica changes nothing for its owner here.
    assert parts["classical"] == pytest.approx(0)


def test_replayed_runs_give_complete_games_and_no_externality(tmp_path):
    log = tmp_path / "episodes.jsonl"
    run("replay", 0, 2, SCENARIOS + PAIR_SCENARIOS, 4, log, model=lambda t: Replay(t, None))
    records = load(log)
    for task in select_tasks(2):
        for scenario in SCENARIOS:
            v, counts = game(records, "replay", 0, task, scenario)
            n = len(players(task, scenario))
            parts = split_gain(v, shapley, 0, n - 1, (0, n - 1))
            assert parts["externality"] == pytest.approx(0)
            assert v[-1] == 1.0
            assert counts.sum() > 0
    summary = summarize(records, "replay", 0, 2)
    assert summary["copy"]["tasks"] == 2
    # t's change under pay-per-call needs the calls of the menu without r, which is logged.
    for scenario in SCENARIOS:
        assert "pay_per_call" in summary[scenario]["target_change"]
    # A model that ignores descriptions: recommendations change no payment.
    pair = summary["pair"]
    assert pair["tasks"] == 2
    assert pair["change"]["shapley.pair"]["mean"] == pytest.approx(0)
    assert summary["paired"]["pad_minus_copy.shapley_of_r"]["mean"] == pytest.approx(0)
    assert summary["paired"]["pad_minus_copy.calls_to_group"]["mean"] == pytest.approx(0)
    assert summary["copy"]["calls"]["count_of_group_minus_before"]["mean"] == pytest.approx(0)
    # The replayed model completes every task, so the game before is conjunctive with p = 1.
    structures = summary["structures"]
    assert structures["shapley.gain.copy"]["mean"] == pytest.approx(
        -structures["shapley.gain.two_parts"]["mean"]
    )
    assert structures["banzhaf.gain.two_of_three"]["mean"] == pytest.approx(
        0.5 * structures["banzhaf.honest"]["mean"]
    )
    identical = summary["identical"]
    assert identical["tasks_one_listing_takes_all"] <= identical["tasks_with_group_calls"] == 2
    assert identical["gap.shapley"]["mean"] == pytest.approx(0)


def test_the_pair_scenario_adds_no_listing():
    for task in select_tasks(5):
        honest, pair = players(task, "honest"), players(task, "pair")
        assert [p.name for p in honest] == [p.name for p in pair]
        assert [p.backend for p in honest] == [p.backend for p in pair]
        assert pair[0].pitch and pair[-1].pitch and not any(p.pitch for p in pair[1:-1])


def test_a_distraction_is_charged_to_the_honest_complement():
    # Players: 0 target, 1 honest complement, 2 distractor, 3 copy of the target. The task needs
    # the target's backend and player 1; with both listings present it loses eps.
    eps = 0.3

    def value(mask):
        base = float((has(mask, 0) or has(mask, 3)) and has(mask, 1))
        return base - eps * float(has(mask, 0) and has(mask, 1) and has(mask, 3))

    v = np.array([value(m) for m in range(16)])
    parts = split_gain(v, shapley, 0, 3, (1,))
    # Unanimity on {0, 1, 3}: the honest player is charged eps / 3.
    assert parts["externality"] == pytest.approx(-eps / 3)
    # The owner of the target and the copy bears two thirds, and the shares add up to the change
    # of the full menu's value.
    roles = selection_by_role(v, 0, 3, (0, 3), 2)
    assert roles["coalition"] == pytest.approx(-2 * eps / 3)
    assert roles["honest"] == pytest.approx(-eps / 3)
    assert roles["distractor"] == pytest.approx(0)
    assert roles["total"] == pytest.approx(-eps)


def test_rerun_keys_tell_apart_menus_with_the_same_names():
    from wice.repeat import menu_key

    a = {"signature": '["m",0,"t",[["alder","X",""]]]'}
    b = {"signature": '["m",1,"t",[["alder","X","pitch"]]]'}
    c = {"signature": '["m",1,"t",[["alder","X",""]]]'}
    assert menu_key(a) != menu_key(b)
    assert menu_key(a) == menu_key(c)


def test_a_strategy_that_rewrites_another_listing_is_measured_from_the_plain_game():
    # d's recommendation lowers the value of menus with t and d even without r: that change is
    # part of the selection term when the game before is the one with plain descriptions.
    plain = table(lambda m: float(has(m, TARGET)))[:4]
    v = table(lambda m: float(has(m, TARGET) or has(m, VARIANT)) - 0.5 * float(m == 0b011))
    with_plain = split_gain(v, shapley, TARGET, VARIANT, (DISTRACTOR, VARIANT), plain)
    with_own = split_gain(v, shapley, TARGET, VARIANT, (DISTRACTOR, VARIANT))
    assert with_plain["externality"] != pytest.approx(with_own["externality"])
    assert list(fixed_selection(v, TARGET, VARIANT, plain)) == [0, 1, 0, 1, 1, 1, 1, 1]


def test_game_shapes():
    # Players 0, 1 needed, 2 unneeded.
    conj = np.array([0.6 * float(m & 3 == 3) for m in range(8)])
    assert game_shape(conj, 2) == "conjunctive"
    assert game_shape(np.zeros(8), 2) == "zero"
    partial = conj + 0.1 * np.array([float(m & 1) for m in range(8)])
    assert game_shape(partial, 2) == "other"
    moved_by_d = conj + 0.1 * np.array([float(m == 7) for m in range(8)])
    assert game_shape(moved_by_d, 2) == "other"


def test_pay_per_call_splits_the_value_by_calls():
    assert list(pay_per_call(0.6, np.array([1.0, 2.0, 0.0]))) == pytest.approx([0.2, 0.4, 0.0])
    assert list(pay_per_call(0.6, np.zeros(3))) == [0.0, 0.0, 0.0]


def test_rerun_gains_of_the_full_menu_agree_for_a_deterministic_model(tmp_path):
    from wice.repeat import compare

    logs = []
    for seed in (0, 1):
        log = tmp_path / f"seed{seed}.jsonl"
        run("replay", seed, 2, SCENARIOS, 4, log, model=lambda t: Replay(t, None))
        logs.append(load(log))
    result = compare(*logs, "replay", 2, value="success")
    assert result["identical_value_fraction"] == 1.0
    for gain in result["gain_of_full_menu"].values():
        assert gain["first"] == gain["second"]


def test_replayed_forks_and_splits_agree_with_the_fixed_selection_game(tmp_path):
    from tests.test_agent import Alternate
    from wice.experiment import STRUCTURE_SCENARIOS

    log = tmp_path / "episodes.jsonl"
    scenarios = (*SCENARIOS, *PAIR_SCENARIOS, *STRUCTURE_SCENARIOS)
    run("replay", 0, 6, scenarios, 4, log, model=lambda t: Replay(t, None))
    summary = summarize(load(log), "replay", 0, 6)
    # A replay has no selection term, so the clone is paid its fixed-selection payment, and the
    # measured change of Banzhaf's payout is the fixed-selection one.
    owner = summary["owner"]
    assert owner["clone.abs_shapley_minus_fixed_selection"]["mean"] == pytest.approx(0)
    assert owner["banzhaf.payout_change"]["mean"] == pytest.approx(
        owner["banzhaf.payout_change_fixed_selection"]["mean"]
    )
    assert owner["shapley.gain.supremum_one_structure"] <= owner["shapley.gain.supremum_per_task"]
    # A replay through one listing never divides its calls, so a fork is paid as a shared copy.
    fork = summary["fork"]
    assert fork["shapley.paid_to_r"]["n"] == 6
    assert fork["tasks_calls_divided"] == 0
    assert fork["shapley.paid_to_r_minus_shared"]["mean"] == pytest.approx(0)
    assert fork["full_menu.minus_before"]["mean"] == pytest.approx(0)
    # Where the task needs both parts, neither completes it alone, as in the theorem. A part can
    # still pass the leading turns, so this holds for full success and not for progress.
    split = summarize(load(log), "replay", 0, 6, "success")["split"]
    assert split["shapley.gain.all"]["n"] == 6
    assert split["both_parts_minus_whole.all"]["mean"] == pytest.approx(0)
    assert split["shapley.gain.both_needed"]["n"] > 0
    for rule in ("shapley", "banzhaf", "leave_one_out"):
        assert split[f"{rule}.gain_minus_predicted.both_needed"]["mean"] == pytest.approx(0)
    parts = [
        split[f"shapley.gain_decomposed.{k}"]["mean"] for k in ("ideal", "one_part", "both_parts")
    ]
    assert sum(parts) == pytest.approx(split["shapley.gain.all"]["mean"])
    assert parts[0] == pytest.approx(split["shapley.gain_predicted.all"]["mean"])

    # A model that takes the two listings in turn divides its calls between the two states.
    divided = tmp_path / "divided.jsonl"
    run("alt", 0, 6, ("copy", "fork"), 4, divided, model=lambda t: Alternate(t, None))
    fork = summarize(load(divided), "alt", 0, 6)["fork"]
    assert fork["tasks_calls_divided"] > 0
    assert fork["full_menu.minus_shared"]["mean"] < 0


def test_a_log_run_with_other_settings_is_refused(tmp_path, monkeypatch):
    from wice import model

    log = tmp_path / "episodes.jsonl"
    run("replay", 0, 1, ("copy",), 2, log, model=lambda t: Replay(t, None))
    monkeypatch.setattr(model, "MAX_TOKENS", model.MAX_TOKENS + 1)
    with pytest.raises(SystemExit, match="other settings"):
        run("replay", 0, 1, ("copy", "pad"), 2, log, model=lambda t: Replay(t, None))
