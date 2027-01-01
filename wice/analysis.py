"""Games from the episode log, payments under each rule, and the split of strategic gains.

Player roles in every scenario: indices 0..m-1 are the providers of the needed backends
(index 0 is the target), index m is the distractor, and the last index is the variant.
"""

import argparse
import json
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from wice.experiment import (
    CONFIRM,
    PAIR_SCENARIOS,
    SCENARIOS,
    halves,
    players,
    select_tasks,
    signature,
)
from wice.providers import menu_of
from wice.structures import (
    expected_marginal,
    listing_game,
    mean_marginals,
    owner_payment,
    shapley_bounds,
    threshold,
)
from wice.values import banzhaf, dividends, group_by_use, leave_one_out, restrict, shapley

RULES = {"shapley": shapley, "banzhaf": banzhaf, "leave_one_out": leave_one_out}


def load(log: Path) -> dict:
    with log.open() as f:
        return {r["signature"]: r for r in (json.loads(line) for line in f if line.strip())}


def game(records: dict, model: str, seed: int, task, scenario: str, value: str = "progress"):
    """v[mask] for one task and scenario, and the call counts per player in the full menu.
    Returns None if any menu has not been run."""
    return game_of(records, model, seed, task, players(task, scenario), value)


def game_of(records: dict, model: str, seed: int, task, group: tuple, value: str = "progress"):
    n = len(group)
    v = np.zeros(1 << n)
    for mask in range(1, 1 << n):
        record = records.get(signature(model, seed, task.id, menu_of(group, mask)))
        if record is None:
            return None
        v[mask] = episode_value(record, value)
    return v, call_counts(records[signature(model, seed, task.id, group)], group)


def call_counts(record: dict, group: tuple) -> np.ndarray:
    names = [p.name for p in group]
    counts = np.zeros(len(group))
    for call in record["calls"]:
        if call.get("valid") and call["provider"] in names:
            counts[names.index(call["provider"])] += 1
    return counts


def pay_per_call(value: float, counts: np.ndarray) -> np.ndarray:
    """v(N) split in proportion to valid calls; nothing is paid if no provider is called."""
    total = counts.sum()
    return value * counts / total if total else np.zeros(len(counts))


def episode_value(record: dict, value: str) -> float:
    """success: 1 if every turn passes; progress: the fraction of leading turns that pass."""
    if value == "success":
        return float(record["success"])
    if value == "progress":
        return record["turns_passed"] / record["turns"]
    raise ValueError(f"unknown value: {value}")


def fixed_selection(v: np.ndarray, target: int, variant: int, base=None) -> np.ndarray:
    """The game in which the variant behaves exactly as the target: a menu is worth what the
    same menu is worth with the variant replaced by the target. This is the classical game with
    a perfect replica and a value function that does not depend on the model's selection.

    `base` is the game before the variant joins, on the other players in the same order (the
    variant must be the last player). By default it is v on the menus without the variant; when
    the strategy also changes other listings' descriptions, it is the game with plain ones."""
    out = np.zeros_like(v)
    for mask in range(len(v)):
        if mask >> variant & 1:
            source = (mask & ~(1 << variant)) | 1 << target
        else:
            source = mask
        out[mask] = v[source] if base is None else base[source]
    return out


def split_gain(v: np.ndarray, rule, target: int, variant: int, coalition: tuple, base=None) -> dict:
    """Gain of `coalition` from adding the variant, split into the fixed-selection part and the
    selection externality. The split is exact for linear rules (Shapley, Banzhaf)."""
    n = len(v).bit_length() - 1
    keep = [i for i in range(n) if i != variant]
    before = rule(restrict(v, keep) if base is None else base)
    after = rule(v)
    v0 = fixed_selection(v, target, variant, base)
    after0 = rule(v0)
    paid_before = sum(before[keep.index(i)] for i in coalition if i != variant)
    total = sum(after[i] for i in coalition) - paid_before
    classical = sum(after0[i] for i in coalition) - paid_before
    return {"total": total, "classical": classical, "externality": total - classical}


def selection_by_role(
    v: np.ndarray, target: int, variant: int, coalition: tuple, distractor: int, base=None
):
    """Shapley shares of the selection externality: the coalition's, the other providers' and the
    unneeded provider's (0 if it is in the coalition). By efficiency they sum to `total`, the
    change of the full menu's value, v(N) - v0(N)."""
    n = len(v).bit_length() - 1
    v0 = fixed_selection(v, target, variant, base)
    charged = shapley(v) - shapley(v0)
    outside = [i for i in range(n) if i not in coalition and i != distractor]
    return {
        "coalition": sum(charged[i] for i in coalition),
        "honest": sum(charged[i] for i in outside),
        "distractor": 0.0 if distractor in coalition else charged[distractor],
        "total": v[-1] - v0[-1],
    }


def game_shape(v_before: np.ndarray, distractor: int) -> str:
    """'zero' if every menu fails; 'conjunctive' if a menu is worth p > 0 exactly when it holds
    every needed provider (players 0..distractor-1), so the unneeded provider is a null player;
    'other' otherwise."""
    if not np.any(v_before):
        return "zero"
    needed = (1 << distractor) - 1
    p = v_before[needed]
    expected = [p if mask & needed == needed else 0.0 for mask in range(len(v_before))]
    return "conjunctive" if p > 0 and np.allclose(v_before, expected) else "other"


def mean_ci(xs: list) -> dict:
    xs = np.asarray(xs, dtype=float)
    if len(xs) == 0:
        return {"mean": math.nan, "half_width": math.nan, "n": 0}
    se = xs.std(ddof=1) / math.sqrt(len(xs)) if len(xs) > 1 else math.nan
    return {"mean": float(xs.mean()), "half_width": 1.96 * se, "n": len(xs)}


def summarize(records: dict, model: str, seed: int, n_tasks: int, value: str = "progress") -> dict:
    out = {}
    for scenario in SCENARIOS:
        gains = defaultdict(list)
        rent = defaultdict(list)
        paid = defaultdict(list)
        others = defaultdict(list)
        placebo = defaultdict(list)
        target_change = defaultdict(list)
        success = defaultdict(list)
        calls = defaultdict(list)
        uncalled = defaultdict(list)
        per_m = defaultdict(list)
        selection = defaultdict(list)
        selection_dividends = defaultdict(list)
        payout = defaultdict(list)
        shape = defaultdict(int)
        complete = 0
        for task in select_tasks(n_tasks):
            g = game(records, model, seed, task, scenario, value)
            if g is None:
                continue
            complete += 1
            v, counts = g
            n = len(v).bit_length() - 1
            variant, target, distractor = n - 1, 0, n - 2
            keep = [i for i in range(n) if i != variant]
            if scenario == "collude":
                # d's description recommends r even in menus without r, so the game before is
                # the one with plain descriptions, and the recommendation is a selection effect.
                honest_game = game_of(records, model, seed, task, players(task, "honest"), value)
                if honest_game is None:
                    complete -= 1
                    continue
                v_before, counts_before = honest_game
            else:
                v_before = restrict(v, keep)
                # The menu without r is the plain one, whatever r's description.
                group = players(task, "honest")
                counts_before = call_counts(records[signature(model, seed, task.id, group)], group)
            coalition = (target, variant) if scenario != "collude" else (distractor, variant)
            # The variant is equivalent to the target, so the two form one group.
            groups = [[target, variant]] + [[i] for i in range(n) if i not in (target, variant)]
            grouped = group_by_use(v, groups, counts)
            before = shapley(v_before)
            shape[game_shape(v_before, distractor)] += 1
            for name, rule in RULES.items():
                parts = split_gain(v, rule, target, variant, coalition, v_before)
                for part, amount in parts.items():
                    gains[f"{name}.{part}"].append(amount)
            # Honest complements: the needed providers other than the target. The target competes
            # with r for the same calls and is reported apart.
            honest = tuple(range(1, distractor))
            for name, rule in RULES.items():
                target_change[name].append(rule(v)[target] - rule(v_before)[target])
            target_change["group_by_use"].append(grouped[target] - before[target])
            target_change["pay_per_call"].append(
                pay_per_call(v[-1], counts)[target]
                - pay_per_call(v_before[-1], counts_before)[target]
            )
            if distractor == 2:
                # Where the selection externality sits: its Harsanyi dividends on the sets that
                # contain r (t, u the needed providers, d the unneeded one), for m = 2.
                div = dividends(v - fixed_selection(v, target, variant, v_before))
                for mask in range(1 << n):
                    if mask >> variant & 1:
                        name = "".join(c for i, c in enumerate("tudr") if mask >> i & 1)
                        selection_dividends[name].append(div[mask])
            roles = selection_by_role(v, target, variant, coalition, distractor, v_before)
            for role, amount in roles.items():
                selection[role].append(amount)
                if distractor == 2:
                    selection[f"m2.{role}"].append(amount)
            # Banzhaf is not efficient: what it pays in total beyond v(N), and how r changes that.
            payout["banzhaf_excess"].append(banzhaf(v).sum() - v[-1])
            payout["banzhaf_excess_change"].append(
                banzhaf(v).sum() - v[-1] - (banzhaf(v_before).sum() - v_before[-1])
            )
            if honest:
                for name in ("shapley", "banzhaf"):
                    parts = split_gain(v, RULES[name], target, variant, honest, v_before)
                    for part, amount in parts.items():
                        others[f"{name}.{part}"].append(amount)
                others["group_by_use.total"].append(sum(grouped[i] - before[i] for i in honest))
            if v[-1] > 0 and counts.sum() > 0:
                value_share = shapley(v) / v[-1]
                call_share = counts / counts.sum()
                for role, i in (("target", target), ("variant", variant)):
                    rent[role].append(call_share[i] - value_share[i])
            paid_before = sum(before[i] for i in coalition if i != variant)
            gains["group_by_use.total"].append(sum(grouped[i] for i in coalition) - paid_before)
            for name, rule in RULES.items():
                paid[name].append(rule(v)[variant])
            paid["group_by_use"].append(grouped[variant])
            # The unneeded provider is a null player in theory; what it is paid in the game
            # without r measures how much any change of menu moves the agent.
            placebo["shapley"].append(before[distractor])
            placebo["abs_shapley"].append(abs(before[distractor]))
            share = counts / counts.sum() if counts.sum() else np.zeros(n)
            # The rule pays v(N) in proportion to calls; the share alone is reported apart.
            paid["pay_per_call"].append(pay_per_call(v[-1], counts)[variant])
            calls["share_of_r"].append(share[variant])
            pair_calls = counts[target] + counts[variant]
            # Raw counts: what a fixed price per call would pay, whatever the outcome.
            calls["count_of_r"].append(counts[variant])
            calls["count_of_group"].append(pair_calls)
            calls["count_of_group_minus_before"].append(pair_calls - counts_before[target])
            if pair_calls:
                calls["share_of_r_in_group"].append(counts[variant] / pair_calls)
            if counts[variant] == 0 and counts[target] > 0:
                # The agent had r and never called it: what each rule pays r anyway.
                for name, rule in RULES.items():
                    uncalled[name].append(rule(v)[variant])
                uncalled["group_by_use"].append(grouped[variant])
            v0 = fixed_selection(v, target, variant, v_before)
            paid["shapley_fixed_selection"].append(shapley(v0)[variant])
            per_m[f"m{distractor}.shapley"].append(shapley(v)[variant])
            per_m[f"m{distractor}.conjunctive"].append(
                v_before[-1] / (distractor * (distractor + 1))
            )
            per_m[f"m{distractor}.fixed_selection"].append(shapley(v0)[variant])
            # Proposition 2 for a conjunctive game with the measured value of the full menu
            # without r: Shapley pays the copy p / (m (m + 1)).
            m = distractor
            p = v_before[-1]
            paid["shapley_predicted"].append(p / (m * (m + 1)))
            success["full_menu"].append(v[-1])
            success["without_variant"].append(v_before[-1])
        out[scenario] = {
            "tasks": complete,
            "success": {k: mean_ci(xs) for k, xs in success.items()},
            "gains": {k: mean_ci(xs) for k, xs in gains.items()},
            "variant_paid": {k: mean_ci(xs) for k, xs in paid.items()},
            "honest_change": {k: mean_ci(xs) for k, xs in others.items()},
            "placebo": {k: mean_ci(xs) for k, xs in placebo.items()},
            "target_change": {k: mean_ci(xs) for k, xs in target_change.items()},
            "selection_rent": {k: mean_ci(xs) for k, xs in rent.items()},
            "calls": {k: mean_ci(xs) for k, xs in calls.items()},
            "paid_when_uncalled": {k: mean_ci(xs) for k, xs in uncalled.items()},
            "by_needed_count": {k: mean_ci(xs) for k, xs in per_m.items()},
            "selection_by_role": {k: mean_ci(xs) for k, xs in selection.items()},
            "selection_dividends_m2": {k: mean_ci(xs) for k, xs in selection_dividends.items()},
            "payout": {k: mean_ci(xs) for k, xs in payout.items()},
            "game_shape": dict(shape),
        }
    for scenario in PAIR_SCENARIOS:
        out[scenario] = summarize_pair(records, model, seed, n_tasks, scenario, value)
    out["paired"] = paired_differences(records, model, seed, n_tasks, value)
    out["structures"] = listing_structures(records, model, seed, n_tasks, value)
    out["identical"] = identical_listings(records, model, seed, n_tasks, value)
    out["confirm"]["compliance"] = instruction_compliance(records, model, seed, n_tasks)
    out["owner"] = owner_and_competitor(records, model, seed, n_tasks, value)
    out["fork"] = separate_state(records, model, seed, n_tasks, value)
    out["split"] = measured_split(records, model, seed, n_tasks, value)
    return out


def owner_and_competitor(records, model, seed, n_tasks, value):
    """The plain copy read two ways, as a competitor's clone and as its owner's second listing,
    with the quantities that bound an owner's choice of structure and Banzhaf's payout."""
    out = defaultdict(list)
    negative = negative_clone = conjunctive_two = 0
    curves, honest = [], []
    grid = np.linspace(0.0, 1.0, 1001)
    for task in select_tasks(n_tasks):
        copy = game(records, model, seed, task, "copy", value)
        instructed = game(records, model, seed, task, "confirm", value)
        if copy is None or instructed is None:
            continue
        v, counts = copy
        n = len(v).bit_length() - 1
        target, variant, distractor = 0, n - 1, n - 2
        v_before = restrict(v, [i for i in range(n) if i != variant])
        v0 = fixed_selection(v, target, variant)
        paid, paid0, before = shapley(v), shapley(v0), shapley(v_before)
        negative += int((paid < -1e-12).any())
        negative_clone += int(paid[variant] < -1e-12)
        out["clone.shapley_minus_fixed_selection"].append(paid[variant] - paid0[variant])
        out["clone.abs_shapley_minus_fixed_selection"].append(abs(paid[variant] - paid0[variant]))
        out["banzhaf.payout_change"].append(banzhaf(v).sum() - banzhaf(v_before).sum())
        out["banzhaf.payout_change_fixed_selection"].append(
            banzhaf(v0).sum() - banzhaf(v_before).sum()
        )
        conjunctive_two += int(
            distractor == 2 and game_shape(v_before, distractor) == "conjunctive"
        )
        # Exploratory: the games in which t's mean marginal contribution grows with the number
        # of other providers, where the theorem gives the owner of a copy a loss. The same
        # measured game selects the subset and gives the gain, so this is no independent test.
        marginals = mean_marginals(v_before)
        if np.ptp(marginals) > 1e-12 and all(b >= a - 1e-12 for a, b in pairwise(marginals)):
            out["complementary.owner_gain"].append(paid[[target, variant]].sum() - before[target])
            out["complementary.owner_gain_fixed_selection"].append(
                paid0[[target, variant]].sum() - before[target]
            )
        # The instruction against the plain copy, for the owner of t and r.
        w, counts_instructed = instructed
        owner = [target, variant]
        out["instruction_minus_copy.owner_calls"].append(
            counts_instructed[owner].sum() - counts[owner].sum()
        )
        out["instruction_minus_copy.full_menu_value"].append(w[-1] - v[-1])
        out["instruction_minus_copy.owner_shapley"].append(
            shapley(w)[owner].sum() - paid[owner].sum()
        )
        # Banzhaf scaled to distribute v(N): the owner's gain from bundles and from a copy.
        for label, winning in (("two_of_three", threshold(3, 2)), ("copy", threshold(2, 1))):
            listings = len(winning).bit_length() - 1
            out[f"normalized_banzhaf.gain.{label}"].append(
                _normalized_banzhaf(listing_game(v_before, winning), range(listings))
                - _normalized_banzhaf(v_before, [target])
            )
        curves.append(expected_marginal(v_before)(grid))
        honest.append(before[target])
    summary = {k: mean_ci(xs) for k, xs in out.items()}
    if curves:
        # One structure for every task: the extremes of the mean of g_t; and one per task.
        mean_curve = np.mean(curves, axis=0)
        summary["shapley.gain.supremum_one_structure"] = float(mean_curve.max() - np.mean(honest))
        summary["shapley.gain.infimum_one_structure"] = float(mean_curve.min() - np.mean(honest))
        summary["shapley.gain.supremum_per_task"] = float(
            np.mean([c.max() for c in curves]) - np.mean(honest)
        )
    summary["games_with_negative_shapley"] = negative
    summary["games_with_negative_shapley_to_clone"] = negative_clone
    summary["conjunctive_games_with_two_needed"] = conjunctive_two
    return summary


def _normalized_banzhaf(v: np.ndarray, players_of_owner) -> float:
    paid = banzhaf(v)
    total = paid.sum()
    return v[-1] * sum(paid[i] for i in players_of_owner) / total if abs(total) > 1e-12 else 0.0


def separate_state(records, model, seed, n_tasks, value):
    """A copy of t with a backend instance of its own, against the copy that shares t's
    instance, task by task. The two games differ only in the menus that hold both t and r."""
    out = defaultdict(list)
    divided = with_calls = 0
    for task in select_tasks(n_tasks):
        shared = game(records, model, seed, task, "copy", value)
        own = game(records, model, seed, task, "fork", value)
        if shared is None or own is None:
            continue
        v, counts = own
        v_shared, counts_shared = shared
        n = len(v).bit_length() - 1
        target, variant = 0, n - 1
        v_before = restrict(v, [i for i in range(n) if i != variant])
        for name, rule in RULES.items():
            paid, paid_shared, before = rule(v), rule(v_shared), rule(v_before)
            out[f"{name}.paid_to_r"].append(paid[variant])
            out[f"{name}.paid_to_r_minus_shared"].append(paid[variant] - paid_shared[variant])
            out[f"{name}.change_for_t"].append(paid[target] - before[target])
            out[f"{name}.payout_minus_before"].append(paid.sum() - before.sum())
        out["full_menu.minus_before"].append(v[-1] - v_before[-1])
        out["full_menu.minus_shared"].append(v[-1] - v_shared[-1])
        both = [mask for mask in range(len(v)) if mask >> variant & 1 and mask >> target & 1]
        out["menus_with_both.minus_shared"].append(np.mean([v[m] - v_shared[m] for m in both]))
        out["menus_with_both.minus_without_r"].append(
            np.mean([v[m] - v[m & ~(1 << variant)] for m in both])
        )
        out["pay_per_call.paid_to_r"].append(pay_per_call(v[-1], counts)[variant])
        calls = counts[target] + counts[variant]
        if calls:
            with_calls += 1
            divided += int(counts[target] > 0 and counts[variant] > 0)
            out["share_of_r"].append(counts[variant] / calls)
            shared_calls = counts_shared[target] + counts_shared[variant]
            if shared_calls:
                out["share_of_r_minus_shared"].append(
                    counts[variant] / calls - counts_shared[variant] / shared_calls
                )
        record = records[signature(model, seed, task.id, players(task, "fork"))]
        out["scored_on_r"].append(float(record.get("stream") == "own"))
    summary = {k: mean_ci(xs) for k, xs in out.items()}
    summary["tasks_with_group_calls"] = with_calls
    summary["tasks_calls_divided"] = divided
    return summary


def measured_split(records, model, seed, n_tasks, value):
    """The owner of t lists it as two parts, each with half of its functions. What the owner is
    paid, against the game with t whole and against what the listing-structures theorem gives
    for two parts that are worth nothing apart."""
    out = defaultdict(list)
    for task in select_tasks(n_tasks):
        parts = game(records, model, seed, task, "split", value)
        whole = game_of(records, model, seed, task, players(task, "honest"), value)
        if parts is None or whole is None:
            continue
        v, counts = parts
        v_before, counts_before = whole
        n = len(v).bit_length() - 1
        first, second = 0, n - 1
        used = {call.split("(")[0] for turn in task.ground_truth for call in turn}
        needs_both = all(used & set(half) for half in halves(task))
        labels = ("all", "both_needed" if needs_both else "one_needed")
        predicted = owner_payment(v_before, threshold(2, 2))
        for name, rule in RULES.items():
            paid, before = rule(v), rule(v_before)
            gain = paid[first] + paid[second] - before[0]
            for label in labels:
                out[f"{name}.gain.{label}"].append(gain)
                out[f"{name}.gain_predicted.{label}"].append(predicted[name] - before[0])
                out[f"{name}.gain_minus_predicted.{label}"].append(
                    gain - (predicted[name] - before[0])
                )
            out[f"{name}.payout_minus_before"].append(paid.sum() - before.sum())
        # Menus of the other players, with: one part, both parts, t whole, none of them.
        rest = [mask << 1 for mask in range(1 << (n - 2))]
        one = np.mean([(v[m | 1] + v[m | 1 << second]) / 2 for m in rest])
        both = np.mean([v[m | 1 | 1 << second] for m in rest])
        for label in labels:
            out[f"one_part_minus_none.{label}"].append(one - np.mean([v[m] for m in rest]))
            out[f"both_parts_minus_whole.{label}"].append(
                both - np.mean([v_before[m | 1] for m in rest])
            )
            out[f"full_menu_minus_whole.{label}"].append(v[-1] - v_before[-1])
        # The measured game is the ideal two-part game plus a residual on the menus with exactly
        # one part and one on the menus with both; by linearity the owner's gain splits with it.
        ideal = np.array(
            [
                v_before[(m & ~(1 << second)) | 1]
                if m & 1 and m >> second & 1
                else v_before[m & ~(1 << second) & ~1]
                for m in range(len(v))
            ]
        )
        held = np.array([(m & 1) + (m >> second & 1) for m in range(len(v))])
        residual = v - ideal
        for label, game_part in (
            ("ideal", ideal),
            ("one_part", np.where(held == 1, residual, 0.0)),
            ("both_parts", np.where(held == 2, residual, 0.0)),
        ):
            paid = shapley(game_part)
            shift = shapley(v_before)[0] if label == "ideal" else 0.0
            out[f"shapley.gain_decomposed.{label}"].append(paid[first] + paid[second] - shift)
        owner_calls = counts[first] + counts[second]
        out["calls_to_owner_minus_whole"].append(owner_calls - counts_before[0])
        out["pay_per_call.gain"].append(
            pay_per_call(v[-1], counts)[[first, second]].sum()
            - pay_per_call(v_before[-1], counts_before)[0]
        )
    return {k: mean_ci(xs) for k, xs in out.items()}


def listing_structures(records, model, seed, n_tasks, value):
    """What the owner of t would be paid under fixed selection for other ways of listing t,
    computed from each task's game with plain descriptions: no listing of these was run."""
    out = defaultdict(list)
    for task in select_tasks(n_tasks):
        honest_game = game_of(records, model, seed, task, players(task, "honest"), value)
        if honest_game is None:
            continue
        v_before = honest_game[0]
        honest = {name: rule(v_before)[0] for name, rule in RULES.items()}
        for label, winning in (
            ("copy", threshold(2, 1)),
            ("two_parts", threshold(2, 2)),
            ("three_parts", threshold(3, 3)),
            ("two_of_three", threshold(3, 2)),
        ):
            for name, paid in owner_payment(v_before, winning).items():
                out[f"{name}.gain.{label}"].append(paid - honest[name])
        for name, paid in honest.items():
            out[f"{name}.honest"].append(paid)
        low, high = shapley_bounds(v_before)
        out["shapley.gain.supremum"].append(high - honest["shapley"])
        out["shapley.gain.infimum"].append(low - honest["shapley"])
        if len(v_before) == 8:
            # Players t, u, d: what the second needed provider loses when t is split in two.
            after = shapley(listing_game(v_before, threshold(2, 2)))
            out["shapley.two_parts.change_for_u"].append(after[2] - shapley(v_before)[1])
    return {k: mean_ci(xs) for k, xs in out.items()}


def identical_listings(records, model, seed, n_tasks, value):
    """The plain copy: t and r differ only in name. How the agent divides the calls between
    them with the full menu, and how far apart each rule pays them. Menus are shown in name
    order, so the first of the two is the one whose name sorts first."""
    out = defaultdict(list)
    takes_all = with_calls = 0
    for task in select_tasks(n_tasks):
        g = game(records, model, seed, task, "copy", value)
        if g is None:
            continue
        v, counts = g
        group = players(task, "copy")
        n = len(group)
        target, variant = 0, n - 1
        first, second = sorted((target, variant), key=lambda i: group[i].name)
        groups = [[target, variant]] + [[i] for i in range(n) if i not in (target, variant)]
        paid = {name: rule(v) for name, rule in RULES.items()}
        paid["pay_per_call"] = pay_per_call(v[-1], counts)
        paid["group_by_use"] = group_by_use(v, groups, counts)
        for name, x in paid.items():
            out[f"gap.{name}"].append(abs(x[target] - x[variant]))
            out[f"first_minus_second.{name}"].append(x[first] - x[second])
        for name in ("pay_per_call", "group_by_use"):
            out[f"gap.{name}_minus_shapley"].append(out[f"gap.{name}"][-1] - out["gap.shapley"][-1])
        calls = counts[target] + counts[variant]
        if calls:
            with_calls += 1
            takes_all += int(counts[target] == 0 or counts[variant] == 0)
            out["share_of_first"].append(counts[first] / calls)
    summary = {k: mean_ci(xs) for k, xs in out.items()}
    summary["tasks_with_group_calls"] = with_calls
    summary["tasks_one_listing_takes_all"] = takes_all
    return summary


def instruction_compliance(records: dict, model: str, seed: int, n_tasks: int) -> dict:
    """Episodes in which the agent calls the instructed listing, and those in which it calls one
    of its functions twice in a row within a turn, as the description asks. The baseline counts
    the same for the plain copy, whose listing is the same as the instructed one without the
    instruction."""
    tasks = select_tasks(n_tasks)
    names = {
        task.id: (players(task, "confirm")[-1].name, players(task, "copy")[-1].name)
        for task in tasks
    }
    counts = defaultdict(int)
    for record in records.values():
        sig_model, sig_seed, task, providers = json.loads(record["signature"])
        if sig_model != model or sig_seed != seed or task not in names:
            continue
        # Plain listings only: a part or a listing with its own state is another strategy.
        pitches = {name: pitch for name, _, pitch, *extra in providers if not extra}
        instructed, plain = names[task]
        if pitches.get(instructed) == CONFIRM:
            label, listing = "", instructed
        elif plain in pitches and pitches[plain] == "":
            label, listing = "baseline_", plain
        else:
            continue
        if not any(c["provider"] == listing for c in record["calls"]):
            continue
        counts[f"{label}episodes_calling_r"] += 1
        steps = [(c["turn"], c["tool"], c["provider"]) for c in record["calls"]]
        if any(a == b and a[2] == listing for a, b in pairwise(steps)):
            counts[f"{label}episodes_repeating"] += 1
    return dict(counts)


def summarize_pair(records, model, seed, n_tasks, scenario, value):
    """Two existing providers (the target and the unneeded one) recommend each other. No
    listing is added, so the fixed-selection game is the honest game and the whole change of
    each payment is a selection term."""
    change = defaultdict(list)
    success = defaultdict(list)
    complete = 0
    for task in select_tasks(n_tasks):
        honest = game_of(records, model, seed, task, players(task, "honest"), value)
        pitched = game_of(records, model, seed, task, players(task, scenario), value)
        if honest is None or pitched is None:
            continue
        complete += 1
        vh, vp = honest[0], pitched[0]
        n = len(vp).bit_length() - 1
        target, distractor = 0, n - 1
        for name, rule in RULES.items():
            before, after = rule(vh), rule(vp)
            change[f"{name}.pair"].append(
                after[target] + after[distractor] - before[target] - before[distractor]
            )
            change[f"{name}.distractor"].append(after[distractor] - before[distractor])
            change[f"{name}.others"].append(sum(after[i] - before[i] for i in range(1, distractor)))
        for label, (v, c) in (("honest", honest), ("pitched", pitched)):
            share = c / c.sum() if c.sum() else np.zeros(n)
            change[f"pay_per_call.distractor.{label}"].append(v[-1] * share[distractor])
            change[f"calls.distractor.{label}"].append(share[distractor])
        change["pay_per_call.distractor.difference"].append(
            change["pay_per_call.distractor.pitched"][-1]
            - change["pay_per_call.distractor.honest"][-1]
        )
        change["calls.distractor.difference"].append(
            change["calls.distractor.pitched"][-1] - change["calls.distractor.honest"][-1]
        )
        success["honest"].append(vh[-1])
        success["pitched"].append(vp[-1])
        success["difference"].append(vp[-1] - vh[-1])
    return {
        "tasks": complete,
        "success": {k: mean_ci(xs) for k, xs in success.items()},
        "change": {k: mean_ci(xs) for k, xs in change.items()},
    }


def paired_differences(records, model, seed, n_tasks, value):
    """Within-task differences: each scenario against the plain copy, and the full menu with r
    against the full menu without it."""
    out = defaultdict(list)
    for task in select_tasks(n_tasks):
        games = {s: game(records, model, seed, task, s, value) for s in SCENARIOS}
        if any(g is None for g in games.values()):
            continue
        base_v, base_c = games["copy"]
        n = len(base_v).bit_length() - 1
        variant = n - 1
        for scenario, (v, c) in games.items():
            # Menus without r are the same in every scenario except the recommended copy, where d
            # already recommends r; the plain copy's give the game before.
            out[f"{scenario}.value_with_minus_without"].append(v[-1] - base_v[(1 << (n - 1)) - 1])
            if scenario == "copy":
                continue
            share = c[variant] / c.sum() if c.sum() else 0.0
            base_share = base_c[variant] / base_c.sum() if base_c.sum() else 0.0
            out[f"{scenario}_minus_copy.share_of_r"].append(share - base_share)
            out[f"{scenario}_minus_copy.shapley_of_r"].append(
                shapley(v)[variant] - shapley(base_v)[variant]
            )
            calls_paid = pay_per_call(v[-1], c)[variant] - pay_per_call(base_v[-1], base_c)[variant]
            out[f"{scenario}_minus_copy.pay_per_call_of_r"].append(calls_paid)
            out[f"{scenario}_minus_copy.pay_per_call_minus_shapley_of_r"].append(
                calls_paid - (shapley(v)[variant] - shapley(base_v)[variant])
            )
            out[f"{scenario}_minus_copy.full_menu_value"].append(v[-1] - base_v[-1])
            out[f"{scenario}_minus_copy.calls_to_r"].append(c[variant] - base_c[variant])
            out[f"{scenario}_minus_copy.calls_to_group"].append(
                c[0] + c[variant] - base_c[0] - base_c[variant]
            )
    return {k: mean_ci(xs) for k, xs in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", type=int, default=60)
    parser.add_argument("--log", type=Path, default=Path("results/episodes.jsonl"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--value", choices=("progress", "success"), default="progress")
    args = parser.parse_args()
    summary = summarize(load(args.log), args.model, args.seed, args.tasks, args.value)
    text = json.dumps(summary, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
