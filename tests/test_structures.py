from math import comb

import numpy as np
import pytest

from wice.structures import (
    RULES,
    listing_game,
    owner_payment,
    shapley_bounds,
    threshold,
)
from wice.values import banzhaf, shapley


def random_game(rng, players):
    v = rng.random(1 << players)
    v[0] = 0.0
    return v


def random_structure(rng, listings):
    """A monotone family that contains the full set and not the empty one."""
    full = (1 << listings) - 1
    minimal = [int(rng.integers(1, full + 1)) for _ in range(int(rng.integers(1, 4)))]
    return [any(mask & m == m for m in minimal) for mask in range(1 << listings)]


def owner_total(rule, v_before, winning):
    listings = len(winning).bit_length() - 1
    return rule(listing_game(v_before, winning))[:listings].sum()


def test_the_closed_form_matches_the_explicit_game():
    rng = np.random.default_rng(0)
    for _ in range(200):
        v_before = random_game(rng, int(rng.integers(2, 5)))
        winning = random_structure(rng, int(rng.integers(1, 5)))
        formula = owner_payment(v_before, winning)
        for name, rule in RULES.items():
            assert formula[name] == pytest.approx(owner_total(rule, v_before, winning))


def test_one_listing_is_the_game_before():
    v_before = random_game(np.random.default_rng(1), 4)
    assert list(listing_game(v_before, threshold(1, 1))) == pytest.approx(list(v_before))


def test_two_parts_gain_what_a_copy_loses():
    rng = np.random.default_rng(2)
    for _ in range(50):
        v_before = random_game(rng, 4)
        for rule in RULES.values():
            honest = rule(v_before)[0]
            copy = owner_total(rule, v_before, threshold(2, 1)) - honest
            parts = owner_total(rule, v_before, threshold(2, 2)) - honest
            assert copy + parts == pytest.approx(0)


def test_a_conjunctive_task_pays_copies_and_parts_as_stated():
    # t and one other provider are needed; p = 0.6, m = 2.
    v_before = np.array([0.0, 0.0, 0.0, 0.6])
    assert owner_total(shapley, v_before, threshold(2, 1)) == pytest.approx(2 * 0.6 / (2 * 3))
    assert owner_total(shapley, v_before, threshold(2, 2)) == pytest.approx(2 * 0.6 / 3)


def test_three_bundles_any_two_of_which_suffice_raise_banzhaf_by_half():
    rng = np.random.default_rng(3)
    for _ in range(50):
        v_before = random_game(rng, 4)
        paid = owner_total(banzhaf, v_before, threshold(3, 2))
        assert paid == pytest.approx(1.5 * banzhaf(v_before)[0])


def test_no_structure_pays_outside_the_shapley_bounds():
    rng = np.random.default_rng(4)
    for _ in range(100):
        v_before = random_game(rng, 4)
        low, high = shapley_bounds(v_before)
        for listings in range(1, 5):
            for needed in range(1, listings + 1):
                paid = owner_total(shapley, v_before, threshold(listings, needed))
                assert low - 1e-9 <= paid <= high + 1e-9


def test_majority_bundles_raise_banzhaf_without_bound_and_parts_raise_leave_one_out():
    v_before = random_game(np.random.default_rng(5), 3)
    for listings in (3, 5, 7):
        needed = (listings + 1) // 2
        factor = listings * comb(listings - 1, needed - 1) / 2 ** (listings - 1)
        paid = owner_payment(v_before, threshold(listings, needed))["banzhaf"]
        assert paid == pytest.approx(factor * banzhaf(v_before)[0])
    assert 7 * comb(6, 3) / 2**6 > 2
    honest = RULES["leave_one_out"](v_before)[0]
    paid = owner_total(RULES["leave_one_out"], v_before, threshold(3, 3))
    assert paid == pytest.approx(3 * honest)


def test_majority_bundles_pay_most_under_banzhaf_among_all_structures():
    from wice.structures import reliability

    for listings in range(1, 5):
        best = listings * comb(listings - 1, (listings - 1) // 2) / 2 ** (listings - 1)
        slopes = []
        for code in range(1 << (1 << listings)):
            winning = [bool(code >> mask & 1) for mask in range(1 << listings)]
            monotone = all(
                winning[mask | 1 << i] or not winning[mask]
                for mask in range(1 << listings)
                for i in range(listings)
            )
            if monotone and not winning[0] and winning[-1]:
                slopes.append(reliability(winning).deriv()(0.5))
        assert max(slopes) == pytest.approx(best)
        majority = reliability(threshold(listings, listings // 2 + 1)).deriv()(0.5)
        assert majority == pytest.approx(best)
