import numpy as np
import pytest

from wice.values import (
    banzhaf,
    dividends,
    group_by_use,
    leave_one_out,
    owen,
    restrict,
    shapley,
)


def game(n, f):
    return np.array([f(mask) for mask in range(1 << n)], dtype=float)


def random_game(n, seed):
    v = np.random.default_rng(seed).random(1 << n)
    v[0] = 0.0
    return v


def test_shapley_glove_game():
    # Player 0 holds a left glove, players 1 and 2 right gloves; a pair is worth 1.
    v = game(3, lambda m: float(bool(m & 1) and bool(m & 6)))
    assert shapley(v) == pytest.approx([2 / 3, 1 / 6, 1 / 6])


def test_shapley_is_efficient():
    v = random_game(5, 1)
    assert shapley(v).sum() == pytest.approx(v[-1] - v[0])


def test_banzhaf_glove_game():
    v = game(3, lambda m: float(bool(m & 1) and bool(m & 6)))
    assert banzhaf(v) == pytest.approx([3 / 4, 1 / 4, 1 / 4])


def test_leave_one_out_pays_nothing_to_perfect_substitutes():
    # Players 0 and 1 are interchangeable; either one achieves the task.
    v = game(2, lambda m: float(m != 0))
    assert leave_one_out(v) == pytest.approx([0, 0])
    assert shapley(v) == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize("seed", range(3))
def test_owen_with_singletons_or_one_group_is_shapley(seed):
    v = random_game(4, seed)
    assert owen(v, [[0], [1], [2], [3]]) == pytest.approx(shapley(v))
    assert owen(v, [[0, 1, 2, 3]]) == pytest.approx(shapley(v))


def test_owen_is_efficient_and_pays_groups_their_quotient_shapley():
    v = random_game(4, 7)
    groups = [[0, 1], [2], [3]]
    phi = owen(v, groups)
    assert phi.sum() == pytest.approx(v[-1])
    quotient = game(3, lambda q: v[(3 if q & 1 else 0) | (4 if q & 2 else 0) | (8 if q & 4 else 0)])
    assert [phi[0] + phi[1], phi[2], phi[3]] == pytest.approx(shapley(quotient))


def test_owen_rejects_a_non_partition():
    with pytest.raises(ValueError):
        owen(random_game(3, 0), [[0, 1], [1, 2]])


def test_restrict_keeps_menus_without_the_dropped_players():
    v = random_game(3, 2)
    sub = restrict(v, [0, 2])
    assert list(sub) == pytest.approx([v[0], v[1], v[4], v[5]])


def test_values_reject_a_game_of_wrong_size():
    with pytest.raises(ValueError):
        shapley(np.zeros(6))


def essential_game(m, with_copy=True):
    """m providers that are all needed (player 0 is the target), one distractor (player m),
    and, if with_copy, a copy of the target (player m + 1)."""
    n = m + 2 if with_copy else m + 1

    def value(mask):
        target = bool(mask & 1) or (with_copy and bool(mask >> (m + 1) & 1))
        return float(target and all(mask >> j & 1 for j in range(1, m)))

    return game(n, value)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_closed_forms_for_a_copy_of_an_essential_provider(m):
    v, base = essential_game(m), essential_game(m, with_copy=False)
    s, s0 = shapley(v), shapley(base)
    assert s0[0] == pytest.approx(1 / m)
    assert s[0] + s[-1] == pytest.approx(2 / (m * (m + 1)))
    assert s[-1] == pytest.approx(1 / (m * (m + 1)))
    for j in range(1, m):
        assert s[j] == pytest.approx((m + 2) / (m * (m + 1)))
    b, b0 = banzhaf(v), banzhaf(base)
    assert b[0] + b[-1] == pytest.approx(b0[0])
    assert b[-1] == pytest.approx(0.5**m)
    assert leave_one_out(v)[[0, -1]] == pytest.approx([0, 0])


@pytest.mark.parametrize("m", [1, 2, 3])
def test_grouping_equivalent_providers_restores_the_group_payment(m):
    v, base = essential_game(m), essential_game(m, with_copy=False)
    groups = [[0, m + 1]] + [[j] for j in range(1, m + 1)]
    counts = np.zeros(m + 2)
    counts[0] = 5  # only the original is called; the copy never is
    phi = group_by_use(v, groups, counts)
    assert phi[0] == pytest.approx(shapley(base)[0])
    assert phi[-1] == 0
    assert phi.sum() == pytest.approx(v[-1])


def test_a_group_with_no_calls_splits_equally():
    v = essential_game(1)
    phi = group_by_use(v, [[0, 2], [1]], np.zeros(3))
    assert phi[0] == pytest.approx(phi[2])


def test_dividends_of_a_unanimity_game_and_their_shapley_split():
    # Unanimity on {0, 2} among three players, plus a dividend of 0.5 on {1}.
    v = np.array([float((m & 5) == 5) + 0.5 * float(m >> 1 & 1) for m in range(8)])
    d = dividends(v)
    assert d[5] == pytest.approx(1.0)
    assert d[2] == pytest.approx(0.5)
    assert sum(abs(d[m]) for m in range(8) if m not in (2, 5)) == pytest.approx(0)
    # The Shapley value splits each dividend equally among its members.
    assert list(shapley(v)) == pytest.approx([0.5, 0.5, 0.5])
