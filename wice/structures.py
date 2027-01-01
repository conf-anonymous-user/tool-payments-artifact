"""Listing structures: an owner lists a tool t as several listings, and the tool works in a menu
when the listings present form a winning set (copies: any one; parts: all; bundles: any k).

Under fixed selection the game with the listings is determined by the game before, v_B, in which
player 0 is t. What the owner is paid then has a closed form (the listing-structures theorem),
which `owner_payment` evaluates and the tests compare with the values of the explicit game.
"""

from math import comb

import numpy as np
from numpy.polynomial import Polynomial

from wice.values import banzhaf, leave_one_out, shapley

RULES = {"shapley": shapley, "banzhaf": banzhaf, "leave_one_out": leave_one_out}


def threshold(listings: int, needed: int) -> list:
    """The structure in which any `needed` of the listings make the tool work."""
    return [mask.bit_count() >= needed for mask in range(1 << listings)]


def listing_game(v_before: np.ndarray, winning: list) -> np.ndarray:
    """The fixed-selection game with t replaced by listings. Players: the listings, then the
    other players of v_before in their order."""
    listings = len(winning).bit_length() - 1
    others = len(v_before).bit_length() - 2
    v = np.zeros(1 << (listings + others))
    for mask in range(len(v)):
        rest = (mask >> listings) << 1
        v[mask] = v_before[rest | 1] if winning[mask & ((1 << listings) - 1)] else v_before[rest]
    return v


def mean_marginals(v_before: np.ndarray) -> list:
    """D_t(s): the mean marginal contribution of t to the sets of s other players."""
    others = len(v_before).bit_length() - 2
    sums = [0.0] * (others + 1)
    for rest in range(1 << others):
        sums[rest.bit_count()] += v_before[(rest << 1) | 1] - v_before[rest << 1]
    return [total / comb(others, s) for s, total in enumerate(sums)]


def _binomial_mix(weights: list) -> Polynomial:
    """sum_s weights[s] q^s (1 - q)^(k - s), k = len(weights) - 1."""
    k = len(weights) - 1
    q, rest = Polynomial([0, 1]), Polynomial([1, -1])
    return sum((w * q**s * rest ** (k - s) for s, w in enumerate(weights)), Polynomial([0]))


def reliability(winning: list) -> Polynomial:
    """h_W(q): the probability that the listings present form a winning set when each is present
    independently with probability q."""
    listings = len(winning).bit_length() - 1
    counts = [0] * (listings + 1)
    for mask, wins in enumerate(winning):
        counts[mask.bit_count()] += bool(wins)
    return _binomial_mix(counts)


def expected_marginal(v_before: np.ndarray) -> Polynomial:
    """g_t(q): the expected marginal contribution of t to a random set of the other players,
    each present independently with probability q."""
    d = mean_marginals(v_before)
    return _binomial_mix([comb(len(d) - 1, s) * x for s, x in enumerate(d)])


def owner_payment(v_before: np.ndarray, winning: list) -> dict:
    """What the owner of the listings is paid in total, by the closed form."""
    slope, g = reliability(winning).deriv(), expected_marginal(v_before)
    integral = (slope * g).integ()
    return {
        "shapley": integral(1.0) - integral(0.0),
        "banzhaf": slope(0.5) * g(0.5),
        "leave_one_out": slope(1.0) * g(1.0),
    }


def shapley_bounds(v_before: np.ndarray, grid: int = 1001) -> tuple:
    """The infimum and supremum of the owner's Shapley payment over all listing structures: the
    extremes of g_t on [0, 1], on a grid."""
    values = expected_marginal(v_before)(np.linspace(0.0, 1.0, grid))
    return float(values.min()), float(values.max())
