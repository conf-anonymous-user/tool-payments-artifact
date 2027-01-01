"""Payment rules over a game given as v[mask] for every subset of n players.

Bit i of a mask is player i. All rules here are exact; n is small (at most 8).
"""

from itertools import combinations
from math import factorial

import numpy as np


def _check(v: np.ndarray) -> int:
    n = len(v).bit_length() - 1
    if len(v) != 1 << n:
        raise ValueError("v must have 2^n entries")
    return n


def shapley(v: np.ndarray) -> np.ndarray:
    n = _check(v)
    weight = [factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)]
    phi = np.zeros(n)
    for mask in range(1 << n):
        s = mask.bit_count()
        for i in range(n):
            if not mask >> i & 1:
                phi[i] += weight[s] * (v[mask | 1 << i] - v[mask])
    return phi


def banzhaf(v: np.ndarray) -> np.ndarray:
    n = _check(v)
    phi = np.zeros(n)
    for mask in range(1 << n):
        for i in range(n):
            if not mask >> i & 1:
                phi[i] += v[mask | 1 << i] - v[mask]
    return phi / (1 << (n - 1))


def leave_one_out(v: np.ndarray) -> np.ndarray:
    n = _check(v)
    full = (1 << n) - 1
    return np.array([v[full] - v[full & ~(1 << i)] for i in range(n)])


def dividends(v: np.ndarray) -> np.ndarray:
    """Harsanyi dividends: d[T] = sum over S subset of T of (-1)^(|T|-|S|) v[S], so that
    v = sum over T of d[T] times the unanimity game on T."""
    n = _check(v)
    d = np.array(v, dtype=float)
    # Moebius inversion, one player at a time.
    for i in range(n):
        for mask in range(1 << n):
            if mask >> i & 1:
                d[mask] -= d[mask & ~(1 << i)]
    return d


def owen(v: np.ndarray, groups: list) -> np.ndarray:
    """Owen value for the coalition structure `groups` (a partition of the players): the
    average marginal contribution over the orders in which each group's members are
    contiguous."""
    n = _check(v)
    if sorted(i for g in groups for i in g) != list(range(n)):
        raise ValueError("groups must partition the players")
    m = len(groups)
    group_mask = [sum(1 << i for i in g) for g in groups]
    phi = np.zeros(n)
    for k, group in enumerate(groups):
        others = [j for j in range(m) if j != k]
        b = len(group)
        for r in range(m):
            w_outer = factorial(r) * factorial(m - r - 1) / factorial(m)
            for chosen in combinations(others, r):
                base = sum(group_mask[j] for j in chosen)
                for i in group:
                    mates = [x for x in group if x != i]
                    for t in range(b):
                        w = w_outer * factorial(t) * factorial(b - t - 1) / factorial(b)
                        for subset in combinations(mates, t):
                            mask = base | sum(1 << x for x in subset)
                            phi[i] += w * (v[mask | 1 << i] - v[mask])
    return phi


def restrict(v: np.ndarray, keep: list) -> np.ndarray:
    """The subgame on the players in `keep` (in that order): menus without the others."""
    out = np.zeros(1 << len(keep))
    for sub in range(1 << len(keep)):
        mask = sum(1 << keep[j] for j in range(len(keep)) if sub >> j & 1)
        out[sub] = v[mask]
    return out


def call_shares(counts: np.ndarray) -> np.ndarray:
    total = counts.sum()
    return counts / total if total else np.zeros_like(counts, dtype=float)


def group_by_use(v: np.ndarray, groups: list, counts: np.ndarray) -> np.ndarray:
    """Owen payments to each group of equivalent providers, split inside the group by the
    members' shares of calls. A group with no calls splits its payment equally."""
    phi = owen(v, groups)
    out = np.zeros_like(phi)
    for group in groups:
        total = sum(phi[i] for i in group)
        calls = np.array([counts[i] for i in group], dtype=float)
        shares = calls / calls.sum() if calls.sum() > 0 else np.full(len(group), 1 / len(group))
        for i, share in zip(group, shares):
            out[i] = total * share
    return out
