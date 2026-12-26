"""How likely each kind of machine is before anything has been seen.

Nobody we found has counted what hand-turned machines are made of, so every share here is a guess, and a mild one. They
are never tuned to a score. What is certain is the arithmetic: the shares of everything, listed or not, add up to 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

LAYOUTS = {
    "pair": 0.40 * 0.8,
    "pair, clutch": 0.40 * 0.2,
    "two pairs": 0.25,
    "three pairs": 0.08,
    "planetary": 0.07 * 0.8 / 3,
    "planetary, clutch": 0.07 * 0.2,
    "pair, planetary": 0.07 * 0.8 / 3,
    "planetary, pair": 0.07 * 0.8 / 3,
    "belt": 0.05,
    "belt, pair": 0.025,
    "pair, belt": 0.025,
    "linkage": 0.10,  # waits for job 17, so it's never listed
}
KINDS = {"external": 0.70, "chain": 0.08, "internal": 0.07, "idler": 0.07, "crown": 0.03, "crown_reversed": 0.03, "worm": 0.02}
WAY = {"external": -1, "chain": 1, "internal": 1, "idler": 1, "crown": 1, "crown_reversed": -1, "worm": 1}
SEATS = [("ring", "carrier", "sun"), ("carrier", "ring", "sun"), ("sun", "ring", "carrier"), ("carrier", "sun", "ring"), ("ring", "sun", "carrier"), ("sun", "carrier", "ring")]  # turned, fixed, driven
SMOOTH = {"belt": 0.4, "crossed belt": 0.2, "friction": 0.4}
STARTS = 4  # threads on a worm
ROUND = 0.3  # share of pairs whose ratio is made of numbers up to 5
RING_ROOM = 8  # closer than this and the teeth of a gear inside a ring foul each other


@dataclass(frozen=True)
class Space:
    """Which tooth counts are considered."""

    least: int = 8
    most: int = 80
    sun: int = 60
    ring: int = 120


@lru_cache
def pairs(space: Space = Space()) -> dict[str, np.ndarray]:
    """For each kind of pair, the chance of every (teeth_a, teeth_b), used as indices. All of them add up to 1."""
    a, b = np.indices((space.most + 1, space.most + 1))
    gears = (a >= space.least) & (b >= space.least)
    out = {}
    for kind, share in KINDS.items():
        if kind == "worm":
            out[kind] = share * _even((a >= 1) & (a <= STARTS) & (b >= space.least))
            continue
        fits = gears & (abs(a - b) >= RING_ROOM) if kind == "internal" else gears
        out[kind] = share * _teeth(fits, a, b)
    whole = sum(t.sum() for t in out.values())
    return {kind: t / whole for kind, t in out.items()}


def _even(fits: np.ndarray) -> np.ndarray:
    return fits / max(1, fits.sum())


def _teeth(fits: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Any allowed pair, with some preference for round ratios, each ratio and each size of it being equally likely."""
    common = np.gcd(a, b).clip(1)
    p, q = a // common, b // common
    round_ones = fits & (p <= 5) & (q <= 5)
    if not round_ones.any():
        return _even(fits)
    ratio = np.where(round_ones, p * 6 + q, 0)
    sizes = np.bincount(ratio[round_ones], minlength=36)
    each = np.where(round_ones, 1 / sizes[ratio].clip(1), 0) / (sizes > 0).sum()
    return (1 - ROUND) * _even(fits) + ROUND * each


@lru_cache
def allowed_share(space: Space, count: int) -> float:
    """What is left of `count` pairs in a row without those where two outside gears on one shaft have the same size. They
    are one gear, an idler, which counts as a kind of pair. Three pairs in a row never hold an idler."""
    table = pairs(space)
    touching = ("external", "idler") if count == 2 else ("external",)
    kinds = [k for k in table if count == 2 or k != "idler"]
    meet = sum(table[k] for k in touching)
    other = sum(table[k] for k in kinds if k not in touching)
    whole = meet.sum() + other.sum()
    meet, other = meet / whole, other / whole
    outside, rest = meet.sum(axis=0), other.sum(axis=0)  # by the size of the last gear, and whether it could touch the next
    for _ in range(count - 1):
        total = outside.sum() + rest.sum()
        outside, rest = (total - outside) @ meet, total * other.sum(axis=0)
    return float(outside.sum() + rest.sum())
