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
WHEEL = 10  # fewest teeth on the wheel a worm turns: the lowest in table 15-10 of Shigley's Mechanical Engineering Design, which goes from 40 for blunt teeth down to 10 for sharp ones
ROUND = 0.3  # share of pairs whose ratio is made of numbers up to 5
ONE_AXIS = {"planetary": 1.0, "planetary, clutch": 1.0, "two pairs": 0.15, "three pairs": 0.1, "belt, pair": 0.1, "pair, belt": 0.1, "linkage": 0.05}  # chance that the crank and the output turn about the same line. The other layouts can't
SAME_SIZE = 0.8  # chance that both pairs of such a train have teeth of one size
RING_ROOM = 8  # closer than this and the teeth of a gear inside a ring foul each other


@dataclass(frozen=True)
class Space:
    """Which tooth counts are considered."""

    least: int = 5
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
            out[kind] = share * _even((a >= 1) & (a <= STARTS) & (b >= max(space.least, WHEEL)))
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


def axis_odds(space: Space, shared: bool | None) -> dict[str, float]:
    """What seeing the crank and the output on one axis, or not, does to the chance of each layout. None is not knowing."""
    if shared is None:
        return dict.fromkeys(LAYOUTS, 1.0)
    fits = {name: ONE_AXIS.get(name, 0.0) if shared else 1 - ONE_AXIS.get(name, 0.0) for name in LAYOUTS}
    whole = sum(LAYOUTS[name] * p for name, p in fits.items())
    return {name: p / whole for name, p in fits.items()}


def across(kind: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How far apart a pair's shafts are, in halves of a tooth size. -1 when its teeth don't say."""
    if kind in ("external", "internal"):
        return a + b if kind == "external" else abs(a - b)
    return np.full(np.shape(a), -1)


@lru_cache
def level_share(space: Space) -> float:
    """Chance that two pairs in a row are equally far across, among trains whose teeth could say so."""
    table = pairs(space)
    a, b = np.indices((space.most + 1, space.most + 1))
    far = {k: across(k, a, b) for k in ("external", "internal")}
    equal = every = 0.0
    for first in far:
        for second in far:
            for gear in range(space.least, space.most + 1):  # the hidden shaft's first gear, because equal ones are an idler
                p, q = table[first][:, gear], table[second].copy()
                if first == second == "external":
                    q[gear] = 0
                sums = np.bincount(far[second].ravel(), q.ravel(), minlength=2 * space.most + 1)
                every += p.sum() * q.sum()
                equal += p @ sums[far[first][:, gear]]
    return float(equal / every)
