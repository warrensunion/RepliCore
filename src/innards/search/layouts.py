"""Every machine of each layout whose ratio is close enough, as arrays.

A train's score needs only the teeth of its first and last gear and, for each hidden shaft, the ratio of the two gears on
it. So those come first, and the gears that give such a ratio are looked up in a sorted list.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import product

import numpy as np

from ..mechanism import GROUND, Clutch, Mechanism, Mesh, Planetary, Shaft
from .prior import KINDS, LAYOUTS, SAME_SIZE, SEATS, SMOOTH, STARTS, WAY, Space, across, allowed_share, level_share, pairs
from .sound import Tones

NAMES = tuple(KINDS)
WAYS = np.array([WAY[k] for k in NAMES])
TOUCHING = np.isin(NAMES, ("external", "idler"))  # two of these on one shaft with equal gears are a single gear
IDLER = 24  # its size can't be told from outside, so any will do
FREE = 0.1, 10.0  # speed ratios that a belt or friction wheel may have
SMOOTH_WAY = {"belt": 1, "crossed belt": -1, "friction": -1}


@dataclass(frozen=True)
class Look:
    """What a list has to fit."""

    space: Space
    low: float  # turns of the output per turn of the crank, without the sign
    high: float
    way: int  # the sign
    tones: Tones
    odds: Callable[[np.ndarray], np.ndarray]  # log density of a signed ratio
    clutch_odds: Callable[[np.ndarray], np.ndarray]  # the same behind a one-way clutch
    shared: bool | None = None  # whether the crank and the output turn about one axis. None when nobody knows
    clutch_way: int = 1  # how the output turns while the crank drives it
    cut: float = 14.0  # a machine this many nats below the best of its layout is forgotten
    most: int = 20_000  # and no layout keeps more than this
    starts: int = 400_000  # three pairs: how many choices of the outer gears and first hidden shaft are followed up

    @property
    def logs(self) -> tuple[float, float]:
        with np.errstate(divide="ignore"):
            return float(np.log(self.low)), float(np.log(self.high))


@dataclass
class Rows:
    """Machines of one layout. `lost` is what the forgotten ones add up to: prior x fit x sound."""

    layout: str
    prior: np.ndarray  # logs, all three
    fit: np.ndarray
    sound: np.ndarray
    make: Callable[[int], Mechanism]
    lost: float = 0.0

    @property
    def score(self) -> np.ndarray:
        return self.prior + self.fit + self.sound


# --- pairs in a row -------------------------------------------------------------------------------------------------


def one_pair(look: Look, clutch: bool = False) -> Rows:
    name = "pair, clutch" if clutch else "pair"
    table, every = _tables(look.space), _geared(look.space)
    a, b = every.top, every.bottom
    near = (a / b >= look.low) & (a / b <= look.high)
    a, b = a[near], b[near]
    kind, i = np.nonzero((table[:, a, b] > 0) & (WAYS == look.way)[:, None])
    a, b = a[i], b[i]
    fit = (look.clutch_odds if clutch else look.odds)(look.way * a / b)
    prior = np.log(LAYOUTS[name]) + np.log(table[kind, a, b])
    end = (Clutch("", "", look.clutch_way),) if clutch else ()
    return Rows(name, prior, fit, look.tones.crank[a], lambda n: _build((NAMES[kind[n]], a[n], b[n]), *end))


def two_pairs(look: Look) -> Rows:
    table, hidden = _tables(look.space), _hidden(look.space)
    share = np.log(LAYOUTS["two pairs"] / allowed_share(look.space, 2))
    ends, (low, high) = _geared(look.space), look.logs
    row, h = hidden.between(ends.log - high, ends.log - low)
    a, d, b, c = ends.top[row], ends.bottom[row], hidden.top[h], hidden.bottom[h]
    chance = _in_blocks(lambda a, b, c, d: _in_a_row(look.space, look.way, (a, b), (c, d)), a, b, c, d)
    fit = _in_blocks(lambda a, b, c, d: look.odds(look.way * (a / b) * (c / d)), a, b, c, d)
    keep, lost = _best(look, share + _log(chance) + fit + look.tones.both[a, d])
    a, b, c, d, fit = a[keep], b[keep], c[keep], d[keep], fit[keep]
    each = table[:, None, a, b] * table[None, :, c, d] * (WAYS[:, None] * WAYS == look.way)[:, :, None]
    each[np.ix_(TOUCHING, TOUCHING)] *= b != c
    j, k, i = np.nonzero(each)
    a, b, c, d = a[i], b[i], c[i], d[i]
    make = lambda n: _build((NAMES[j[n]], a[n], b[n]), (NAMES[k[n]], c[n], d[n]))
    prior = share + np.log(each[j, k, i]) + (_level(look, j, k, a, b, c, d) if look.shared else 0.0)
    return Rows("two pairs", prior, fit[i], look.tones.both[a, d], make, lost)


def _level(look: Look, j, k, a, b, c, d) -> np.ndarray:
    """On one axis, both pairs reach equally far across. With teeth of one size, their sums are then equal."""
    far = [np.select([kind == NAMES.index(n) for n in ("external", "internal")], [across(n, x, y) for n in ("external", "internal")], -1) for kind, x, y in ((j, a, b), (k, c, d))]
    say = (far[0] >= 0) & (far[1] >= 0)
    equal = np.where(far[0] == far[1], SAME_SIZE / level_share(look.space), 0.0) + 1 - SAME_SIZE
    return np.log(np.where(say, equal, 1.0))


def three_pairs(look: Look) -> Rows:
    """One entry for each set of tooth counts, with the odds of every kind of pair that has them. There are tens of
    millions that fit the ratio, so it goes by the sound first, and looks up the second hidden shaft only for the best."""
    hidden, ends, gears, (low, high) = _hidden(look.space), _geared(look.space), _drivers(look.space), look.logs
    log, size, start = hidden.families
    tone = gears[:, None] / np.exp(log)
    middle = look.tones.together((tone.ravel(), "crank")).reshape(tone.shape)  # what the second tone adds, by crank gear and first hidden shaft
    m, n = np.nonzero(look.tones.meet(gears[:, None], np.exp(-log)))
    middle[m, n] = look.tones.together((gears[m].astype(float), "crank"), (tone[m, n], "crank")) - look.tones.crank[gears[m]]
    middle = middle.astype(np.float32)
    on_crank, outer = np.searchsorted(gears, ends.top), look.tones.both[ends.top, ends.bottom]
    near = np.argsort(-outer, kind="stable")[: max(1, look.starts * 10 // len(log))]
    guess = outer[near, None].astype(np.float32) + middle[on_crank[near]]
    # Lines that the middle tone shares with the last one are still counted twice here, so this cut has to be a loose one.
    some = guess.ravel()[::16]
    enough = np.partition(some, -(look.starts // 16))[-(look.starts // 16)] if look.starts < guess.size else -np.inf
    at = np.flatnonzero(guess.ravel() >= max(guess.max() - 1.5 * look.cut, enough))
    guess = guess.ravel()[at].astype(float)
    i, g = at // len(log), at % len(log)
    looked_at = float((np.exp(guess) * size[g]).sum())
    everything = float((np.exp(outer) * (np.exp(middle) * size).sum(axis=1)[on_crank]).sum())
    aim = ends.log[near[i]] - log[g]
    row, h = _spans(np.searchsorted(log, aim - high - 1e-12, "left"), np.searchsorted(log, aim - low + 1e-12, "right"))
    a, f, g = ends.top[near[i[row]]], ends.bottom[near[i[row]]], g[row]
    fit = _in_blocks(lambda a, f, g, h: look.odds(look.way * a / f / np.exp(log[g] + log[h])), a, f, g, h)
    rough = fit + guess[row] + np.log(size[g] * size[h])
    keep, lost = _best(look, rough)
    per_look = float(np.exp(rough).sum()) / looked_at if looked_at else 0.0
    a, f, g, h, fit, known = a[keep], f[keep], g[keep], h[keep], fit[keep], float(np.exp(rough[keep]).sum())
    sound = look.tones.together((a.astype(float), "crank"), (a / np.exp(log[g]), "crank"), (f * look.tones.ratio, "output"))
    row, x = _spans(start[g], start[g] + size[g])
    more, y = _spans(start[h[row]], start[h[row]] + size[h[row]])
    row, x = row[more], x[more]
    a, b, c, d, e, f = a[row], hidden.top[x], hidden.bottom[x], hidden.top[y], hidden.bottom[y], f[row]
    fit, sound = fit[row], sound[row]
    chance = _in_blocks(lambda a, b, c, d, e, f: _in_a_row(look.space, look.way, (a, b), (c, d), (e, f)), a, b, c, d, e, f)
    prior = np.log(LAYOUTS["three pairs"] / allowed_share(look.space, 3)) + _log(chance)
    listed = float(np.exp(prior + fit + sound).sum())
    lost = (lost + per_look * (everything - looked_at)) * (listed / known if known else 0.0)
    keep, late = _best(look, prior + fit + sound)
    a, b, c, d, e, f = (v[keep] for v in (a, b, c, d, e, f))
    kinds = lru_cache(lambda: _likeliest(look, (a, b), (c, d), (e, f)))  # worked out once, and only if any is wanted
    make = lambda n: _build(*zip(kinds()[n], (a[n], c[n], e[n]), (b[n], d[n], f[n])))
    return Rows("three pairs", prior[keep], fit[keep], sound[keep], make, max(lost, 0.0) + late)


def _in_a_row(space: Space, way: int, *teeth: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Chance of these tooth counts, added up over every kind of pair that turns the output the right way. Goes along the
    train, keeping apart what matters to the next pair: which way it turns, and whether its last gear could be an idler."""
    sums, wide = _sums(space, idlers=len(teeth) == 2), space.most + 1
    (a, b), *rest = teeth
    state = {key: s.take(a * wide + b) for key, s in sums.items()}
    for n, (c, d) in enumerate(rest, 1):
        new = dict.fromkeys(state, 0.0)
        apart, gears = b != c, c * wide + d
        for (touch, turn), s in sums.items():
            chance = s.take(gears)
            for before in (1, -1):
                if n == len(rest) and before * turn != way:
                    continue
                arrive = state[True, before] * apart + state[False, before] if touch else state[True, before] + state[False, before]
                new[touch, before * turn] = new[touch, before * turn] + arrive * chance
        state, b = new, d
    return state[True, way] + state[False, way]


@lru_cache
def _sums(space: Space, idlers: bool) -> dict[tuple[bool, int], np.ndarray]:
    table = _tables(space)
    used = np.ones(len(NAMES), bool) if idlers else np.array(NAMES) != "idler"
    whole = table[used].sum()
    return {(t, w): table[used & (TOUCHING == t) & (WAYS == w)].sum(axis=0) / whole for t in (True, False) for w in (1, -1)}


def _likeliest(look: Look, *teeth: tuple[np.ndarray, np.ndarray]) -> list[tuple[str, ...]]:
    """The kinds of pair that each of these trains most likely has."""
    chance = [_tables(look.space)[:, a, b] for a, b in teeth]
    meets = teeth[0][1] == teeth[1][0], teeth[1][1] == teeth[2][0]
    outside = NAMES.index("external")
    best, which = np.zeros(len(meets[0])), np.zeros(len(meets[0]), int)
    combos = [k for k in product(range(len(NAMES)), repeat=3) if WAYS[list(k)].prod() == look.way and NAMES.index("idler") not in k]
    for n, (i, j, k) in enumerate(combos):
        p = chance[0][i] * chance[1][j] * chance[2][k]
        for (left, right), meet in zip(((i, j), (j, k)), meets):
            if left == right == outside:
                p = np.where(meet, 0.0, p)
        better = p > best
        best[better], which[better] = p[better], n
    names = [tuple(NAMES[i] for i in combo) for combo in combos]
    return [names[n] for n in which.tolist()]


# --- planetary sets -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Planets:
    """Every planetary set in every one of its six seats."""

    sun: np.ndarray
    ring: np.ndarray
    count: np.ndarray
    seat: np.ndarray
    ratio: np.ndarray  # turns of the driven member per turn of the turned one
    tone: np.ndarray  # tooth contacts per turn of the turned one
    pass_by: np.ndarray  # planets passing a spot on the case, per turn of the turned one


@lru_cache
def _planets(space: Space) -> _Planets:
    sun, ring, count, seat = np.meshgrid(np.arange(space.least, space.sun + 1), np.arange(3 * space.least, space.ring + 1), (3, 4, 5), np.arange(6), indexing="ij")
    planet = (ring - sun) / 2
    fits = ((ring - sun) % 2 == 0) & (planet >= space.least) & ((sun + ring) % count == 0)
    fits &= (sun + ring) / 2 * np.sin(np.pi / count) > planet + 2  # or neighbouring planets would touch
    sun, ring, count, seat = sun[fits], ring[fits], count[fits], seat[fits]
    weight = {"sun": sun, "ring": ring, "carrier": -(sun + ring)}  # times the three speeds, these add up to zero
    speed = {name: np.zeros(len(sun)) for name in weight}
    for i, (turned, _, driven) in enumerate(SEATS):
        speed[turned][seat == i] = 1.0
        speed[driven][seat == i] = (-weight[turned] / weight[driven])[seat == i]
    ratio = np.choose(seat, [speed[driven] for _, _, driven in SEATS])
    return _Planets(sun, ring, count, seat, ratio, abs(speed["sun"] - speed["carrier"]) * sun, abs(speed["carrier"]) * count)


def planetary(look: Look, clutch: bool = False) -> Rows:
    name, p = "planetary, clutch" if clutch else "planetary", _planets(look.space)
    i = np.flatnonzero((np.sign(p.ratio) == look.way) & (abs(p.ratio) >= look.low) & (abs(p.ratio) <= look.high))
    fit = (look.clutch_odds if clutch else look.odds)(p.ratio[i])
    prior = np.full(len(i), np.log(LAYOUTS[name] / len(p.sun)))
    end = (Clutch("", "", look.clutch_way),) if clutch else ()
    return Rows(name, prior, fit, _planet_sound(look, p, i), lambda n: _build(_member(p, i[n]), *end))


def with_planetary(look: Look, first: bool) -> Rows:
    """A pair and a planetary set. `first` says that the pair comes first."""
    name = "pair, planetary" if first else "planetary, pair"
    p, every, table, (low, high) = _planets(look.space), _geared(look.space), _tables(look.space), look.logs
    i, j = every.between(low - np.log(abs(p.ratio)), high - np.log(abs(p.ratio)))
    a, b = every.top[j], every.bottom[j]
    turn = look.way * np.sign(p.ratio[i]).astype(int)
    kind, n = np.nonzero((table[:, a, b] > 0) & (WAYS[:, None] == turn))
    i, a, b, turn = i[n], a[n], b[n], turn[n]
    prior = np.log(LAYOUTS[name] / len(p.sun)) + np.log(table[kind, a, b])
    fit = look.odds(turn * a / b * p.ratio[i])
    gear = look.tones.crank[a] if first else look.tones.output[b]
    keep, lost = _best(look, prior + fit + gear)  # the set's own tone takes longer to look up
    kind, i, a, b, prior, fit = (v[keep] for v in (kind, i, a, b, prior, fit))
    sound = _planet_sound(look, p, i, a / b if first else 1.0, (a.astype(float), "crank") if first else (b * look.tones.ratio, "output"))

    def make(n: int) -> Mechanism:
        parts = (NAMES[kind[n]], a[n], b[n]), _member(p, i[n])
        return _build(*(parts if first else parts[::-1]))

    return Rows(name, prior, fit, sound, make, lost)


def _planet_sound(look: Look, p: _Planets, i: np.ndarray, speed: np.ndarray | float = 1.0, *others) -> np.ndarray:
    """Equally spaced planets cancel every line that isn't a multiple of how often one passes the phone, and leave the
    nearest ones. Real sets aren't quite equal, so it's the better of the two."""
    tone, step = p.tone[i] * speed, p.pass_by[i] * speed
    return np.maximum(look.tones.together((tone, "crank"), *others), look.tones.together((tone, "crank", step), *others))


def _member(p: _Planets, i: int) -> tuple:
    return "planetary", int(p.sun[i]), int(p.ring[i]), int(p.count[i]), int(p.seat[i])


# --- belts and friction wheels --------------------------------------------------------------------------------------


def belt(look: Look) -> Rows:
    """A belt has no tone and can have any ratio, so there's one entry, with sizes that give the ratio that was seen."""
    r = look.tones.ratio
    kinds = [k for k, way in SMOOTH_WAY.items() if way == look.way and FREE[0] <= r <= FREE[1]]
    prior = np.log(LAYOUTS["belt"]) + np.log([SMOOTH[k] for k in kinds])
    return Rows("belt", prior, np.full(len(kinds), _any_ratio(r)), np.zeros(len(kinds)), lambda n: _build((kinds[n], r)))


def with_belt(look: Look, first: bool) -> Rows:
    """A pair and a belt. `first` says that the pair comes first."""
    name, table, every, r = "pair, belt" if first else "belt, pair", _tables(look.space), _geared(look.space), look.tones.ratio
    a, b = every.top, every.bottom
    left = r * b / a  # for the belt to do
    fits = (left >= FREE[0]) & (left <= FREE[1])
    smooth = list(SMOOTH)
    way = np.array([SMOOTH_WAY[k] for k in smooth])
    s, kind, i = np.nonzero((table[:, a, b] > 0)[None] & (way[:, None] * WAYS == look.way)[:, :, None] & fits)
    a, b, left = a[i], b[i], left[i]
    prior = np.log(LAYOUTS[name]) + np.log(np.array([SMOOTH[k] for k in smooth])[s]) + np.log(table[kind, a, b])
    sound = look.tones.crank[a] if first else look.tones.output[b]

    def make(n: int) -> Mechanism:
        parts = (NAMES[kind[n]], a[n], b[n]), (smooth[s[n]], left[n])
        return _build(*(parts if first else parts[::-1]))

    return Rows(name, prior, np.full(len(i), _any_ratio(r)), sound, make)


def _any_ratio(r: float) -> float:
    """Log density of seeing this ratio when a belt could have given any."""
    return float(-np.log(r * np.log(FREE[1] / FREE[0])))


LISTS: dict[str, Callable[[Look], Rows]] = {
    "pair": one_pair,
    "pair, clutch": partial(one_pair, clutch=True),
    "two pairs": two_pairs,
    "three pairs": three_pairs,
    "planetary": planetary,
    "planetary, clutch": partial(planetary, clutch=True),
    "pair, planetary": partial(with_planetary, first=True),
    "planetary, pair": partial(with_planetary, first=False),
    "belt": belt,
    "pair, belt": partial(with_belt, first=True),
    "belt, pair": partial(with_belt, first=False),
}


# --- helpers --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Sorted:
    """Every two gears of some sort, by the log of top / bottom."""

    top: np.ndarray
    bottom: np.ndarray
    log: np.ndarray

    def between(self, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every (i, j) where entry j lies between low[i] and high[i]."""
        return _spans(np.searchsorted(self.log, low - 1e-12, "left"), np.searchsorted(self.log, high + 1e-12, "right"))

    @property
    def families(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Runs of the same ratio: their log, how many there are in each, and where each starts."""
        t, b = self.top.astype(np.int64), self.bottom.astype(np.int64)
        start = np.flatnonzero(np.r_[True, t[1:] * b[:-1] != t[:-1] * b[1:]])
        return self.log[start], np.diff(np.r_[start, len(t)]), start


def _sort(top: np.ndarray, bottom: np.ndarray) -> _Sorted:
    top, bottom = (v.ravel() for v in np.meshgrid(top, bottom, indexing="ij"))
    log = np.log(top / bottom)
    order = np.lexsort((top, log.round(12)))
    return _Sorted(top[order], bottom[order], log[order])


def _drivers(space: Space) -> np.ndarray:
    """Tooth counts that a driving gear can have. The small ones are the threads of a worm."""
    return np.r_[1 : STARTS + 1, space.least : space.most + 1]


@lru_cache
def _geared(space: Space) -> _Sorted:
    """The gear on the crank and the one on the output."""
    return _sort(_drivers(space), np.arange(space.least, space.most + 1))


@lru_cache
def _hidden(space: Space) -> _Sorted:
    """The two gears on a hidden shaft: the one that's driven, and the one that drives the next."""
    return _sort(np.arange(space.least, space.most + 1), _drivers(space))


@lru_cache
def _tables(space: Space) -> np.ndarray:
    """[kind, a, b]: chance of each pair."""
    return np.stack([pairs(space)[k] for k in NAMES])


def _in_blocks(what: Callable[..., np.ndarray], *rows: np.ndarray) -> np.ndarray:
    """The same as what(*rows), in pieces small enough for the cache, which is several times faster for long ones."""
    size = 1 << 14
    return np.concatenate([what(*(r[i : i + size] for r in rows)) for i in range(0, max(1, len(rows[0])), size)])


def _spans(start: np.ndarray, stop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every (i, j) with start[i] <= j < stop[i]."""
    count = np.maximum(stop - start, 0)
    row = np.repeat(np.arange(len(start)), count)
    return row, np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count) + start[row]


def _best(look: Look, score: np.ndarray) -> tuple[np.ndarray, float]:
    """The rows worth keeping, and what the others add up to."""
    if not len(score):
        return np.empty(0, int), 0.0
    keep = np.flatnonzero(score > score.max() - look.cut)
    if len(keep) > look.most:
        keep = keep[np.argpartition(-score[keep], look.most)[: look.most]]
    gone = np.ones(len(score), bool)
    gone[keep] = False
    return keep, float(np.exp(score[gone]).sum())


def _log(chance: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(chance)


def _build(*parts) -> Mechanism:
    """The parts in order from the crank to the output, as a mechanism. Hidden shafts are named s1, s2 and so on."""
    row = []
    for part in parts:
        if not isinstance(part, Clutch) and part[0] == "idler":
            row += [("external", part[1], IDLER), ("external", IDLER, part[2])]
        else:
            row.append(part)
    shafts, names = _shafts(len(row))
    return Mechanism(shafts, tuple([_couple(part, a, b) for part, a, b in zip(row, names, names[1:])]))


@lru_cache
def _shafts(couplings: int) -> tuple[tuple[Shaft, ...], list[str]]:
    names = ["crank", *(f"s{i}" for i in range(1, couplings)), "output"]
    return tuple(Shaft(n, n in ("crank", "output")) for n in ("crank", "output", *names[1:-1])), names


@lru_cache(1 << 15)
def _couple(part, a: str, b: str):
    if isinstance(part, Clutch):
        return Clutch(a, b, part.direction)
    kind, *sizes = part
    if len(sizes) == 2:
        return Mesh(a, b, int(sizes[0]), int(sizes[1]), kind)
    if kind == "planetary":
        sun, ring, count, seat = sizes
        turned, fixed, driven = SEATS[seat]
        return Planetary(**{turned: a, fixed: GROUND, driven: b}, teeth_sun=sun, teeth_ring=ring, planets=count)
    return Mesh(a, b, round(100 * float(sizes[0]), 3), 100.0, "friction" if kind == "friction" else "belt", crossed=kind == "crossed belt")
