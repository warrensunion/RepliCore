"""The list of machines that could explain the clips."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..evidence import Evidence
from ..media import ClipError
from ..posterior import Candidate
from .layouts import LISTS, NAMES, WAYS, Look, Rows, _tables
from .prior import LAYOUTS, Space, axis_odds
from .ratio import LOOSE, RatioOdds, ratio_odds
from .sound import Tones

MESHES = "pair", "two pairs", "three pairs"  # all that a twin can be built of until job 08 is done
NEAR = 14.0  # ratios this many nats below the best are still looked at
SHARP = 5.0  # and this many for three pairs, because there are too many to look further
RARE = 1e-5  # machines with less than this share of the odds, for each unit their layout had before, aren't listed
MOST = 20_000
WARN = 0.05  # even a clean clip leaves 1 to 3% on trains of three pairs that aren't listed, which is no news to anyone
EACH = 100  # the best of every layout are listed however unlikely it is, because the sound is judged better later on


class Found(list):
    """A list of candidates. `left_out` is the share of the odds that machines not on the list have, as far as this
    search can tell, and `warnings` says why when that's a lot."""

    def __init__(self, items: Iterable[Candidate] = (), left_out: float = 0.0, warnings: tuple[str, ...] = ()):
        super().__init__(items)
        self.left_out, self.warnings = left_out, warnings


def candidates(evidence: list[Evidence], layouts: Iterable[str] = MESHES, space: Space = Space()) -> Found:
    layouts = tuple(layouts)
    odds = ratio_odds(evidence)
    if abs(odds.best) < 5 * odds.sigma:
        raise ClipError(
            "The crank turns but the output stands still. Try turning the crank the other way, in case there's a one-way "
            "clutch inside, and check that clip.json marks the part that really turns."
        )
    behind = ratio_odds(evidence, clutch=True) if any("clutch" in name for name in layouts) else None
    shared = _one_axis(evidence)
    factor = axis_odds(space, shared)
    rows: list[Rows] = []
    for name in (n for n in layouts if factor[n]):
        for low, best, high in (behind if "clutch" in name else odds).windows(SHARP if name == "three pairs" else NEAR):
            if best:
                nearest = abs(best) * 1e-6  # a window that crosses zero ends there, because no gears stand still
                low, high = (max(low, nearest), high) if best > 0 else (low, min(high, -nearest))
                found = _list(name, space, evidence, odds, behind, shared, low, best, high)
                found.prior, found.lost = found.prior + np.log(factor[name]), found.lost * factor[name]
                rows.append(found)
    rows = [r for r in rows if len(r.prior) or r.lost]
    if not sum(len(r.prior) for r in rows):
        why = f"No machine with a layout this search knows turns the output {abs(odds.best):.3g} times per turn of the crank, with teeth it considers."
        return Found(left_out=1.0, warnings=(*odds.warnings, why))
    return _choose(rows, odds, len(evidence))


def _one_axis(evidence: list[Evidence]) -> bool | None:
    """Whether the crank and the output are seen turning about the same spot. Two shafts beside each other can't be this
    close, because the parts on them would touch."""
    for e in evidence:
        seen = {t.part: t for t in e.tracks if t.centre and t.radius}
        if {"crank", "output"} <= seen.keys():
            crank, output = seen["crank"], seen["output"]
            return bool(np.hypot(*np.subtract(crank.centre, output.centre)) < 0.3 * max(crank.radius, output.radius))
    return None


def _list(name: str, space: Space, evidence: list[Evidence], odds: RatioOdds, behind: RatioOdds | None, shared: bool | None, low: float, best: float, high: float) -> Rows:
    way, (low, high) = int(np.sign(best)), sorted((abs(low), abs(high)))
    fits = {f.clip: f for f in (behind if "clutch" in name else odds).fits}
    heard = []
    for e in evidence:
        certain = fits[e.clip].likeliest(best).certain if e.clip in fits else ("crank", "output")
        heard.append(tuple(s for s in e.spectra if s.reference in certain))
    tones = Tones(heard, abs(best), odds.sigma, space.most)
    if name == "three pairs" and not any(heard):
        return _unlisted(space, way, odds)
    crank = next(e.track("crank") for e in evidence if e.clip in fits)
    turned = int(np.sign(crank.angle[-1] - crank.angle[0]))
    found = LISTS[name](Look(space, low, high, way, tones, odds, behind or odds, shared, way * turned))
    if name == "three pairs" and len(found.prior):
        found.lost += float(np.exp(found.score).sum()) * LOOSE / (1 - LOOSE)  # those too far off to be looked at
    return found


def _unlisted(space: Space, way: int, odds: RatioOdds) -> Rows:
    """Trains of three pairs when nothing was heard: none is listed, and this is what they are worth together. The log of
    a train's ratio is the sum of three, so its histogram is that of one pair, folded with itself twice. The bars have to
    be finer than the ratio is known, because a good share of the trains land on exactly 3, say."""
    table = _tables(space).copy()
    table[NAMES.index("idler")] = 0
    a, b = np.nonzero(table.sum(axis=0))
    step = max(odds.sigma / abs(odds.best) / 4, 2e-5)
    reach = float(np.abs(np.log(a / b)).max()) + step
    bars = int(2 * reach / step) + 2
    size = 2 ** int(np.ceil(np.log2(3 * bars)))
    place = (np.log(a / b) + reach) / step
    left = place.astype(int)
    part = place - left  # shared between two bars, so that every ratio stays exactly where it is
    count = lambda p: np.bincount(left, p * (1 - part), size) + np.bincount(left + 1, p * part, size)
    one = {w: np.fft.rfft(count(table[WAYS == w].sum(axis=0)[a, b] / table.sum())) for w in (1, -1)}
    three = np.fft.irfft(one[way] ** 3 + 3 * one[way] * one[-way] ** 2, size)
    ratio = way * np.exp(np.arange(3 * bars) * step - 3 * reach)
    near = (ratio > odds.best - 0.1 * abs(odds.best)) & (ratio < odds.best + 0.1 * abs(odds.best))
    chance = LAYOUTS["three pairs"] * float((three[: 3 * bars][near].clip(0) * np.exp(odds(ratio[near]))).sum())
    none = np.empty(0)
    return Rows("three pairs", none, none, none, lambda n: None, chance)


def _choose(rows: list[Rows], odds: RatioOdds, clips: int) -> Found:
    score = np.concatenate([r.score for r in rows])
    owner = np.repeat(np.arange(len(rows)), [len(r.prior) for r in rows])
    inside = np.concatenate([np.arange(len(r.prior)) for r in rows])
    top = score.max()
    share = np.exp(score - top)
    lost = np.array([r.lost for r in rows]) * np.exp(-top)
    total = share.sum() + lost.sum()
    before = np.array([LAYOUTS[r.layout] for r in rows])
    worth = share / total / before[owner]  # so that a rare layout keeps its true machine as often as a common one
    first = np.argsort(-worth, kind="stable")
    left = (share.sum() - np.cumsum(share[first])) / total
    enough = max(int((worth > RARE).sum()), int(np.searchsorted(-left, -WARN)) + 1)
    keep = np.zeros(len(score), bool)
    keep[first[: min(enough, MOST)]] = True
    for k in range(len(rows)):
        keep[first[owner[first] == k][:EACH]] = True
    left_out = float(1 - share[keep].sum() / total)
    if left_out > 0.5:
        or_else = ", or leave out a clip that doesn't match the others" if clips > 1 else ""
        raise ClipError(
            f"The clips only show that the output turns {abs(odds.best):.3g} times per turn of the crank, give or take "
            f"{odds.sigma:.2g}. Too many gear trains fit that. Film more turns of the crank, at least ten{or_else}."
        )
    warnings = odds.warnings
    whole = sum(w for r, w in zip(rows, lost / total) if not len(r.prior))  # layouts with not one machine listed
    if left_out > WARN or whole > 0.01:
        most = rows[int(np.bincount(np.r_[owner[~keep], np.arange(len(rows))], np.r_[share[~keep], lost]).argmax())].layout
        warnings += (f"{left_out:.0%} of the odds are on machines that aren't listed, most of them with the layout '{most}'.",)
    three = np.array([r.layout == "three pairs" for r in rows])
    if chance := float(share[three[owner]].sum() + lost[three].sum()) / total:
        warnings += (f"Three pairs of gears could explain this too ({chance:.1%} of the odds). True trains of three pairs are often missing from the list, because thousands fit as well.",)
    listed = np.flatnonzero(keep)
    listed = listed[np.argsort(-score[listed], kind="stable")].tolist()
    items = (
        Candidate(rows[k].make(n), float(rows[k].prior[n]), float(rows[k].fit[n]))
        for k, n in ((owner[i], inside[i]) for i in listed)
    )
    return Found(items, left_out, warnings)
