"""How likely every gear ratio is, given how the outside parts turned.

Teeth have play between them. While the hand drives, the output trails by all of it. When the hand slows down for a
moment, the output runs on and gets ahead. So output against crank isn't one line but a few parallel ones, and most
frames lie on the outermost. The slope of that one is the ratio. A line through everything is off by a share of the play.

Behind a one-way clutch the output runs on as far as it likes, so there the ratio is the lowest speed ratio it falls back to.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from ..evidence import AngleTrack, Evidence
from ..media import ClipError

UNSEEN = 0.35  # share of the tracks' own wobble that play too small to see may still shift the whole turn by
LOOSE = 0.02  # chance that the fit took the wrong line. It did in 1 of 476 made-up motions
MOST_PLAY = np.radians(10)  # at the output. 95% of job 01's machines have less, and the most was 26 degrees (synthetic)
APART = 12.0  # nats by which two clips may disagree before they're refused
CLUTCH = 1.7  # on 43 simulated clutches the errors were this many times what the spread of the pieces says
PIECE = np.pi / 2  # a quarter turn of the crank
STOP = np.radians(10)  # if the crank turns less than this, it might as well stand still
STEADY = "crank_steady", "crank_slow"


@dataclass(frozen=True)
class Reading:
    """The ratio, if the clip is read one way. A part with a repeating look can be read as turning at other speeds."""

    chance: float
    ratio: float
    sigma: float
    wide: float  # in case the fit took the wrong line
    certain: tuple[str, ...]  # parts whose own best reading this uses. Sound against any other would be out of step

    def log(self, r: np.ndarray) -> np.ndarray:
        narrow, wide = (_normal(r, self.ratio, s) for s in (self.sigma, self.wide))
        return np.log(self.chance) + np.logaddexp(np.log(1 - LOOSE) + narrow, np.log(LOOSE) + wide)

    def misled(self, r: float) -> bool:
        """Whether this ratio is likelier if the fit took the wrong line."""
        return bool(np.log(LOOSE) + _normal(r, self.ratio, self.wide) > np.log(1 - LOOSE) + _normal(r, self.ratio, self.sigma))


@dataclass(frozen=True)
class Fit:
    """What one clip says about the ratio."""

    clip: str
    readings: tuple[Reading, ...]

    @property
    def ratio(self) -> float:
        return self.likeliest(None).ratio

    def likeliest(self, ratio: float | None) -> Reading:
        """The likeliest reading, given the ratio if that's known."""
        return max(self.readings, key=lambda x: float(x.log(x.ratio if ratio is None else ratio)))

    def log(self, r: np.ndarray) -> np.ndarray:
        return np.logaddexp.reduce([x.log(r) for x in self.readings])


@dataclass(frozen=True)
class RatioOdds:
    """Log density of the machine's ratio, given all its clips. Output turns per crank turn, with its sign."""

    fits: tuple[Fit, ...]
    best: float
    sigma: float
    total: float  # log of what the clips' product adds up to, so that this is a density
    warnings: tuple[str, ...] = ()

    def __call__(self, ratio: np.ndarray | float) -> np.ndarray | float:
        out = sum(f.log(np.asarray(ratio, float)) for f in self.fits) - self.total
        return out if np.ndim(ratio) else float(out)

    def windows(self, nats: float) -> list[tuple[float, float, float]]:
        """Every stretch of ratios within so many nats of the best: its lowest, its likeliest and its highest."""
        r = _grid(self.fits)
        logs = self(r)
        near = np.r_[False, logs > logs.max() - nats, False]
        starts, stops = np.flatnonzero(near[1:] & ~near[:-1]), np.flatnonzero(near[:-1] & ~near[1:])
        out = []
        for i, j in zip(starts, stops):
            low, high = r[max(i - 1, 0)], r[min(j, len(r) - 1)]
            out.append((float(low), float(r[i + logs[i:j].argmax()]), float(high)))
        return sorted(out, key=lambda w: -self(w[1]))


def ratio_odds(evidence: list[Evidence], clutch: bool = False) -> RatioOdds:
    clips = [e for e in evidence if e.action in STEADY]
    if not clips:
        raise ClipError(
            "None of these clips shows the crank turning one way at a steady speed, and at least one has to. Film one, and "
            'put "action": "crank_steady" in its clip.json.'
        )
    followed = [e for e in clips if {"crank", "output"} <= {t.part for t in e.tracks}]
    if not followed:
        raise ClipError("RepliCore couldn't follow both the crank and the output in any clip, so it can't tell the gear ratio.")
    fits = tuple(Fit(e.clip, _readings(e.track("crank"), e.track("output"), clutch)) for e in followed)
    _agree(fits)
    r = _grid(fits)
    logs = sum(f.log(r) for f in fits)
    top = logs.max()
    share = np.exp(logs - top)
    near = share * np.gradient(r)
    best = float(r[logs.argmax()])
    core = (logs > top - 4.5) & (abs(r - best) < 8 * max(f.likeliest(best).sigma for f in fits))
    sigma = np.sqrt((near[core] * (r[core] - best) ** 2).sum() / near[core].sum())
    return RatioOdds(fits, best, float(sigma), float(top + np.log(np.trapezoid(share, r))), _strained(fits, best))


def _strained(fits: tuple[Fit, ...], best: float) -> tuple[str, ...]:
    """A warning when the best ratio only suits some clip if its fit took the wrong line."""
    if not any(f.likeliest(best).misled(best) for f in fits):
        return ()
    each = ", ".join(f"{abs(f.likeliest(best).ratio):.4g} times in {f.clip}" for f in fits)
    return (
        f"The clips only agree if play between the teeth misled one of them. Per turn of the crank, the output turns {each}. "
        "Any of these may be the right one, so film more turns, or leave a clip out.",
    )


def _readings(crank: AngleTrack, output: AngleTrack, clutch: bool) -> tuple[Reading, ...]:
    out = []
    for i, (more, p) in enumerate(crank.aliases):
        for j, (extra, q) in enumerate(output.aliases):
            if p * q < 1e-4:
                continue
            x, y = (replace(t, angle=t.angle + 2 * np.pi * e * t.t) for t, e in ((crank, more), (output, extra)))
            if x.turns < 0.2:
                continue
            certain = tuple(name for name, e in (("crank", more), ("output", extra)) if e == 0)
            out.append(Reading(p * q, *measure(x, y, clutch), certain))
    if not out:
        raise ClipError("The crank hardly turns in this clip. Film it going round at least ten times.")
    return tuple(out)


def measure(crank: AngleTrack, output: AngleTrack, clutch: bool = False) -> tuple[float, float, float]:
    """The ratio in one clip, its standard error, and a wider one for when the fit took the wrong line."""
    x, y = crank.at(output.t), output.angle
    plain = float(np.polyfit(x, y, 1)[0])
    turn = np.ptp(x)
    wobble = np.hypot(np.hypot(output.drift, np.median(output.sigma)), plain * np.hypot(crank.drift, np.median(crank.sigma)))
    whole = wobble if output.end_to_end is None or crank.end_to_end is None else np.hypot(output.end_to_end, plain * crank.end_to_end)
    if clutch and abs(plain) * turn > 5 * wobble:
        noise = np.hypot(np.median(output.sigma), plain * np.median(crank.sigma))
        slope, sigma = _slowest(x, y, plain, float(noise), float(np.hypot(output.drift, plain * crank.drift)))
    else:
        slope, spread = _outermost(x, y, plain, float(wobble))
        sigma = np.hypot(whole * spread, UNSEEN * wobble) / turn
    return slope, float(sigma), float(max(3 * sigma, 1.1 * MOST_PLAY / turn))


def _outermost(x: np.ndarray, y: np.ndarray, plain: float, wobble: float) -> tuple[float, float]:
    """Slope of the line that most of the turning lies closest to, and how much worse it is known than from a line through
    all of it. Frames taken while the hand stops count together as one, because a line of any slope fits them."""
    at = np.floor(np.abs(x - x[0]) / STOP).astype(int)
    count = 1 / np.bincount(at)[at]
    best, held, slope = 0.0, 0.0, plain
    lines = [(plain, float(np.mean(y - plain * x)))]
    for side in (1, -1):
        lines += [(plain + side * steep, side * offset) for steep, offset in _facets(x, side * (y - plain * x))]
    for steep, offset in lines:
        for width in (4, 3, 2.5, 2.5):
            on = np.abs(y - steep * x - offset) < width * wobble
            if on.sum() < 10 or np.ptp(x[on]) == 0:
                break
            steep, offset = np.polyfit(x[on], y[on], 1)
        else:
            close = count @ np.maximum(2.5**2 - ((y - steep * x - offset) / wobble) ** 2, 0)
            if close > best:
                best, held, slope = close, float(((x[on] - x[on].mean()) ** 2).sum()), float(steep)
    everything = float(((x - x.mean()) ** 2).sum())
    return slope, float(np.sqrt(everything / held)) if held else 3.0


def _facets(x: np.ndarray, y: np.ndarray, most: int = 3) -> list[tuple[float, float]]:
    """Slope and offset of the longest straight pieces of the outline below the points."""
    order = np.lexsort((y, x))
    px, py = x[order].tolist(), y[order].tolist()
    hx, hy = [], []
    for u, v in zip(px, py):
        while len(hx) > 1 and (hx[-1] - hx[-2]) * (v - hy[-2]) <= (hy[-1] - hy[-2]) * (u - hx[-2]):
            hx.pop(), hy.pop()
        hx.append(u), hy.append(v)
    hx, hy = np.array(hx), np.array(hy)
    longest = np.argsort(-np.diff(hx))[:most]
    slope = np.diff(hy)[longest] / np.diff(hx)[longest]
    return list(zip(slope.tolist(), (hy[longest] - slope * hx[longest]).tolist()))


def _slowest(x: np.ndarray, y: np.ndarray, plain: float, noise: float, wobble: float) -> tuple[float, float]:
    """The ratio behind a one-way clutch, and its standard error. The output gets ahead whenever the hand slows down, so
    over quarter turns the speed ratio is either the true one or more, and the true one is where most of them pile up."""
    way = np.sign(x[-1] - x[0])
    x, y, sign = way * x, way * y * np.sign(plain), np.sign(plain)
    starts = np.arange(x[0] + 0.1, x[-1] - PIECE, PIECE / 4)
    first, last = np.searchsorted(x, starts), np.searchsorted(x, starts + PIECE)
    steep, error = [], []
    for i, j in zip(first, last):
        if j - i < 4:
            continue
        u = x[i:j] - x[i:j].mean()
        steep.append(float(u @ y[i:j] / (u @ u)))
        error.append(noise / np.sqrt(u @ u))
    steep, error = np.array(steep), np.hypot(error, 0.7 * wobble)
    if len(steep) < 8:
        return plain, abs(plain)
    r = np.linspace(max(np.quantile(steep, 0.02), 0), np.quantile(steep, 0.9), 2000)[:, None]
    above = np.where(steep > r, 1 / (0.2 * abs(plain)), 0.02 / abs(plain))  # it can't be slower than the gears for long
    fits = np.log(0.4 * np.exp(-0.5 * ((steep - r) / error) ** 2) / (error * np.sqrt(2 * np.pi)) + 0.6 * above).sum(axis=1) / 4  # they overlap
    chance = np.exp(fits - fits.max())
    middle = float((chance * r[:, 0]).sum() / chance.sum())
    spread = float(np.sqrt((chance * (r[:, 0] - middle) ** 2).sum() / chance.sum()))
    turns = np.ptp(x) / (2 * np.pi)
    return sign * middle, CLUTCH * float(np.hypot(spread, 0.3 * wobble / np.sqrt(turns)))


def _agree(fits: tuple[Fit, ...]) -> None:
    """Refuse clips that no single ratio explains."""
    worst, pair = APART, None
    for a, b in combinations(fits, 2):
        r = _grid((a, b))
        of_a, of_b = a.log(r), b.log(r)
        apart = of_a.max() + of_b.max() - (of_a + of_b).max()
        if apart > worst:
            worst, pair = apart, (a, b)
    if pair:
        a, b = pair
        raise ClipError(
            "These clips contradict each other. They have to show one machine in one gear, but per turn of the crank the "
            f"output turns {abs(a.ratio):.4g} times in {a.clip} and {abs(b.ratio):.4g} times in {b.clip}. Run them separately, "
            "or check that both name the same part as the crank."
        )


def _grid(fits: tuple[Fit, ...], reach: float = 8.0) -> np.ndarray:
    steps = np.linspace(-reach, reach, 81)
    return np.unique(np.concatenate([x.ratio + s * steps for f in fits for x in f.readings for s in (x.sigma, x.wide)]))


def _normal(r, mean: float, sigma: float):
    return -0.5 * ((r - mean) / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi))
