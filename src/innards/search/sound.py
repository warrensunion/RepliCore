"""How well the sound fits gears with given tooth counts. Only good enough to choose what goes on the list.

A gear pair makes a tone and its overtones. Each of those lines either stands out from comparable places or it doesn't,
and that is all that's used, because loudness itself depends on the case and the phone. Most tones are heard, with nearly
all their lines. Some drown altogether and some only from an overtone up, so a tone's score allows for all three. The final
odds come from `weigh`.
"""

from __future__ import annotations

import numpy as np

from ..evidence import OrderSpectrum

LINES = 12  # overtones looked at. Higher ones drown
HEARD, CHANCE = 0.85, 0.05  # how often a line stands out when its tone is heard, and when no gear makes it
LOUD, QUIET = np.sqrt(HEARD / CHANCE), np.sqrt((1 - HEARD) / (1 - CHANCE))  # roots, as lines rise and fall together
DROWNED = 0.12  # share of tones that nobody hears
FADES = 0.03  # share that's heard up to a given overtone and drowns above it, for each one but the last
STRAYS = 2.0  # widths by which the highest line may miss its place when the ratio is off
FOUND = 8.0  # a tone that's heard earns no more than this. Something else may make one, and it could sit in some 3,000 places


class Tones:
    """Scores in nats. `crank[a]` is for a teeth on the crank, `output[d]` for d on the output, `both[a, d]` for the two
    in one machine, and `together` for tones at any numbers of cycles per turn of the crank."""

    def __init__(self, clips: list[tuple[OrderSpectrum, ...]], ratio: float, error: float = 0.0, most: int = 80):
        """ratio: turns of the output per turn of the crank, without its sign. error: how far off it may be, in the same.
        most: teeth on the largest gear."""
        self.ratio = ratio
        self.clips = [{s.reference: _Curve(s, ratio, error, most) for s in spectra} for spectra in clips if spectra]
        self.width = max((c.width for clip in self.clips for c in clip.values()), default=0.05)
        teeth = np.arange(most + 1.0)
        self.crank = self.together((teeth, "crank"))
        self.output = self.together((teeth * ratio, "output"))
        a, d = (v.ravel() for v in np.meshgrid(teeth, teeth, indexing="ij"))
        self.both = self.together((a, "crank"), (d * ratio, "output")).reshape(most + 1, -1)

    def together(self, *tones: tuple[np.ndarray, str] | tuple[np.ndarray, str, np.ndarray]) -> np.ndarray:
        """Score of machines that make all these tones, each given as (cycles per crank turn, the visible shaft whose turns
        say best where it falls). With a third item, every line of the tone moves to the nearest multiple of that. A line that two
        tones share belongs to the lower one, or a high tone would earn everything a second time."""
        if not self.clips:
            return np.zeros(len(tones[0][0]))
        block = lambda i: [(tone[i : i + 4096], name, *(s[i : i + 4096] for s in step)) for tone, name, *step in tones]
        return np.concatenate([self._together(block(i)) for i in range(0, max(1, len(tones[0][0])), 4096)])  # small enough for the cache

    def _together(self, tones: list[tuple]) -> np.ndarray:
        total = np.zeros(len(tones[0][0]))
        k = np.arange(1, LINES + 1)
        for i, (tone, reference, *step) in enumerate(tones):
            order = tone[:, None] * k
            if step:
                by = np.where(step[0] > 0, step[0], 1.0)[:, None]
                order = np.where(step[0][:, None] > 0, np.round(order / by) * by, order)
            lines = self._lines(order, reference)
            for j, (other, *_) in enumerate(tones):
                if i != j:
                    owned = (other < tone - self.width) | (np.abs(other - tone) <= self.width) & (j < i)
                    if owned.any():
                        lines[owned] = np.where(_on(order[owned], other[owned, None], self.width), 1.0, lines[owned])
            total += _tone(lines)
        return total

    def meet(self, tone: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Whether a tone could have a line in common with the tone at `times` its place."""
        k = np.arange(1, LINES + 1)[:, None] * times
        return tone * np.where(k > 0.5, abs(k - np.round(k)), np.inf).min(axis=0) <= self.width

    def _lines(self, order: np.ndarray, reference: str) -> np.ndarray:
        """The odds that each line speaks for its tone, over all the clips. Orders are in cycles per crank turn."""
        odds = np.ones(order.shape)
        for c in self.heard(reference):
            odds *= c.lines(order)
        return odds

    def heard(self, reference: str) -> list[_Curve]:
        """What to judge a tone by, one spectrum from each clip. A place is a lower order of the faster shaft than of the
        other, so that one's spectrum holds more of the lines. But a gear on the other shaft only falls where it should if
        the ratio is good enough. If it isn't, each tone is judged against its own shaft."""
        fast = "output" if self.ratio >= 1 else "crank"
        pick = lambda clip: fast if fast in clip and clip[fast].drift < STRAYS else reference
        return [clip.get(pick(clip)) or next(iter(clip.values())) for clip in self.clips]


def _tone(lines: np.ndarray) -> np.ndarray:
    """From the odds of its lines. It may drown altogether, or from any overtone up."""
    odds = np.full(len(lines), 1 - DROWNED - (LINES - 1) * FADES)
    for k in reversed(range(LINES)):
        odds = odds * lines[:, k] + (FADES if k else DROWNED)
    return np.minimum(np.log(odds), FOUND)


def _on(order: np.ndarray, tone: np.ndarray, width: float) -> np.ndarray:
    """Whether an order falls on one of a tone's lines."""
    k = np.round(order / np.maximum(tone, 1e-9))
    return (np.abs(order - k * tone) <= width) & (k >= 1) & (k <= LINES)


class _Curve:
    """One spectrum, turned into what a line at each place is worth."""

    def __init__(self, s: OrderSpectrum, ratio: float, error: float, most: int):
        self.scale = 1.0 if s.reference == "crank" else 1 / ratio  # its orders per cycle per crank turn
        self.step = s.orders[1] - s.orders[0]
        self.top = s.orders[-1]
        self.width = s.resolution / self.scale
        self.drift = error / ratio * min(self.top, LINES * most * max(1.0, ratio) * self.scale) / s.resolution
        reach = max(1, int(round(s.resolution / self.step)))
        self.level = np.lib.stride_tricks.sliding_window_view(np.pad(s.level_db, reach, mode="edge"), 2 * reach + 1).max(axis=1)
        # Every whole order of a visible shaft carries some sound, because no two teeth are alike, so those places are
        # compared with each other.
        self.own, self.other = 1.0, ratio * self.scale if s.reference == "crank" else self.scale
        on_other, on_own = (self._whole(s.orders, x, s.resolution) for x in (self.other, self.own))
        gaps = ~on_own & ~on_other & (s.orders > 3 * s.resolution)
        self.gap = np.quantile(self.level[gaps], 1 - CHANCE) if gaps.any() else np.inf
        limits = [self._typical(x) for x in (self.own, self.other)]
        self.limit = np.maximum(np.where(on_own, limits[0], self.gap), np.where(on_other, limits[1], self.gap))  # on both, they add up
        self.worth = np.where(self.level > self.limit, LOUD, QUIET)
        self.worth[0] = 1.0
        self.worth = np.append(self.worth, 1.0)  # for lines outside the spectrum

    @staticmethod
    def _whole(orders: np.ndarray, speed: float, width: float) -> np.ndarray:
        return np.abs(orders / speed - np.round(orders / speed)) * speed <= width

    def _typical(self, speed: float) -> float:
        """What a multiple of this shaft's speed has to beat. The gears' own lines are among them, at most one in eight, so
        it's worked out from the quieter ones."""
        k = np.arange(1, int(self.top / speed) + 1)
        levels = self.level[np.minimum(np.round(k * speed / self.step).astype(int), len(self.level) - 1)]
        if len(levels) < 8:
            return self.gap
        low, middle = np.quantile(levels, [0.2, 0.45])
        return float(middle + 2.6 * (middle - low))

    def lines(self, order: np.ndarray) -> np.ndarray:
        return self.worth.take(np.rint(order * (self.scale / self.step)).astype(np.int32), mode="clip")
