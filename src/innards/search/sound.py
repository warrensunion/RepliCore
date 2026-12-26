"""How well the sound fits gears with given tooth counts. Only good enough to choose what goes on the list.

A gear pair makes a tone and its overtones. Each of those lines either stands out from comparable places or it doesn't,
and that is all that's used, because loudness itself depends on the case and the phone. The final odds come from `weigh`.
"""

from __future__ import annotations

import numpy as np

from ..evidence import OrderSpectrum

LINES = 12  # overtones looked at. Higher ones drown
HEARD, CHANCE = 0.6, 0.05  # how often a line stands out when a gear makes it, and when none does
LOUD, QUIET = 0.5 * np.log(HEARD / CHANCE), 0.5 * np.log((1 - HEARD) / (1 - CHANCE))  # halved, as lines rise and fall together
LOST = -3.0  # a tone that can't be heard costs no more than this
FOUND = 8.0  # and one that's heard earns no more. Something else may make a tone, and it could sit in some 3,000 places
MOST = 80


class Tones:
    """Scores in nats. `crank[a]` is for a teeth on the crank, `output[d]` for d on the output, `both[a, d]` for the two
    together, and `at` for a tone at any number of cycles per turn of the crank."""

    def __init__(self, spectra: list[OrderSpectrum], ratio: float):
        """ratio: turns of the output per turn of the crank, without its sign."""
        self.ratio = ratio
        self.curves = [_Curve(s, ratio) for s in spectra]
        k, teeth = np.arange(1, LINES + 1), np.arange(MOST + 1)
        self.by_crank = self._lines(teeth[:, None] * k, "crank")
        self.by_output = self._lines(teeth[:, None] * k * ratio, "output")
        self.crank, self.output = _tone(self.by_crank), _tone(self.by_output)
        self.width = max((c.width for c in self.curves), default=0.05)
        shared = _on(teeth[None, :, None] * ratio * k, teeth[:, None, None].astype(float), self.width)
        self.both = self.crank[:, None] + _tone(np.where(shared, 0.0, self.by_output[None]))
        self.crank[0] = self.output[0] = self.both[0] = self.both[:, 0] = 0.0

    def at(self, tone: np.ndarray, *others: np.ndarray, step: np.ndarray | None = None) -> np.ndarray:
        """Score of a tone, leaving out the lines that it shares with the `others`. With a `step`, each of its lines moves
        to the nearest multiple of that."""
        if not self.curves:
            return np.zeros(len(tone))
        order = tone[:, None] * np.arange(1, LINES + 1)
        if step is not None:
            by = np.where(step > 0, step, 1.0)[:, None]
            order = np.where(step[:, None] > 0, np.round(order / by) * by, order)
        lines = self._lines(order, "crank")
        for other in others:
            lines = np.where(_on(order, np.asarray(other, float)[:, None], self.width), 0.0, lines)
        return _tone(lines)

    def _lines(self, order: np.ndarray, reference: str) -> np.ndarray:
        """What each line adds, summed over the clips. Orders are in cycles per crank turn. Each clip is heard against the
        shaft that the gear sits on, when that one could be followed."""
        total = np.zeros(order.shape)
        for c in self._best_for(reference):
            total += c.lines(order)
        return total

    def _best_for(self, reference: str) -> list[_Curve]:
        same = [c for c in self.curves if c.reference == reference]
        return same or self.curves


def _tone(lines: np.ndarray) -> np.ndarray:
    return np.clip(lines.sum(axis=-1), LOST, FOUND)


def _on(order: np.ndarray, tone: np.ndarray, width: float) -> np.ndarray:
    """Whether an order falls on one of a tone's lines."""
    k = np.round(order / np.maximum(tone, 1e-9))
    return (np.abs(order - k * tone) <= width) & (k >= 1) & (k <= LINES)


class _Curve:
    """One spectrum, turned into what a line at each place is worth."""

    def __init__(self, s: OrderSpectrum, ratio: float):
        self.reference = s.reference
        self.scale = 1.0 if s.reference == "crank" else 1 / ratio  # its orders per cycle per crank turn
        self.step = s.orders[1] - s.orders[0]
        self.top = s.orders[-1]
        self.width = s.resolution / self.scale
        reach = max(1, int(round(s.resolution / self.step)))
        self.level = np.lib.stride_tricks.sliding_window_view(np.pad(s.level_db, reach, mode="edge"), 2 * reach + 1).max(axis=1)
        # Every whole order of a visible shaft carries some sound, because no two teeth are alike, so those places are
        # compared with each other.
        self.own, self.other = 1.0, ratio * self.scale if s.reference == "crank" else self.scale
        on_other, on_own = (self._whole(s.orders, x, s.resolution) for x in (self.other, self.own))
        gaps = ~on_own & ~on_other & (s.orders > 3 * s.resolution)
        self.gap = np.quantile(self.level[gaps], 1 - CHANCE) if gaps.any() else np.inf
        limits = [self._typical(x) for x in (self.own, self.other)]
        self.limit = np.where(on_own, limits[0], np.where(on_other, limits[1], self.gap))
        self.worth = np.where(self.level > np.maximum(self.limit, self.gap), LOUD, QUIET)
        self.worth = np.append(self.worth, 0.0)  # for lines outside the spectrum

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
        cell = np.rint(order * (self.scale / self.step)).astype(np.int32)
        return self.worth[np.where((cell > 0) & (cell < len(self.level)), cell, len(self.level))]
