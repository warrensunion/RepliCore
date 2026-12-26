"""Check the search on made-up machines. Every number it prints is synthetic.

    python benchmarks/search.py motions --seed 0 --count 60      simulate and save motions, which everything else reads
    python benchmarks/search.py sounds --seed 0 --count 60       the same, with their sound made by job 02's code and heard by
                                                                 the real listening stage
    python benchmarks/search.py play --seed 0 --count 60         how far play and clutches throw off the ratio

Motions are kept in data/search/, in a folder named after the code that made them. Tune on seeds below 1000.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import innards  # noqa: F401  first, because it notes when the program started
import numpy as np

from innards.acoustics import synthesize
from innards.clip import Sound
from innards.evidence import AngleTrack, Evidence, OrderSpectrum
from innards.generator.cases import random_case
from innards.generator.simulate import simulate, total_play
from innards.heavy import heavy_job
from innards.mechanism import Clutch, Mechanism
from innards.simple.listen import order_spectrum
from innards.version import code_of

DATA = Path(__file__).resolve().parents[1] / "data" / "search"
MOVES = random_case, simulate
HEARS = *MOVES, synthesize, order_spectrum
LEVELS = 1, 2, 3, 4
DEG = np.pi / 180


@dataclass(frozen=True)
class Motion:
    seed: int
    level: int
    action: str
    mechanism: Mechanism
    play: float  # all of it added up at the crank, radians
    t: np.ndarray
    angle: dict[str, np.ndarray]

    @property
    def ratio(self) -> float:
        return self.mechanism.speeds()["output"]

    @property
    def clutch(self) -> bool:
        return any(isinstance(c, Clutch) for c in self.mechanism.couplings)


@lru_cache
def folder(*code) -> Path:
    return DATA / code_of(*code)


def motion(job: tuple[int, int, str]) -> Motion:
    """One of job 01's machines, turned by a hand, at 60 frames a second. Simulated once and then read from disk."""
    seed, level, action = job
    file = folder(*MOVES) / f"{seed:05d}-{level}-{action}.npz"
    if not file.exists():
        m, shot, _, _ = random_case(seed, level, action)
        run = simulate(m, shot, seed)
        t = np.arange(int(shot.seconds * 60)) / 60
        file.parent.mkdir(parents=True, exist_ok=True)
        half = file.with_suffix(".part.npz")
        np.savez(half, t=t, m=json.dumps(run.mechanism.to_json()), **{f"q_{k}": np.interp(t, run.t, v) for k, v in run.angles.items()})
        half.replace(file)
    with np.load(file) as saved:
        m = Mechanism.from_json(str(saved["m"]))
        return Motion(seed, level, action, m, total_play(m), saved["t"], {k[2:]: saved[k] for k in saved.files if k.startswith("q_")})


def tracks(m: Motion) -> tuple[AngleTrack, AngleTrack]:
    """What a tracker that states its errors honestly would report, as job 03's is meant to. One in five is like today's
    simple tracker instead: accurate, but saying no more than "half a degree"."""
    rng = np.random.default_rng([m.seed, m.level, 7])
    simple, out = rng.random() < 0.2, []
    for part in ("crank", "output"):
        angle = m.angle[part]
        noise, wobble, off = np.exp(rng.uniform(np.log([0.03, 0.03, 0.02]), np.log([0.3, 0.3, 0.1]))) * DEG
        if simple:
            noise, wobble, off = 0.05 * DEG, 0.03 * DEG, 0.01 * DEG
        n, turns = len(m.t), max(np.ptp(angle) / (2 * np.pi), 0.2)
        seen = angle + rng.normal(0, noise, n) + 2**0.5 * wobble * np.sin(angle + rng.uniform(0, 2 * np.pi))
        seen = seen + rng.normal(0, off) * np.linspace(-0.5, 0.5, n)
        whole = float(np.sqrt(off**2 + (1.91 * wobble / turns) ** 2 + 12 * noise**2 / n))
        drift, whole = (0.5 * DEG, None) if simple else (float(wobble), whole)
        out.append(AngleTrack(part, m.t, seen, np.full(n, noise), drift, whole))
    return tuple(out)


def hear(job: tuple[int, int, str]) -> Evidence:
    """The motion's tracks, and its sound after the real listening stage. No video and no sound file."""
    m = motion(job)
    seen = tracks(m)
    file = folder(*HEARS) / f"{m.seed:05d}-{m.level}-{m.action}.npz"
    if not file.exists():
        recording = random_case(m.seed, m.level, m.action)[3]
        samples = synthesize(m.mechanism, m.t, m.angle, recording, m.seed)
        spectra = [order_spectrum(Sound(samples, 48_000, 0.0), t) for t in seen if t.turns >= 2]
        saved = {f"{s.reference}_{k}": v for s in spectra for k, v in (("top", s.orders[-1]), ("level", s.level_db.astype(np.float32)), ("resolution", s.resolution))}
        file.parent.mkdir(parents=True, exist_ok=True)
        half = file.with_suffix(".part.npz")
        np.savez(half, **saved)
        half.replace(file)
    with np.load(file) as z:
        spectra = tuple(
            OrderSpectrum(p, np.linspace(0, float(z[f"{p}_top"]), len(z[f"{p}_level"])), z[f"{p}_level"].astype(float), float(z[f"{p}_resolution"]))
            for p in ("crank", "output") if f"{p}_top" in z.files
        )
    return Evidence(f"{m.seed}-{m.level}", m.action, seen, spectra)


def jobs(seed: int, count: int) -> list[tuple[int, int, str]]:
    """Every fourth clip is cranked slowly, as in job 01's own mix."""
    return [(s, level, "crank_slow" if s % 4 == 3 else "crank_steady") for level in LEVELS for s in range(seed, seed + count)]


def made(what, seed: int, count: int) -> list:
    """`motion` or `hear` for every job. Making them takes the lock, reading them back doesn't."""
    wanted = jobs(seed, count)
    where = folder(*(MOVES if what is motion else HEARS))
    if all((where / f"{s:05d}-{level}-{action}.npz").exists() for s, level, action in wanted):
        return list(map(what, wanted))
    with heavy_job(), ProcessPoolExecutor(2) as pool:
        return list(pool.map(what, wanted, chunksize=4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["motions", "sounds"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    what = {"motions": motion, "sounds": hear}[args.what]
    print(len(made(what, args.seed, args.count)), f"{args.what} (synthetic)")


if __name__ == "__main__":
    main()
