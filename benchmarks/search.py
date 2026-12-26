"""Check the search on made-up machines. Every number it prints is synthetic.

    python benchmarks/search.py motions --seed 0 --count 60      simulate and save motions, which everything else reads
    python benchmarks/search.py play --seed 0 --count 60         how far play and clutches throw off the ratio

Motions are kept in data/search/, in a folder named after the code that made them. Tune on seeds below 1000.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import innards  # noqa: F401  first, because it notes when the program started
import numpy as np

from innards.evidence import AngleTrack, Evidence
from innards.generator.cases import random_case
from innards.generator.simulate import simulate, total_play
from innards.heavy import heavy_job
from innards.mechanism import Clutch, Mechanism
from innards.version import code_of

DATA = Path(__file__).resolve().parents[1] / "data" / "search"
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


def motion(job: tuple[int, int, str]) -> Motion:
    """One of job 01's machines, turned by a hand, at 60 frames a second. Simulated once and then read from disk."""
    seed, level, action = job
    folder = DATA / code_of(random_case, simulate)
    file = folder / f"{seed:05d}-{level}-{action}.npz"
    if not file.exists():
        m, shot, _, _ = random_case(seed, level, action)
        run = simulate(m, shot, seed)
        t = np.arange(int(shot.seconds * 60)) / 60
        folder.mkdir(parents=True, exist_ok=True)
        half = file.with_suffix(".part.npz")
        np.savez(half, t=t, m=json.dumps(run.mechanism.to_json()), **{f"q_{k}": np.interp(t, run.t, v) for k, v in run.angles.items()})
        half.replace(file)
    with np.load(file) as saved:
        m = Mechanism.from_json(str(saved["m"]))
        return Motion(seed, level, action, m, total_play(m), saved["t"], {k[2:]: saved[k] for k in saved.files if k.startswith("q_")})


def jobs(seed: int, count: int) -> list[tuple[int, int, str]]:
    """Every fourth clip is cranked slowly, as in job 01's own mix."""
    return [(s, level, "crank_slow" if s % 4 == 3 else "crank_steady") for level in LEVELS for s in range(seed, seed + count)]


def motions(seed: int, count: int) -> list[Motion]:
    wanted = jobs(seed, count)
    folder = DATA / code_of(random_case, simulate)
    if all((folder / f"{s:05d}-{level}-{action}.npz").exists() for s, level, action in wanted):
        return list(map(motion, wanted))
    with heavy_job(), ProcessPoolExecutor(2) as pool:
        return list(pool.map(motion, wanted, chunksize=4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["motions"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    if args.what == "motions":
        print(len(motions(args.seed, args.count)), "motions (synthetic)")


if __name__ == "__main__":
    main()
