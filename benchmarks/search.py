"""Check the search on made-up machines. Every number it prints is synthetic.

    python benchmarks/search.py motions --seed 0 --count 60      simulate and save motions, which everything else reads
    python benchmarks/search.py sounds --seed 0 --count 60       the same, with their sound made by job 02's code and heard by
                                                                 the real listening stage
    python benchmarks/search.py score --seed 0 --count 60        is the true machine on the list, and at what cost
    python benchmarks/search.py wheels --seed 0 --count 28       what searching for smaller and larger wheels costs and finds
    python benchmarks/search.py whole --seed 300 --count 100     the same on score.py's filmed clips, beside the simple search
    python benchmarks/search.py whole --made --seed 0 --count 10 the same on clips of job 01's machines, which have play

Motions are kept in data/search/, in a folder named after the code that made them. Tune on seeds below 1000.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import replicore  # noqa: F401  first, because it notes when the program started
import numpy as np

from replicore.acoustics import synthesize
from replicore.clip import Sound
from replicore.evidence import AngleTrack, Evidence, OrderSpectrum
from replicore import stages
from replicore.generator.cases import random_case
from replicore.generator.clips import make_clip
from replicore.generator.look import Look
from replicore.generator.simulate import simulate, total_play
from replicore.heavy import heavy_job
from replicore.mechanism import GROUND, Clutch, Mechanism, Mesh, Planetary
from replicore.measure import observe
from replicore.media import ClipError
from replicore.search import LISTS, MESHES, candidates, ratio_odds
from replicore.search.prior import LAYOUTS, Space, allowed_share, pairs
from replicore.shot import Camera
from replicore.simple import search as simple
from replicore.simple.listen import order_spectrum
from replicore.simple.weigh import weigh
from replicore.version import code_of

DATA = Path(__file__).resolve().parents[1] / "data" / "search"
MOVES = random_case, simulate
HEARS = *MOVES, synthesize, order_spectrum
LEVELS = 1, 2, 3, 4
ENDS = {"8 to 80": 0, "5 to 7": 10, "81 to 120": 20}  # added to the level of a machine that has one wheel of this size
RANGES = {"8 to 80": Space(least=8), "5 to 80": Space(), "8 to 120": Space(least=8, most=120)}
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


def case(job: tuple[int, int, str]) -> tuple:
    """One of job 01's machines and how it's filmed. From level 10 up, one wheel is swapped for a smaller or larger one
    than job 01 ever makes."""
    seed, level, action = job
    m, *filming = random_case(seed, level % 10, action)
    if level >= 10:
        rng = np.random.default_rng([seed, level])
        at, wheel = rng.integers(len(m.couplings)), str(rng.choice(["teeth_a", "teeth_b"]))
        size = int(rng.integers(5, 8) if level < 20 else rng.integers(81, 121))
        m = replace(m, couplings=tuple(replace(c, **{wheel: size}) if i == at else c for i, c in enumerate(m.couplings)))
    return m, *filming


def motion(job: tuple[int, int, str]) -> Motion:
    """One of those machines, turned by a hand, at 60 frames a second. Simulated once and then read from disk."""
    seed, level, action = job
    file = folder(*MOVES) / f"{seed:05d}-{level}-{action}.npz"
    if not file.exists():
        m, shot, _, _ = case(job)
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
        recording = case(job)[3]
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


def teeth(m: Mechanism, kinds: bool = True, idlers: bool = False) -> tuple:
    """What makes two machines the same: every tooth count, in order, and the kinds. An idler's size can't be told from
    outside, so it's left out unless `idlers` asks for it. A belt has a size only up to scale, and no size here."""
    row, out = list(m.couplings), []
    while row:
        c = row.pop(0)
        if isinstance(c, Planetary):
            rank = {GROUND: 0, "crank": 1, "output": 99}
            seat = sorted(("sun", "ring", "carrier"), key=lambda k: rank.get(getattr(c, k), 2))  # fixed, turned, driven
            out.append(("planetary", c.teeth_sun, c.teeth_ring, c.planets if kinds else 0, *seat))
        elif isinstance(c, Clutch):
            out.append(("clutch",))
        elif c.kind in ("belt", "friction"):
            out.append((c.kind if kinds else "smooth",))
        elif row and isinstance(row[0], Mesh) and c.kind == row[0].kind == "external" and c.teeth_b == row[0].teeth_a:
            second = row.pop(0)
            out.append(("idler", c.teeth_a, c.teeth_b if idlers else 0, second.teeth_b))
        else:
            out.append((c.kind if kinds else "gears", c.teeth_a, c.teeth_b))
    return tuple(out)


def kind_of(m: Mechanism) -> str:
    """Which row of the results a machine counts in."""
    names = [p[0] for p in teeth(m)]
    if "belt" in names or "friction" in names:
        return "with a belt"
    if "clutch" in names:
        return "with a clutch"
    if "planetary" in names:
        return "planetary"
    if "idler" in names:
        return "with an idler"
    return ("one mesh", "two meshes", "three meshes")[len(names) - 1]


def without(e: Evidence, m: Mechanism, lost: int) -> Evidence:
    """The same evidence with one mesh tone gone: its lines are filled with what the places beside them hold."""
    tones = [o for _, o in m.mesh_orders()]
    rng, out = np.random.default_rng(lost), []
    for s in e.spectra:
        speed = 1.0 if s.reference == "crank" else abs(m.speeds()["output"])
        level, step = s.level_db.copy(), s.orders[1]
        on = lambda tone: abs(s.orders - np.round(s.orders * speed / tone).clip(1) * tone / speed) <= 2 * s.resolution
        gone = on(tones[lost]) & ~np.any([on(t) for i, t in enumerate(tones) if i != lost] or [np.zeros(len(level), bool)], axis=0)
        level[gone] = level[~gone & (s.orders > 3)][rng.integers(0, (~gone & (s.orders > 3)).sum(), gone.sum())]
        out.append(OrderSpectrum(s.reference, s.orders, level, s.resolution))
    return replace(e, spectra=tuple(out))


def look_for(job: tuple) -> dict:
    """Run the search on one case and see where on the list the true machine is. The list is sorted, best first."""
    seed, level, action, lost = job
    m, e = motion((seed, level, action)), hear((seed, level, action))
    row = {"seed": seed, "level": level, "kind": kind_of(m.mechanism), "teeth": teeth(m.mechanism), "lost": lost}
    if lost is not None:
        e = without(e, m.mechanism, lost)
    in_service = row["kind"] in ("one mesh", "two meshes", "three meshes", "with an idler")
    for name, layouts in (("", LISTS), *([("meshes ", MESHES)] if in_service else [])):
        start = time.process_time()
        try:
            found = candidates([e], layouts)
        except ClipError as error:
            row |= {f"{name}cpu": time.process_time() - start, f"{name}length": 0, f"{name}error": str(error)}
            continue
        row |= {f"{name}cpu": time.process_time() - start, f"{name}length": len(found), f"{name}left": found.left_out}
        alike = [(i, c.mechanism) for i, c in enumerate(found) if ends(c.mechanism) == ends(m.mechanism)]
        for key, how in (("exact", {"idlers": True}), ("listed", {}), ("counts", {"kinds": False})):
            true = teeth(m.mechanism, **how)
            row[name + key] = next((i for i, x in alike if teeth(x, **how) == true), None)
        row[name + "alike"] = next((i for i, x in alike if look(x) == look(m.mechanism)), row[name + "listed"])
        if row[name + "counts"] is not None:
            size = len(teeth(m.mechanism))
            row[name + "own"] = sum(len(teeth(c.mechanism)) == size for c in found[: row[name + "counts"]])
        if name:
            row |= {f"odds {k}": v for k, v in verdict(found, e, m.mechanism).items()}
    odds = ratio_odds([e], m.clutch)
    row["below"] = odds(odds.best) - odds(m.ratio)
    row["off"] = (odds.best - m.ratio) / odds.sigma
    return row


def look(m: Mechanism) -> tuple:
    """What a clip shows of a machine: how far the output turns, and the tones."""
    return round(m.speeds()["output"], 6), tuple(sorted({round(o, 6) for _, o in m.mesh_orders()}))


def verdict(found: list, e: Evidence, true: Mechanism) -> dict:
    """What `weigh` makes of a list: whether the group it trusts most sounds and turns like the true machine, how sure it
    is, and how long it takes."""
    start = time.process_time()
    odds = weigh(found, [e])
    row = {"cpu": time.process_time() - start, "right": False, "sure": odds.none_of_these}
    if odds.hypotheses and (sure := odds.group_probability(odds.best.group)) >= odds.none_of_these:
        row |= {"right": look(odds.best.mechanism) == look(true), "sure": sure}
    return row


def plain(found: list) -> list:
    """The same list under the prior that score.py's machines are drawn from: one or two outside pairs, as likely as each
    other, and no idlers or ring gears."""
    rows = [(c, len(c.mechanism.couplings)) for c in found if all(p[0] == "external" for p in teeth(c.mechanism))]
    table = pairs()["external"]
    outside, by_last = table.sum(), table.sum(axis=0)
    alone = LAYOUTS["pair"] * outside
    apart = outside**2 - by_last @ table.sum(axis=1)  # two on one shaft with the same size are an idler
    share = {1: alone, 2: LAYOUTS["two pairs"] / allowed_share(Space(), 2) * apart}
    return [replace(c, log_prior=c.log_prior + float(np.log(0.5 / share[n]))) for c, n in rows if n in share]


def filmed(job: tuple[int, int, str]) -> Evidence:
    """One of job 01's machines on film, play and all, as the stages in service measure it. The picture is a clean one
    without a hand, because today's tracker loses what a hand covers. The clip itself isn't kept."""
    seed, level, action = job
    file = folder(random_case, make_clip, observe, stages.track, stages.listen) / f"{seed:05d}-{level}-{action}.json"
    if not file.exists():
        m, shot, _, recording = random_case(seed, level, action)
        look = replace(Look.random(np.random.default_rng(seed), Camera()), hand=False)
        file.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as place:
            e = observe(make_clip(m, Path(place) / file.stem, shot, Camera(), recording, seed, look=look))
        half = file.with_suffix(".part.json")
        e.save(half)
        half.replace(file)
    return Evidence.load(file)


def whole(job: int | tuple[int, int, str]) -> dict:
    """A clip that was filmed, tracked and heard by the stages in service, through both searches. A number stands for one
    of score.py's clips."""
    e = None
    if isinstance(job, int):
        from score import film, measured

        place = film(job)
        e = measured(place)
        true = Mechanism.from_json(json.loads((place / "truth.json").read_text(encoding="utf-8"))["mechanism"])
    else:
        true = motion(job).mechanism
    row = {"seed": job if isinstance(job, int) else job[:2], "meshes": len(true.couplings), "kind": kind_of(true), "teeth": teeth(true)}
    ours = simple_ones = []
    try:
        e = e or filmed(job)
        odds = ratio_odds([e])
        row["off"] = (odds.best - true.speeds()["output"]) / odds.sigma
        ours = candidates([e])
        simple_ones = simple.candidates([e])
    except ClipError as error:
        row["error"] = str(error)
    for name, found in (("simple", simple_ones), ("ours", ours), ("ours, plain prior", plain(ours))):
        at = next((i for i, c in enumerate(found) if teeth(c.mechanism) == teeth(true)), None)
        odds = verdict(found, e, true) if found else {"cpu": 0.0, "right": False, "sure": 0.0}
        row[name] = {"length": len(found), "listed": at is not None, **odds}
    return row


def score_whole(seed: int, count: int, ours: bool = False) -> None:
    wanted = [j for j in jobs(seed, count) if j[1] < 4] if ours else range(seed, seed + count)
    with heavy_job(), ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(whole, wanted))
    print(f"{'':33s} clips  listed  in the top group  how sure  length  cpu s of weigh")
    for kind in sorted({r["kind"] for r in rows}):
        some = [r for r in rows if r["kind"] == kind]
        for name in ("simple", "ours", "ours, plain prior"):
            of = lambda key: np.array([r[name][key] for r in some], float)
            print(f"{kind:14s} {name:18s} {len(some):5d}  {of('listed').mean():6.0%}  {of('right').sum():6.0f} {of('right').mean():8.0%}  {of('sure').mean():8.0%}  {np.median(of('length')):6.0f}  {np.median(of('cpu')):.2f}")
    lost = [r["seed"] for r in rows if not r["ours"]["length"]]
    print(f"{len(lost)} of {len(rows)} clips gave no list, because the tracker lost a part or the search refused:", *lost)
    for r in rows:
        if r["simple"]["right"] != r["ours"]["right"] or not r["ours"]["listed"]:
            print(r["seed"], r["teeth"], {k: (v["listed"], v["right"], round(v["sure"], 2)) for k, v in r.items() if isinstance(v, dict)}, f"ratio off by {r.get('off', np.nan):.1f} errors", r.get("error", "")[:70])
    print("all of it synthetic")


def ends(m: Mechanism) -> tuple:
    """Quick to work out, and the same for machines that are."""
    first, last = m.couplings[0], next(c for c in reversed(m.couplings) if not isinstance(c, Clutch))
    size = lambda c, k: 0 if getattr(c, "kind", "") in ("belt", "friction") else getattr(c, k, 0) or c.teeth_ring
    return size(first, "teeth_a"), size(last, "teeth_b")


def score(seed: int, count: int, lose: bool) -> None:
    cases = [(*job, None) for job in jobs(seed, count)]
    made(hear, seed, count)
    if lose:
        cases = [(*job[:3], i) for job in cases for i in range(len(motion(job[:3]).mechanism.mesh_orders()))]
    with heavy_job(), ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(look_for, cases, chunksize=4))
    print(f"{'kind':16s} cases  listed  counts only  idler size too  or one with its ratio and tones   length median, p95   cpu s median, p95, most   left out")
    order = "one mesh", "two meshes", "three meshes", "planetary", "with an idler", "with a clutch", "with a belt"
    for kind in order:
        some = [r for r in rows if r["kind"] == kind]
        if some:
            hit = lambda key: f"{sum(r.get(key) is not None for r in some):3d} {np.mean([r.get(key) is not None for r in some]):4.0%}"
            of = lambda key, *q: "  ".join(f"{v:7.4g}" for v in np.quantile([r.get(key, 0) for r in some], q))
            print(f"{kind:16s} {len(some):4d}  {hit('listed')}  {hit('counts')}  {hit('exact')}  {hit('alike')}  {of('length', 0.5, 0.95)}  {of('cpu', 0.5, 0.95, 1)}  {np.mean([r.get('left', 1) for r in some]):.3f}")
    served = [r for r in rows if "odds cpu" in r]
    print("\nThe layouts in service, and the odds that weigh gives them")
    print(f"{'kind':16s} cases  listed  counts only   in the top group  how sure   length median, p95   cpu s median, p95: search  odds  both")
    for kind in order:
        some = [r for r in served if r["kind"] == kind]
        if some:
            of = lambda key: np.array([r.get(key) or 0.0 for r in some], float)
            hit = lambda key: f"{np.mean([r.get(key) is not None for r in some]):6.0%}"
            both = lambda v: "  ".join(f"{q:5.4g}" for q in np.quantile(v, [0.5, 0.95]))
            print(f"{kind:16s} {len(some):4d}  {hit('meshes listed')}  {hit('meshes counts')}  {of('odds right').mean():6.0%}  {of('odds sure').mean():6.0%}  {both(of('meshes length'))}  {both(of('meshes cpu'))}  {both(of('odds cpu'))}  {both(of('meshes cpu') + of('odds cpu'))}")
    missed = [r for r in rows if r.get("listed") is None]
    where = DATA / f"score-{seed}-{count}{'-lose' if lose else ''}.json"
    where.write_text(json.dumps(rows), encoding="utf-8")
    for r in missed:
        print("missed", r["seed"], r["level"], r["kind"], r["teeth"], "" if r["lost"] is None else f"tone {r['lost']} lost", f"ratio {r['below']:.1f} nats below", r.get("error", "")[:60])
    print("all of it synthetic")


def by_range(job: tuple[int, int, str]) -> list[dict]:
    """One case, searched with each range of tooth counts."""
    m, e, rows = motion(job).mechanism, hear(job), []
    for name, space in RANGES.items():
        start = time.process_time()
        try:
            found = candidates([e], space=space)
        except ClipError:
            found = []
        row = {"wheel": job[1] // 10 * 10, "range": name, "cpu": time.process_time() - start, "length": len(found)}
        row["listed"] = any(teeth(c.mechanism) == teeth(m) for c in found)
        odds = verdict(found, e, m) if found else {"cpu": 0.0, "right": False, "sure": 0.0}
        rows.append(row | {"both": row["cpu"] + odds["cpu"], "right": odds["right"], "sure": odds["sure"]})
    return rows


def score_wheels(seed: int, count: int) -> None:
    levels = [end + level for end in ENDS.values() for level in (1, 2)]
    with heavy_job(), ProcessPoolExecutor(2) as pool:
        cases = list(pool.map(by_range, jobs(seed, count, levels), chunksize=2))
    print("one or two outside pairs, where one wheel has   searched  cases  listed  in the top group  wrong but 90% sure  length median, p95   cpu s of the search median, p95   and with weigh")
    for wheel, end in ENDS.items():
        for name in RANGES:
            some = [r for rows in cases for r in rows if (r["wheel"], r["range"]) == (end, name)]
            of = lambda key: "  ".join(f"{v:7.4g}" for v in np.quantile([r[key] for r in some], [0.5, 0.95]))
            wrong = sum(not r["right"] and r["sure"] >= 0.9 for r in some)
            print(f"{wheel:>12s} teeth  {name:>8s}  {len(some):4d}  {sum(r['listed'] for r in some):4d}  {sum(r['right'] for r in some):4d}  {wrong:4d}  {of('length')}  {of('cpu')}  {of('both')}")
    inside = [{r["range"]: r["right"] for r in rows} for rows in cases if not rows[0]["wheel"]]
    for name in list(RANGES)[1:]:
        lost, won = (sum(r["8 to 80"] == before and r[name] != before for r in inside) for before in (True, False))
        print(f"of {len(inside)} machines inside 8 to 80, searching {name} loses the top spot of {lost} and wins it for {won}")
    print("all of it synthetic")


def jobs(seed: int, count: int, levels: Iterable[int] = LEVELS) -> list[tuple[int, int, str]]:
    """Every fourth clip is cranked slowly, as in job 01's own mix."""
    return [(s, level, "crank_slow" if s % 4 == 3 else "crank_steady") for level in levels for s in range(seed, seed + count)]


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
    parser.add_argument("what", choices=["motions", "sounds", "score", "whole", "wheels"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--lose", action="store_true", help="score: with one mesh tone missing, each in turn")
    parser.add_argument("--made", action="store_true", help="whole: film job 01's machines instead of score.py's")
    args = parser.parse_args()
    if args.what == "score":
        return score(args.seed, args.count, args.lose)
    if args.what == "whole":
        return score_whole(args.seed, args.count, args.made)
    if args.what == "wheels":
        return score_wheels(args.seed, args.count)
    what = {"motions": motion, "sounds": hear}[args.what]
    print(len(made(what, args.seed, args.count)), f"{args.what} (synthetic)")


if __name__ == "__main__":
    main()
