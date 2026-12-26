"""The search on made-up evidence: no video, so these run in seconds."""

from dataclasses import replace

import numpy as np
import pytest

from innards.evidence import AngleTrack, Evidence, OrderSpectrum
from innards.media import ClipError
from innards.search.layouts import LISTS, Look
from innards.search.prior import KINDS, LAYOUTS, Space, allowed_share, pairs
from innards.search.ratio import ratio_odds
from innards.search.sound import Tones
from innards.simple.generate import one_mesh, two_mesh

DEG = np.pi / 180


def turning(ratio, turns=12.0, play=0.0, when="at half", honest=0.05 * DEG, noise=0.05 * DEG, seed=0, name="made-up", runs_on=0.0):
    """Tracks of a hand-turned machine, at 60 frames a second, whose errors are what they claim.

    play: radians at the output, taken up "at half" of the clip or in "every turn". runs_on: a clutch lets the output gain
    this many radians on every turn.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(turns / 1.2 * 60)) / 60
    crank = 2 * np.pi * turns * t / t[-1] + 0.1 * np.sin(2 * np.pi * turns * t / t[-1])
    turn = crank / (2 * np.pi)
    loose = (turn > turns / 2) if when == "at half" else np.clip(8 * (turn % 1) - 5, 0, 1) * (turn % 1 < 0.9)
    output = ratio * crank - np.sign(ratio) * play * loose
    output += np.sign(ratio) * runs_on * (np.floor(turn) + np.clip(4 * (turn % 1) - 1, 0, 1))
    tracks = [
        AngleTrack(part, t, angle + rng.normal(0, noise, len(t)) + rng.normal(0, honest) * (t / t[-1]), np.full(len(t), noise), noise, honest)
        for part, angle in (("crank", crank), ("output", output))
    ]
    return Evidence(name, "crank_steady", tuple(tracks))


@pytest.mark.parametrize("ratio", [-3.0, 0.21, 7.9])
def test_the_ratio_and_its_error_are_honest_without_play(ratio):
    off = [ratio_odds([turning(ratio, seed=s)]) for s in range(40)]
    off = np.array([(o.best - ratio) / o.sigma for o in off])
    assert 0.5 < np.sqrt(np.mean(off**2)) < 1.4


@pytest.mark.parametrize("play", [5, 10, 26])
@pytest.mark.parametrize("when", ["at half", "every turn"])
def test_play_between_the_teeth_does_not_rule_out_the_true_ratio(play, when):
    """The simple search put the ratio of 45:15 off by up to 1.5 times the play over the whole turn."""
    for seed in range(5):
        odds = ratio_odds([turning(-3.0, 11, play * DEG, when, seed=seed)])
        assert odds(-3.0) > odds(odds.best) - 4.5  # within three standard errors


def test_the_odds_are_a_density():
    odds = ratio_odds([turning(-3.0), turning(-3.0, 3, seed=1, name="second")])
    r = np.linspace(-3.2, -2.8, 400_001)
    assert np.trapezoid(np.exp(odds(r)), r) == pytest.approx(1, abs=0.02)


def test_a_long_clip_with_play_does_not_outweigh_a_clean_short_one():
    clips = [turning(-3.0, 20, 26 * DEG, name="long"), turning(-3.0, 3, name="short", seed=1)]
    odds = ratio_odds(clips)
    assert odds(-3.0) > odds(odds.best) - 4.5


@pytest.mark.parametrize("order", [1, -1])
def test_clips_of_two_machines_are_refused_and_named(order):
    clips = [turning(-45 / 16, name="low"), turning(-45 / 16, name="low again", seed=1), turning(-44 / 16, name="high", seed=2)]
    with pytest.raises(ClipError, match="one gear.*low.*high|one gear.*high.*low"):
        ratio_odds(clips[::order])


def test_play_in_one_clip_is_not_a_contradiction():
    clips = [turning(-3.0), turning(-3.0, 8, 26 * DEG, name="loose", seed=1)]
    odds = ratio_odds(clips)
    assert odds(-3.0) > odds(odds.best) - 4.5


def test_a_clip_has_to_show_the_crank_turning_one_way():
    with pytest.raises(ClipError, match="crank_steady"):
        ratio_odds([replace(turning(-3.0), action="reverse")])



SMALL, SMALLER = Space(least=8, most=12), Space(least=8, most=10)  # small enough to go through by hand


def by_hand(space):
    """Every pair of wheels with its share, worked out the slow way: {(kind, a, b): probability}."""
    sizes, out = range(space.least, space.most + 1), {}
    for kind, share in KINDS.items():
        allowed = [(a, b) for a in (range(1, 5) if kind == "worm" else sizes) for b in sizes if kind != "internal" or abs(a - b) >= 8]
        round_ones = {}
        for a, b in allowed if kind != "worm" else ():
            low = a // np.gcd(a, b), b // np.gcd(a, b)
            if max(low) <= 5:
                round_ones.setdefault(low, []).append((a, b))
        for pair in allowed:
            out[kind, *pair] = share / len(allowed) * (0.7 if round_ones else 1)
        for ones in round_ones.values():
            for pair in ones:
                out[kind, *pair] += share * 0.3 / len(round_ones) / len(ones)
    whole = sum(out.values())  # a kind that this small space has no room for
    return {k: v / whole for k, v in out.items()}


def test_pair_priors_match_a_count_by_hand():
    table = pairs(SMALL)
    for (kind, a, b), p in by_hand(SMALL).items():
        assert table[kind][a, b] == pytest.approx(p, rel=1e-12), (kind, a, b)
    assert sum(t.sum() for t in table.values()) == pytest.approx(1)


@pytest.mark.parametrize("space", [SMALL, Space()])
def test_pair_priors_add_up_to_one(space):
    assert sum(t.sum() for t in pairs(space).values()) == pytest.approx(1)


def test_two_and_three_pairs_share_what_equal_neighbours_would_have_had():
    """Two outside gears of the same size on one shaft are an idler, which is a kind of its own."""
    one = by_hand(SMALL)
    touch = lambda x, y: x[0] in ("external", "idler") and y[0] in ("external", "idler") and x[2] == y[1]
    two = sum(p * q for x, p in one.items() for y, q in one.items() if not touch(x, y))
    assert allowed_share(SMALL, 2) == pytest.approx(two)
    few = {k: v for k, v in one.items() if k[0] != "idler"}
    first = {}
    for x, p in few.items():
        first[x[0] == "external", x[2]] = first.get((x[0] == "external", x[2]), 0) + p
    three = sum(
        p * q * r for (outside, b), p in first.items() for y, q in few.items() if not (outside and y[0] == "external" and b == y[1])
        for z, r in few.items() if not touch(y, z)
    )
    assert allowed_share(SMALL, 3) == pytest.approx(three / sum(few.values()) ** 3)


def heard(m, reference="crank", turns=12.0, mute=(), extra=(), seed=0):
    """Noise like a real listener's, with 25 dB lines at the first 12 multiples of every mesh tone, whole orders of both
    visible shafts a little up, and `extra` tones that no gear makes. `mute` names meshes that nobody hears."""
    rng = np.random.default_rng(seed)
    speed = {k: abs(v) for k, v in m.speeds().items()}
    orders = np.arange(0, 420, 0.25 / turns)
    level = 10 * np.log10(np.convolve(rng.exponential(1, len(orders)), np.ones(4) / 4, "same") + 1e-3)
    tones = [(o / speed[reference], 25) for i, o in m.mesh_orders() if i not in mute] + [(o, 25) for o in extra]
    for tone, loud in [(1.0, 4), (speed["output"] / speed["crank"] if reference == "crank" else speed["crank"] / speed["output"], 4), *tones]:
        k = np.arange(1, int(419 / tone) + 1)[: 12 if loud > 9 else None]
        for i in np.round(k * tone * 4 * turns).astype(int):
            level[i - 1 : i + 2] = np.maximum(level[i - 1 : i + 2], rng.normal(loud, 3))
    return OrderSpectrum(reference, orders, level, 1 / turns)


def seen_and_heard(m, turns=12.0, **sound):
    """Honest tracks and both spectra of a machine turned by hand."""
    r = m.speeds()["output"]
    e = turning(r, turns)
    return replace(e, spectra=(heard(m, "crank", turns, **sound), heard(m, "output", turns * abs(r), **sound)))


def test_a_gear_that_is_there_scores_above_every_other():
    tones = Tones([seen_and_heard(one_mesh(45, 16))], 45 / 16)
    assert tones.crank.argmax() == 45 and tones.output.argmax() == 16
    assert tones.crank[45] > 8 and np.sort(tones.crank)[-2] < 0.6 * tones.crank[45]
    assert tones.at(np.array([45.0]))[0] == pytest.approx(tones.crank[45], abs=2)


def test_a_tone_nobody_hears_costs_three_at_most():
    tones = Tones([seen_and_heard(two_mesh(45, 16, 31, 23), mute=(0,))] * 2, 45 * 31 / 16 / 23)
    assert -3 <= tones.crank.min() and tones.crank[45] < 3 and tones.output[23] > 8


def test_lines_that_two_gears_share_count_once():
    """45:15 alone makes every line that 45:30 and then 30:15 would make."""
    tones = Tones([seen_and_heard(one_mesh(45, 15))], 3.0)
    assert tones.both[45, 15] == pytest.approx(tones.crank[45], abs=0.01)
    assert tones.both[45, 30] < tones.crank[45] + 1  # every line of the second is the first's second, fourth, sixth...


def test_without_sound_every_tone_is_as_good():
    tones = Tones([turning(-3.0)], 3.0)
    assert not tones.crank.any() and not tones.both.any() and not tones.at(np.array([20.5])).any()


def nothing_seen(space, way):
    flat = lambda r: np.zeros(np.shape(r))
    return Look(space, 0.0, np.inf, way, Tones([], 1.0), flat, flat, cut=np.inf, most=10**9)


def everything(space, layout):
    """The whole list for a small space, with nothing seen or heard: {couplings: log prior}."""
    out = {}
    for way in (1, -1):
        rows = LISTS[layout](nothing_seen(space, way))
        for i in range(len(rows.prior)):
            m = rows.make(i)
            key = tuple((c.kind, c.a, c.b, c.teeth_a, c.teeth_b, c.crossed) if hasattr(c, "kind") else c for c in m.couplings)
            assert key not in out, "listed twice"
            assert np.sign(m.speeds()["output"]) == way
            out[key] = float(rows.prior[i])
    return out


LISTED = [k for k in LAYOUTS if k != "linkage"]


@pytest.mark.parametrize("layout", LISTED)
def test_each_layouts_priors_add_up_to_its_share(layout):
    space = replace(SMALL, sun=12, ring=40, most=10 if "belt" in layout else 12)
    total = sum(np.exp(LISTS[layout](nothing_seen(space, way)).prior).sum() for way in (1, -1))
    assert total == pytest.approx(LAYOUTS[layout], rel=1e-9)


@pytest.mark.parametrize("layout", LISTED)
def test_nothing_is_listed_twice_and_all_turn_the_right_way(layout):
    assert len(everything(Space(least=8, most=9 if layout != "three pairs" else 8, sun=9, ring=30), layout))


def test_the_shares_of_all_layouts_add_up_to_one():
    assert sum(LAYOUTS.values()) == pytest.approx(1)
    assert sum(KINDS.values()) == pytest.approx(1)


def test_two_pair_list_matches_a_count_by_hand():
    one, listed = by_hand(SMALLER), everything(SMALLER, "two pairs")
    expected = {}
    for x, p in one.items():
        for y, q in one.items():
            if x[0] == "idler" or y[0] == "idler" or (x[0] == y[0] == "external" and x[2] == y[1]):
                continue
            expected[(x[0], "crank", "s1", *x[1:], False), (y[0], "s1", "output", *y[1:], False)] = p * q * LAYOUTS["two pairs"] / allowed_share(SMALLER, 2)
    got = {k: np.exp(v) for k, v in listed.items() if len(k) == 2}
    assert got.keys() == expected.keys()
    assert all(got[k] == pytest.approx(expected[k], rel=1e-9) for k in expected)


def test_an_idler_is_listed_once_with_the_odds_of_every_size():
    listed = everything(SMALL, "pair")
    idlers = {k: np.exp(v) for k, v in listed.items() if len(k) == 2}
    assert len(idlers) == 25 and sum(idlers.values()) == pytest.approx(LAYOUTS["pair"] * pairs(SMALL)["idler"].sum())
    assert all(first[4] == second[3] for first, second in idlers)  # one gear, two meshes


@pytest.mark.parametrize("gain", [3, 10])
def test_an_output_that_runs_on_keeps_the_true_ratio_behind_a_clutch(gain):
    for seed in range(5):
        clip = turning(2.5, 12, runs_on=gain * DEG, seed=seed)
        odds = ratio_odds([clip], clutch=True)
        assert odds(2.5) > odds(odds.best) - 4.5
