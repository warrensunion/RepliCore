"""The search on made-up evidence: no video, so these run in seconds."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from replicore.evidence import AngleTrack, Evidence, OrderSpectrum
from replicore.media import ClipError
from replicore.mechanism import Clutch, Mechanism, Mesh, Planetary, Shaft
from replicore.search import candidates, find
from replicore.search.layouts import LISTS, Look, Rows
from replicore.search.prior import KINDS, LAYOUTS, SEATS, WAY, Space, allowed_share, axis_odds, pairs
from replicore.search.ratio import measure, ratio_odds
from replicore.search.sound import LOUD, QUIET, Tones, _tone
from replicore.simple.generate import one_mesh, two_mesh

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


def test_frames_from_before_the_hand_starts_do_not_outvote_the_turning():
    """Behind a clutch the output's lead keeps changing, so no line holds for long. Frames in which nothing moves yet lie on
    a line of any slope, and with this seed, 1 in 300, they outnumbered those on any other."""
    rng = np.random.default_rng(199)
    turn = np.r_[np.zeros(30), np.cumsum(np.r_[np.linspace(0, 1, 40), np.ones(500)])]
    turn *= 13 / turn[-1]
    lead = np.cumsum(np.maximum(np.sin(2 * np.pi * turn + 1) + rng.normal(0, 0.2), 0) * np.gradient(turn)) * 2.5 * rng.uniform(0.5, 2)
    t = np.arange(len(turn)) / 60
    tracks = [
        AngleTrack(part, t, angle + rng.normal(0, 0.07 * DEG, len(t)), np.full(len(t), 0.07 * DEG), 0.1 * DEG, 0.1 * DEG)
        for part, angle in (("crank", 2 * np.pi * turn), ("output", -1.7 * 2 * np.pi * turn - lead))
    ]
    plain = 1.7 + lead[-1] / (2 * np.pi * 13)
    assert measure(*tracks)[0] == pytest.approx(-plain, rel=0.05)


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
        allowed = [(a, b) for a, b in allowed if kind != "worm" or b >= 10]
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


def test_no_worm_turns_a_wheel_of_fewer_than_ten_teeth():
    """Nobody makes one. When 1:5 was allowed, it took the top spot from four ordinary pairs out of 30 on film, because a
    worm with one thread has a tone at every whole turn of the crank and claims whatever is there."""
    assert not pairs()["worm"][:, :10].any() and pairs()["worm"][1:5, 10:].all()
    found = candidates([seen_and_heard(one_mesh(60, 12))])
    wheels = [c.teeth_b for f in found for c in f.mechanism.couplings if c.kind == "worm"]
    assert min(wheels, default=10) >= 10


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
    tones = Tones([seen_and_heard(one_mesh(45, 16)).spectra], 45 / 16)
    assert tones.crank.argmax() == 45 and tones.output.argmax() == 16
    assert tones.crank[45] > 7 and np.sort(tones.crank)[-2] < 0.8 * tones.crank[45]
    assert tones.together((np.array([45.0]), "crank"))[0] == pytest.approx(tones.crank[45], abs=2)


def test_places_that_both_shafts_turn_past_are_expected_to_be_louder():
    """In a train of 1 to 3, every whole order of the crank is one of the output too and holds the clutter of both. Judged
    as the output's alone, nearly all of them were loud, and trains of three pairs that aren't there beat the true one."""
    rng, orders = np.random.default_rng(0), np.arange(0, 420, 0.005)
    level = rng.normal(0, 2, len(orders))
    level[::200] += 6  # whole orders of the output
    level[::600] += 6  # and of the crank, which turns three times as fast
    curve = Tones([[OrderSpectrum("output", orders, level, 0.02)]], 1 / 3).clips[0]["output"]
    assert np.mean(curve.lines(np.arange(1.0, 140)) > 1) < 0.1


def test_a_tone_nobody_hears_costs_three_at_most():
    tones = Tones([seen_and_heard(two_mesh(45, 16, 31, 23), mute=(0,)).spectra] * 2, 45 * 31 / 16 / 23)
    assert tones.crank.min() >= -3 and tones.crank[45] < 3 and tones.output[23] > 7


def test_a_gear_heard_only_in_its_first_lines_still_counts():
    """Higher overtones are quieter, so many quiet gears are heard up to the fourth or fifth line and no further."""
    loud, up_to_five = np.full((1, 12), LOUD), np.array([[LOUD] * 5 + [QUIET] * 7])
    assert _tone(loud)[0] > _tone(up_to_five)[0] > 2
    assert _tone(up_to_five)[0] - _tone(up_to_five[:, ::-1])[0] > 2  # nothing makes the last five alone


def test_a_loose_ratio_is_not_used_to_place_a_gear_on_the_other_shaft():
    """The faster shaft hears more lines, but where the crank's gear falls on it depends on the ratio."""
    e, r = seen_and_heard(one_mesh(71, 16)), 71 / 16
    assert Tones([e.spectra], r, 1e-5).crank.argmax() == 71
    assert Tones([e.spectra], r * 1.004, 0.004).crank.argmax() == 71


def test_a_clip_that_only_follows_the_crank_is_still_heard():
    e, r = seen_and_heard(one_mesh(45, 16)), 45 / 16
    alone, beside = Tones([e.spectra], r), Tones([e.spectra, e.spectra[:1]], r)
    assert len(beside.heard("crank")) == 2 and beside.crank[45] >= alone.crank[45]


def test_lines_that_two_gears_share_count_once():
    """45:15 alone makes every line that 45:30 and then 30:15 would make."""
    tones = Tones([seen_and_heard(one_mesh(45, 15)).spectra], 3.0)
    assert tones.both[45, 15] == pytest.approx(tones.crank[45], abs=0.01)
    assert tones.both[45, 30] < tones.crank[45] + 1  # every line of the second is the first's second, fourth, sixth...


def test_a_gear_whose_lines_all_belong_to_a_lower_tone_earns_nothing():
    """The output's 40 teeth make 24.67 lines per turn of the crank, and three times that is 74. So 74 teeth on the crank
    fit perfectly, and tens of thousands of trains that start with 74 outranked the true one."""
    r = 37 / 60
    e = SimpleNamespace(spectra=(heard(one_mesh(37, 60), "crank", mute=(0,), extra=(40 * r,)), heard(one_mesh(37, 60), "output", 12 * r, mute=(0,), extra=(40.0,))))
    tones = Tones([e.spectra], r)
    assert tones.crank[74] > 4 and tones.output[40] > 7
    assert tones.both[74, 40] < tones.output[40] + 0.5
    middle = tones.together((np.array([74.0]), "crank"), (np.array([40 * r]), "output"), (np.array([3 * 74.0]), "crank"))
    assert middle[0] < tones.output[40] + 0.5


def test_without_sound_every_tone_is_as_good():
    tones = Tones([], 3.0)
    assert not tones.crank.any() and not tones.both.any() and not tones.together((np.array([20.5]), "crank")).any()


def nothing_seen(space, way):
    flat = lambda r: np.zeros(np.shape(r))
    return Look(space, 0.0, np.inf, way, Tones([], 1.0), flat, flat, cut=np.inf, most=10**9, starts=10**9)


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


def drivetrain(m):
    """What tells two gear trains apart: kinds, tooth counts and order, without what stands for any size of idler."""
    parts, out, skip = list(m.couplings), [], False
    for x, y in zip(parts, [*parts[1:], None]):
        if skip:
            skip = False
        elif isinstance(x, Mesh) and isinstance(y, Mesh) and x.kind == y.kind == "external" and x.teeth_b == y.teeth_a:
            out.append(("idler", x.teeth_a, y.teeth_b))
            skip = True
        else:
            out.append((x.kind, x.teeth_a, x.teeth_b) if isinstance(x, Mesh) else (x.teeth_sun, x.teeth_ring, x.sun, x.carrier) if isinstance(x, Planetary) else type(x).__name__)
    return tuple(out)


def trains(found):
    return {drivetrain(c.mechanism): c for c in found}


def test_the_seven_sizes_of_a_hidden_shaft_are_all_listed():
    found = candidates([seen_and_heard(two_mesh(48, 16, 36, 12))])
    listed = {k for k in trains(found) if len(k) == 2 and k[0][:2] == ("external", 48) and k[1][0::2] == ("external", 12)}
    assert listed >= {(("external", 48, 4 * k), ("external", 9 * k, 12)) for k in range(2, 9)}
    assert found.left_out < 0.05 and "aren't listed" not in " ".join(found.warnings)


@pytest.mark.parametrize("m", [one_mesh(45, 15), one_mesh(17, 41), one_mesh(24, 24), two_mesh(45, 16, 31, 23), two_mesh(24, 36, 11, 12)])
@pytest.mark.parametrize("play", [0, 10, 26])
def test_the_true_gears_are_listed_with_play(m, play):
    e = seen_and_heard(m)
    e = replace(e, tracks=turning(m.speeds()["output"], 12, play * DEG, "every turn").tracks)
    assert drivetrain(m) in trains(candidates([e]))


@pytest.mark.parametrize("m", [one_mesh(6, 40), one_mesh(33, 5), two_mesh(45, 7, 31, 23)])
def test_wheels_of_five_to_seven_teeth_are_listed(m):
    assert drivetrain(m) in trains(candidates([seen_and_heard(m)]))


def test_larger_wheels_are_listed_when_asked_for():
    m = two_mesh(104, 16, 31, 23)
    assert drivetrain(m) in trains(candidates([seen_and_heard(m)], space=Space(most=120)))


def test_three_pairs_survive_a_muted_tone_and_five_false_ones():
    names = ["crank", "s1", "s2", "output"]
    teeth = [(45, 16), (31, 23), (20, 53)]
    m = Mechanism(tuple(Shaft(n, n in ("crank", "output")) for n in names), tuple(Mesh(a, b, *t) for a, b, t in zip(names, names[1:], teeth)))
    assert drivetrain(m) in trains(candidates([seen_and_heard(m)]))
    for mute in range(3):
        found = candidates([seen_and_heard(m, mute=(mute,), extra=(13.3, 27.1, 38.6, 71.9, 88.2), seed=mute)])
        assert drivetrain(m) in trains(found), mute


def test_every_layout_has_the_same_chance_to_keep_its_true_machine():
    """A layout that's four times as rare lists machines with a quarter of the share."""
    def rows(name, shares):
        return Rows(name, np.log(shares), np.zeros(len(shares)), np.zeros(len(shares)), lambda n: (name, n))
    share = 0.5 * find.RARE * LAYOUTS["pair"]
    found = find._choose([rows("pair", np.r_[1.0, np.full(3000, share)]), rows("three pairs", np.full(3000, share))], ratio_odds([turning(-3.0)]), 1)
    listed = [c.mechanism[0] for c in found]
    assert listed.count("three pairs") == 3000 and listed.count("pair") == find.EACH
    assert found.left_out == pytest.approx((3001 - find.EACH) * share, rel=0.02)


def test_when_all_are_unlikely_it_lists_as_many_as_it_can():
    flat = Rows("two pairs", np.zeros(300_000), np.zeros(300_000), np.zeros(300_000), lambda n: n)
    sure = Rows("pair", np.log([400_000.0]), np.zeros(1), np.zeros(1), lambda n: n)
    assert len(find._choose([flat, sure], ratio_odds([turning(-3.0)]), 1)) == find.MOST


@pytest.mark.parametrize("ratio, honest", [(3.0, 0.05), (1.21, 1.0)])
def test_what_unheard_trains_of_three_pairs_are_worth_matches_a_count_by_hand(ratio, honest):
    """Many land on exactly 3, so their ratios mustn't be smeared out."""
    space, odds = Space(8, 12), ratio_odds([turning(ratio, honest=honest * DEG)])
    every = [(a / b, WAY[kind], t[a, b]) for kind, t in pairs(space).items() if kind != "idler" for a, b in zip(*np.nonzero(t))]
    r, way, chance = np.array(every).T
    chance = chance / chance.sum()
    three = np.multiply.outer(np.multiply.outer(r * way, r * way), r * way)
    likely = np.multiply.outer(np.multiply.outer(chance, chance), chance)
    by_hand = LAYOUTS["three pairs"] * float((likely * np.exp(odds(three.ravel()).reshape(three.shape))).sum())
    assert find._unlisted(space, 1, odds).lost == pytest.approx(by_hand, rel=0.1)


@pytest.mark.parametrize("play", [2, 4, 8, 12])
@pytest.mark.parametrize("m", [one_mesh(45, 15), two_mesh(20, 30, 15, 30)])
def test_play_that_hides_in_a_trackers_loose_claims_leaves_the_true_gears_listed(m, play):
    """Today's tracker claims half a degree and does far better. Play of a few times that can pass for a slanted line, so
    the ratio comes out wrong, and only the wide part of its odds keeps the true gears."""
    e = seen_and_heard(m)
    late = turning(m.speeds()["output"], play=play * DEG)
    e = replace(e, tracks=tuple(replace(t, drift=0.5 * DEG, end_to_end=None) for t in late.tracks))
    assert drivetrain(m) in trains(candidates([e]))


@pytest.mark.parametrize("last", ["external", "chain"])
def test_an_output_that_hardly_turns_still_gets_a_list(last):
    """Play makes ratios on both sides of zero possible here, and the list used to come out empty."""
    m = Mechanism((Shaft("crank", True), Shaft("output", True), Shaft("s1", False)), (Mesh("crank", "s1", 1, 50, "worm"), Mesh("s1", "output", 30, 60, last)))
    found = candidates([replace(turning(m.speeds()["output"], 6), spectra=(heard(m, turns=6),))])
    assert drivetrain(m) in trains(found) and found.left_out < 0.5


def test_an_empty_list_says_why():
    found = candidates([turning(1000.0)], ("pair",))
    assert not found and found.left_out == 1 and "1e+03 times" in found.warnings[0]


def test_clips_that_agree_only_because_of_play_come_with_a_warning():
    m = one_mesh(15, 45)
    e = replace(seen_and_heard(m), clip="first")
    crank, output = e.tracks
    faster = replace(e, clip="second", tracks=(crank, replace(output, angle=1.01 * output.angle)))
    said = " ".join(candidates([e, faster]).warnings)
    assert "first" in said and "second" in said and "0.3367" in said
    assert not any("second" in w for w in candidates([e, replace(e, clip="second")]).warnings)


def test_it_says_that_the_true_train_of_three_pairs_is_often_not_listed():
    m = Mechanism(
        (Shaft("crank", True), Shaft("output", True), Shaft("s1", False), Shaft("s2", False)),
        (Mesh("crank", "s1", 41, 55), Mesh("s1", "s2", 14, 42, "internal"), Mesh("s2", "output", 76, 55)),
    )
    assert "three pairs are often missing" in " ".join(candidates([seen_and_heard(m, mute=(1, 2))]).warnings)


def test_without_sound_it_says_that_much_is_left_out():
    found = candidates([turning(3.0)])
    assert found.left_out > 0.01 and "aren't listed" in " ".join(found.warnings)


@pytest.mark.parametrize("seat", range(6))
def test_every_seat_of_a_planetary_set_is_found(seat):
    turned, fixed, driven = SEATS[seat]
    m = Mechanism((Shaft("crank", True), Shaft("output", True)), (Planetary(**{turned: "crank", fixed: "ground", driven: "output"}, teeth_sun=18, teeth_ring=54),))
    assert drivetrain(m) in trains(candidates([seen_and_heard(m)], layouts=LISTS))


def test_a_belt_beside_a_gear_is_found():
    m = Mechanism((Shaft("crank", True), Shaft("output", True), Shaft("s1", False)), (Mesh("crank", "s1", 45, 16), Mesh("s1", "output", 31.7, 20, "belt")))
    found = candidates([seen_and_heard(m)], layouts=LISTS)
    hit = [c.mechanism for c in found if [getattr(x, "kind", "") for x in c.mechanism.couplings] == ["external", "belt"] and c.mechanism.couplings[0].teeth_a == 45]
    assert any(x.couplings[0].teeth_b == 16 and x.speeds()["output"] == pytest.approx(m.speeds()["output"], rel=1e-3) for x in hit)


def test_only_meshes_are_listed_unless_more_is_asked_for():
    assert all(isinstance(c, Mesh) and c.kind not in ("belt", "friction") for x in candidates([seen_and_heard(one_mesh(45, 15))]) for c in x.mechanism.couplings)


def test_a_clutch_that_runs_on_keeps_the_true_gears():
    m = Mechanism((Shaft("crank", True), Shaft("output", True), Shaft("s1", False)), (Mesh("crank", "s1", 50, 20, "chain"), Clutch("s1", "output", 1)))
    e = replace(seen_and_heard(m), tracks=turning(2.5, 12, runs_on=8 * DEG).tracks)
    assert drivetrain(m) in trains(candidates([e], layouts=LISTS))


def test_another_reading_of_the_picture_is_searched_too():
    """The output is really turning one turn a second slower than the likelier reading says."""
    m = one_mesh(45, 15)
    e = seen_and_heard(m)
    crank, output = e.tracks
    shifted = replace(output, angle=output.angle + 2 * np.pi * output.t, aliases=((0.0, 0.99), (-1.0, 0.01)))
    assert drivetrain(m) in trains(candidates([replace(e, tracks=(crank, shifted))]))


def test_an_output_that_stands_still_says_what_to_try():
    e = turning(-3.0)
    still = replace(e.track("output"), angle=np.random.default_rng(0).normal(0, 1e-3, len(e.track("output").t)))
    with pytest.raises(ClipError, match="other way"):
        candidates([replace(e, tracks=(e.track("crank"), still))])


def test_too_few_turns_say_to_film_more():
    with pytest.raises(ClipError, match="more turns"):
        candidates([turning(2.37, 0.6, honest=3 * DEG, noise=DEG)])


def placed(e, apart):
    """The same evidence, with the crank and the output seen so many pixels apart."""
    crank, output = e.tracks
    return replace(e, tracks=(replace(crank, centre=(100.0, 100.0), radius=60.0), replace(output, centre=(100.0 + apart, 100.0), radius=50.0)))


def test_shafts_on_one_axis_settle_the_size_of_the_hidden_one():
    """48:16 then 40:24 needs the hidden gears 16k and 40k. Only at one size are both pairs equally far across."""
    m = two_mesh(48, 16, 40, 24)
    e = seen_and_heard(m)
    odds = lambda found: {k: c.log_prior + c.log_tracks for k, c in trains(found).items() if len(k) == 2 and {k[0][0], k[1][0]} == {"external"}}
    free, tied = odds(candidates([placed(e, 200.0)])), odds(candidates([placed(e, 3.0)]))
    same = [(("external", 48, 2 * k), ("external", 5 * k, 24)) for k in range(4, 17)]
    others = [k for k in same if k != drivetrain(m)]
    assert max(free[k] for k in others) >= free[drivetrain(m)] - 0.01
    assert tied[drivetrain(m)] > max(tied.get(k, -99) for k in others) + 3


@pytest.mark.parametrize("shared", [None, True, False])
def test_priors_still_add_up_when_the_axes_are_known(shared):
    space = replace(SMALL, sun=9, ring=30, most=10)
    factor = axis_odds(space, shared)
    total = LAYOUTS["linkage"] * factor["linkage"]
    for layout in LISTED:
        for way in (1, -1):
            look = replace(nothing_seen(space, way), shared=shared)
            total += np.exp(LISTS[layout](look).prior).sum() * factor[layout]
    assert total == pytest.approx(1)


def test_a_planetary_set_alone_needs_one_axis_and_a_single_pair_needs_two():
    assert axis_odds(Space(), True)["pair"] == 0 and axis_odds(Space(), False)["planetary"] == 0
    assert set(axis_odds(Space(), None).values()) == {1.0}
