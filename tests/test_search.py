"""The search on made-up evidence: no video, so these run in seconds."""

from dataclasses import replace

import numpy as np
import pytest

from innards.evidence import AngleTrack, Evidence
from innards.media import ClipError
from innards.search.ratio import ratio_odds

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

