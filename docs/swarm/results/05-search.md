# 05 Search

DRAFT: the numbers marked TODO are still being measured on tuning seeds. The held-out seeds 5100 to 5999 haven't been read.

Every number here is synthetic. Commands need `PYTHONPATH=src`. Made-up cases are job 01's machines turned by a hand, with honest tracker noise, job 02's sound and the real listening stage (`benchmarks/search.py`).

**What works.** `innards.search.candidates(evidence, layouts=MESHES)` lists one to three pairs in a row (external, internal, crown both ways round, worm, chain, idler), planetary sets in all six seats alone or beside a pair, one-way clutches behind a pair or a set, and belts or friction wheels alone or beside a pair. In service it lists only meshes, until job 08 can build the rest. `python benchmarks/search.py score --seed 0 --count 70`:

TODO table

**How it decides**
- **Ratio.** Play puts the output on parallel lines against the crank, and the slope of the line that holds most frames is the ratio. On 253 motions without a clutch the error was 0.94 times the stated one (rms), and play threw a plain slope off by 7% of the play at the median and 23% at p95, not the 1.5 times the brief feared. Behind a clutch the output runs on: a plain slope is 4.8% high at the median and 15% at p95. The slowest speed that keeps coming back is the true one. Its error came out 1.7 times too small on 43 clutches, so it's now that much wider.
- **Clips are multiplied, never averaged**, and refused when no single ratio explains both.
- **Sound.** Each tone is either heard, with most of its first 12 lines, or drowned. A line that two tones share counts once, for the lower one.
- **Length.** A machine is listed when its share of the odds is high for its layout, so rare layouts keep their true machine as often as common ones.

**Which machines it can't represent:** linkages, idlers in trains of three pairs, a clutch behind two pairs, two pairs with no tone, two planetary sets, gears of more than 80 teeth, belts that slip, and a belt beside two pairs. An idler's size can't be told from outside, so one entry with 24 teeth stands for all of them.

**Changes wanted in shared files.** Tried on a copy of the repo: the fast tests of `test_pipeline.py`, `test_score.py` and `test_types.py` pass, and three in `test_simple.py` don't, for the reasons below.
- `stages.py`: `from .search import candidates` in place of `from .simple.search import candidates`.
- `simple/weigh.py`: import `from ..search import ratio_odds` in place of `combined_ratio`, then
  ```python
  odds = ratio_odds(evidence)                       # was: ratio, sigma = combined_ratio(evidence)
  sound = LineScore(spectra, odds.best)
  speeds = c.mechanism.speeds()                     # once per candidate, not twice
  speed, output = {name: abs(v) for name, v in speeds.items()}, speeds["output"]
  fit = odds(output)                                # when log_tracks is None
  left = getattr(candidates, "left_out", 0.0)       # in place of p /= p.sum()
  p /= p.sum() + p[:-1].sum() * left / (1 - left)
  dropped = max(0.0, 1.0 - float(p[-1]) - sum(h.probability for h in kept))
  return Posterior(tuple(kept), float(p[-1]), dropped, getattr(candidates, "warnings", ()))
  ```
- `posterior.py`, last field of `Posterior`: `warnings: tuple[str, ...] = ()`.
- `pipeline.py`, after `posterior = ...`: `for warning in posterior.warnings: print(f"Note: {warning}")`.
- `test_simple.py`: `test_too_many_trains_from_clips_that_disagree_a_little...` expects a refusal that isn't needed any more. The seven sizes of 48:16, 36:12 are all there, but the group also holds an idler followed by a chain, with the same ratio and tones, so the test should look at trains of two external pairs only. 24:24 is still the best answer, at 86% where the test asks for over 90%, because more kinds of machine compete.
