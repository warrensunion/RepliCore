# 05 Search

DRAFT: the numbers marked TODO are still being measured on tuning seeds. The held-out seeds 5100 to 5999 haven't been read.

Every number here is synthetic. Commands need `PYTHONPATH=src`. Made-up cases are job 01's machines turned by a hand, with honest tracker noise, job 02's sound and the real listening stage (`benchmarks/search.py`).

**What works.** `innards.search.candidates(evidence, layouts=MESHES)` lists one to three pairs in a row (external, internal, crown both ways round, worm, chain, idler), planetary sets in all six seats alone or beside a pair, one-way clutches behind a pair or a set, and belts or friction wheels alone or beside a pair. In service it lists only meshes, until job 08 can build the rest. `python benchmarks/search.py score --seed 0 --count 70`:

TODO table

**How it decides**
- **Ratio.** Play puts the output on parallel lines against the crank, and the slope of the line that frames lie closest to is the ratio. On 256 motions without a clutch the error was 0.79 times the stated one (rms), 2.5 times at worst, and play threw a plain slope off by 7% of the play at the median and 23% at p95, not the 1.5 times the brief feared. Behind a clutch the output runs on: a plain slope is 4.8% high at the median and 15% at p95. The slowest speed that keeps coming back is the true one. Its error came out 1.7 times too small on 43 clutches, so it's now that much wider, which was fitted on the same motions.
- **Clips are multiplied, never averaged**, and refused when no single ratio explains both.
- **Sound.** Each tone is either heard, with most of its first 12 lines, or drowned. A line that two tones share counts once, for the lower one.
- **Length.** A machine is listed when its share of the odds is high for its layout, so rare layouts keep their true machine as often as common ones.

**Which machines it can't represent:** linkages, idlers in trains of three pairs, a clutch behind two pairs, two pairs with no tone, two planetary sets, gears of more than 80 teeth, belts that slip, and a belt beside two pairs. An idler's size can't be told from outside, so one entry with 24 teeth stands for all of them.

**Known weak spot.** Today's tracker claims half a degree and does far better. Play of about 2.5 to 8 times that claim then passes for a slanted line, and the ratio comes out wrong by many of its own errors. The true gears stay listed, but 6 nats down. Honest errors from job 03 cure it.

**Changes wanted in shared files.** Tried on a copy of `main` at `aba870c`, which passes all 33 fast tests of `test_simple.py` by itself. With these lines three of them fail. I changed none of them.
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
- The three failures in `test_simple.py`, all of them caused by the longer list:
  - `test_one_mesh_is_found_exactly[24-24]`: 24:24 is still the best answer, at 86% where the test asks for over 90%. A crown pair of 24:24, which the simple search doesn't know, takes 4%, and 8% is spread over trains that aren't among the 200 kept.
  - `test_two_stage_train_leaves_exactly_seven_that_no_one_could_tell_apart`: all seven are there and the group has 91%, but it now holds 28 trains. One is an idler of 24 teeth followed by a chain, with the same ratio and tones, and the test counts it as an eighth size.
  - `test_too_many_trains_from_clips_that_disagree_a_little_says_to_leave_one_out`: it expects a refusal. This search allows for the 6 degrees of play and lists the true 20:30, 15:30. The top answer is then 10:30, at 52%, which is wrong. The simple search says the same from the clean clip alone, at 85%: the true tones are 20 and 10, so a single tone at 10 explains every line. That is for `weigh` to settle.
