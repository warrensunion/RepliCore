# 05 Search

DRAFT. To carry on, start at "Where this stopped" at the end: it lists what is measured, what isn't and the next steps. The held-out seeds 5100 to 5999 haven't been read.

Every number here is synthetic. Commands need `PYTHONPATH=src`. Made-up cases are job 01's machines turned by a hand, with honest tracker noise, job 02's sound and the real listening stage (`benchmarks/search.py`).

**What works.** `innards.search.candidates(evidence, layouts=MESHES)` lists one to three pairs in a row (external, internal, crown both ways round, worm, chain, idler), planetary sets in all six seats alone or beside a pair, one-way clutches behind a pair or a set, and belts or friction wheels alone or beside a pair. In service it lists only meshes, until job 08 can build the rest. `python benchmarks/search.py score --seed 0 --count 70`:

At `0a1387a`. Settings were chosen on seeds 0 to 69; seeds 100 to 169 were looked at too, so neither block is held out. "Tone lost" runs seeds 100 to 134 once for each mesh tone, with that tone taken out of the sound.

| Made-up machines (synthetic) | Target | True tooth counts listed, seeds 0-69 | Seeds 100-169 | One tone lost | List, median and p95 | Same, tone lost |
|---|---|---|---|---|---|---|
| One mesh | 99% | 76 of 76 | 73 of 73 | 36 of 36 | 7,081 and 20,020 | 2,759 and 14,490 |
| Two meshes | 99% | 70 of 70 | 69 of 70 | 65 of 70 (93%) | 7,240 and 19,570 | 10,740 and 20,010 |
| Three meshes | 95% | **16 of 21 (76%)** | **16 of 27 (59%)** | 19 of 39 (49%) | 8,817 and 20,080 | 12,310 and 20,060 |
| Planetary, all layouts | 99% | **23 of 24 (96%)** | 23 of 23 | 21 of 22 (95%) | 8,550 and 20,100 | 18,590 and 20,200 |
| With an idler | none | 18 of 20 | 13 of 15 | 19 of 24 (79%) | 7,411 and 18,960 | 9,720 and 20,000 |
| Same, idler's size right too | none | 0 of 20 | 1 of 15 | 2 of 24 | | |
| With a clutch, all layouts | none | 40 of 40 | 44 of 44 | 21 of 21 | 12,310 and 20,140 | 20,130 and 20,170 |
| With a belt, all layouts | none | 7 of 29 | 4 of 28 | 6 of 25 | 11,580 and 20,150 | 11,870 and 20,190 |

- For three meshes, the kinds of all three pairs are right too in 1 of 21, 4 of 27 and 4 of 39.
- Counting a machine with the same ratio and tones as found, idlers reach 19 of 20 and 15 of 15, belts 11 of 29 and 9 of 28.

| Seeds 100-169, layouts in service (synthetic) | In the top group | CPU s, median and p95: search | Odds | Both |
|---|---|---|---|---|
| One mesh | 90% | 0.42 and 0.56 | 0.36 and 0.88 | 0.75 and 1.37 |
| Two meshes | 61% | 0.37 and 0.67 | 0.48 and 1.21 | 0.84 and 1.71 |
| Three meshes | 7% | 0.39 and 0.68 | 0.48 and 1.58 | 0.81 and 2.24 |
| With an idler | 60% | 0.41 and 0.57 | 0.39 and 1.07 | 0.81 and 1.46 |

**Limits.** With all layouts searched, the slowest case took 5.2 s of CPU (target 10 s) and 247 MB (target 1 GB). The project's speed target (0.5 s, and 1.3 s at p95) isn't met.

**The target for three meshes can't be met with today's listener.** In 26 of the 48 such trains in seeds 0 to 169, at least one gear doesn't stand out in the sound at all, and then thousands of other trains explain the clip as well. Where all three are heard, 21 of 22 are listed (95%). With one unheard it's 11 of 15, and with two 2 of 11. A longer list doesn't help: a cutoff five times lower adds one train. (These counts are from `ba59cf1`, with 8 to 80 teeth.) For one mesh no tone is unheard, for two meshes 8% of them are, and for three 24%. The one missed two-mesh train (seed 104) and the one missed planetary set (seed 13) also have unheard gears.

**Smaller and larger wheels** (`wheels --seed 0 --count 28`, at `0a1387a`): one or two outside pairs of job 01, 56 machines a row. In the lower two groups one wheel was swapped for one of that size.

| One wheel has | Searched | Listed | In the top group | Wrong but 90% sure | List, median and p95 | CPU s with odds, median and p95 |
|---|---|---|---|---|---|---|
| 8 to 80 teeth | 8 to 80 | 56 | 49 | 1 | 5,196 and 19,980 | 0.64 and 1.58 |
| | **5 to 80** | 56 | 47 | 2 | 6,156 and 20,040 | 0.70 and 1.50 |
| | 8 to 120 | 56 | 46 | 2 | 7,576 and 20,070 | 1.15 and 2.39 |
| 5 to 7 | 8 to 80 | 0 | 1 | 5 | 13,350 and 20,010 | 1.13 and 2.38 |
| | **5 to 80** | 55 | 27 | 5 | 14,520 and 20,070 | 1.25 and 2.53 |
| 81 to 120 | 8 to 80 | 0 | 2 | 2 | 10,760 and 20,070 | 1.29 and 3.14 |
| | 8 to 120 | 55 | 39 | 2 | 5,978 and 20,020 | 1.20 and 2.71 |

- **5 to 7 is in service.** Of the 56 machines inside 8 to 80 it costs 2 the top spot and wins none, for about 10% more time.
- **81 to 120 is off, and the lead's choice.** It costs 3 of 56 the top spot, and an ordinary machine takes 1.8 times as long. To switch it on, make `most` 120 in `Space` (`search/prior.py`).

**How it decides**
- **Ratio.** Play puts the output on parallel lines against the crank, and the slope of the line that frames lie closest to is the ratio. On 476 motions without a clutch the error was 0.86 times the stated one (rms). One of them took the wrong line and was 9.6 times off, so the fit is trusted 98%. Play threw a plain slope off by 7% of the play at the median and 23% at p95, not the 1.5 times the brief feared. Behind a clutch the output runs on: a plain slope is 4.8% high at the median and 15% at p95. The slowest speed that keeps coming back is the true one. Its error came out 1.7 times too small on 43 clutches, so it's now that much wider, which was fitted on the same motions. On 40 clutches it's off by 0.13% at the median and 0.62% at worst. The helper's method from `1300806`, on the same tracks, gives 0.16% and 2.27%.
- **Clips are multiplied, never averaged**, and refused when no single ratio explains both.
- **Sound.** A tone is heard in most of its first 12 lines, or drowns altogether, or drowns from some overtone up. A line that two tones share counts once, for the lower one. Each clip is judged against the faster of the two visible shafts, whose spectrum holds more lines, unless the ratio is too loose to place them.
- **Wheels.** 5 to 80 teeth. `Space(least=..., most=...)` sets both ends.
- **Prior.** Checked against the helper's separate count by hand: one and two pairs agree in all six windows.
- **Length.** A machine is listed when its share of the odds is high for its layout, so rare layouts keep their true machine as often as common ones. A list goes on until at most 5% of the odds are left out, not the design's 1%, because even a clean clip leaves 1 to 3% on trains of three pairs.

**Which machines it can't represent:** linkages, idlers in trains of three pairs, a clutch behind two pairs, two pairs with no tone, two planetary sets, gears of more than 80 teeth unless asked for, belts that slip, and a belt beside two pairs. An idler's size can't be told from outside, so one entry with 24 teeth stands for all of them.

**Known weak spot.** Today's tracker claims half a degree and does far better. Play of about 2.5 to 8 times that claim then passes for a slanted line, and the ratio comes out wrong by many of its own errors. The true gears stay listed, but 6 nats down. Honest errors from job 03 cure it.

**Changes wanted in shared files.** Tried on a copy of `main` at `1dca705`, which passes all 33 fast tests of `test_simple.py` by itself. With these lines three of them fail. I changed none of them.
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
  - `test_one_mesh_is_found_exactly[24-24]`: 24:24 is still the best answer, at 85% where the test asks for over 90%. A crown pair of 24:24, which the simple search doesn't know, takes 4%, and 9% is spread over trains that aren't among the 200 kept.
  - `test_two_stage_train_leaves_exactly_seven_that_no_one_could_tell_apart`: all seven are there and the group has 93%, but it now holds 32 trains. One is an idler of 24 teeth followed by a chain, with the same ratio and tones, and the test counts it as an eighth size.
  - `test_too_many_trains_from_clips_that_disagree_a_little_says_to_leave_one_out`: it expects a refusal. This search allows for the 6 degrees of play and lists the true 20:30, 15:30. The top answer is then 10:30, at 53%, which is wrong. The simple search says the same from the clean clip alone, at 85%: the true tones are 20 and 10, so a single tone at 10 explains every line. That is for `weigh` to settle.

**For job 06.** On clip 325 of `score.py`, `weigh` gives 99.5% to a one-start worm (1:8, then 80:20) over the true 20:40, which is second on the list. A worm like that has a tone at every whole turn of the crank and takes credit for the noise any shaft makes there. The simple search never lists worms.

## Where this stopped

All code is committed and all 107 search tests pass at `0a1387a`. Nothing is running. The printouts are in `data/work/results/C-<name>.txt`. The full `pytest -m "not slow"` hasn't been run on it.

Whole clips through the real tracking and listening, at `0a1387a` (synthetic):
- `whole --seed 300 --count 30`, clips of `score.py`: the truth is listed in 30 of 30 for both searches. In the top group: simple 29, **this one 24**, this one with the benchmark's own prior 29. An earlier version, before `ba59cf1`, got 27. Lost clips: 305 (60:12, 52% sure), 307 (54:13, 55:65), 318 (78:25, sure and wrong), 322 (48:12, 51%), 325 (20:40, sure and wrong), and one more pair that the simple search loses too. **Why it fell from 27:** with 5 to 7 teeth allowed, worms got wheels of 5 teeth, which nobody makes. A worm with one thread has a tone at every whole turn of the crank and claims whatever noise is there. A worm's wheel now needs at least 10 teeth, the lowest in [table 15-10 of Shigley](https://www.philadelphia.edu.jo/academics/mgogazeh/uploads/DESIGN2%20CH15.pdf#page=83). 305, 318, 322 and 325 then come back right, and 307 doesn't. No other limit was tried.
- `whole --made --seed 0 --count 10`, job 01's machines: today's tracker loses the output in 11 of the 30 clips. Over all 30, the true machine is in the top group in 7 with the simple search, 9 with this one and 9 with the plain prior.

The numbers on this page are from before that limit. Left to do: repeat all six runs, film 30 fresh clips (`whole --seed 330 --count 30`), because the limit was found on 300 to 329, cut this page to one, run `test_pipeline.py` and `test_score.py` on a copy of `main` with the lines above, run the full fast tests, commit, and report for review. The speed target (0.5 s typical, 1.3 s at p95) isn't met. With the `weigh.py` lines above, `weigh` took 0.09 to 0.69 s on eight cases, and the search 0.36 to 0.59 s. `0a1387a` has since taken about a fifth off the search.

Scripts and raw results from the session are in `data/work/` (not in git). They have the old folder's path written into them.
