# 05 Search

**Where this stopped:** finished. The code was reviewed, fixed and frozen at `4e5542e`, and seeds 5100 to 5224 were read once from a copy of that commit. Nothing was changed because of them, and they can't be held out again. Seeds 5225 to 5999 are still unread. All 674 fast tests pass. What's left is for others: the lines for shared files at the end, `weigh` (job 06), and gears that can't be heard (job 04).

## Held-out result

`score --seed 5100 --count 125`: 500 made-up machines, all synthetic.

| Held out, synthetic | Target | True tooth counts listed | In the top group | List, median and p95 | CPU s with odds, median and p95 |
|---|---|---|---|---|---|
| One mesh | 99% | 134 of 134 | 97% | 5,192 and 20,010 | 0.77 and 1.92 |
| Two meshes | 99% | 125 of 125 | 62% | 7,180 and 20,060 | 0.80 and 1.48 |
| Three meshes | 95% | **20 of 33 (61%)** | 9% | 11,150 and 17,790 | 1.06 and 1.95 |
| Planetary, all layouts | 99% | **50 of 51 (98%)** | not weighed | 8,377 and 20,170 | not weighed |
| With an idler | none | 30 of 34 (1 with its size) | 62% | 9,603 and 19,930 | 0.93 and 2.11 |
| With a clutch, all layouts | none | 65 of 65 | not weighed | 12,220 and 20,250 | not weighed |
| With a belt, all layouts | none | 17 of 58 | not weighed | 14,510 and 20,270 | not weighed |

- **Met:** one and two meshes, and 10 s a case (the slowest took 5.3 s of CPU, all layouts).
- **Missed:** three meshes, planetary sets by one machine (seed 5195), and the speed target. One and two meshes together take 0.78 s at the median and 1.78 s at p95, against 0.5 and 1.3.
- All three kinds are right too in 1 of the 33 trains of three meshes. No case was refused or came out empty.

## Seeds used while building

The tables below are from `73bd3e2`. The fixes since then only add warnings, and lists for outputs that hardly turn.

Every number here is synthetic. Commands are `PYTHONPATH=src python benchmarks/search.py ...`, and take the heavy-job lock themselves.

**What works.** `replicore.search.candidates(evidence)` lists one to three pairs in a row (external, internal, crown both ways round, worm, chain, idler), with odds that add up to 1 over everything it could have listed. `layouts=LISTS` adds planetary sets in all six seats, one-way clutches, belts and friction wheels. `tests/test_search.py` checks the odds against a count by brute force.

### Is the true machine on the list?

`score --seed 0 --count 70`, `score --seed 100 --count 70`, and `score --seed 100 --count 35 --lose`, which runs each case once per gear pair with that pair's tone taken out. These are job 01's machines turned by a hand, with honest tracker noise, job 02's sound and the real listener. Settings were chosen on seeds 0 to 69, and 100 to 169 were looked at too, so neither is held out.

| Synthetic | Target | Seeds 0-69 | Seeds 100-169 | One tone lost | List, median and p95 | Same, tone lost |
|---|---|---|---|---|---|---|
| One mesh | 99% | 76 of 76 | 73 of 73 | 36 of 36 | 7,034 and 20,010 | 2,734 and 15,150 |
| Two meshes | 99% | 70 of 70 | 69 of 70 | 65 of 70 (93%) | 7,248 and 19,470 | 10,510 and 20,010 |
| Three meshes | 95% | **16 of 21 (76%)** | **16 of 27 (59%)** | 19 of 39 (49%) | 8,814 and 20,080 | 12,220 and 20,060 |
| Planetary, all layouts | 99% | **23 of 24 (96%)** | 23 of 23 | 21 of 22 (95%) | 8,542 and 20,100 | 18,550 and 20,200 |
| With an idler | none | 18 of 20 | 13 of 15 | 19 of 24 (79%) | 7,339 and 18,520 | 9,720 and 20,000 |
| Same, idler's size right too | none | 0 of 20 | 1 of 15 | 2 of 24 | | |
| With a clutch, all layouts | none | 40 of 40 | 44 of 44 | 21 of 21 | 12,280 and 20,140 | 20,130 and 20,170 |
| With a belt, all layouts | none | 7 of 29 | 4 of 28 | 6 of 25 | 11,460 and 20,140 | 11,660 and 20,190 |

- **Three meshes can't reach 95% with today's listener.** In 26 of these 48 trains at least one gear doesn't stand out in the sound, and thousands of other trains then explain the clip as well. With all three heard, 21 of 22 are listed (95%). With one unheard it's 9 of 15, with two 2 of 11. A cutoff five times lower added one train.
- "Listed" means the right tooth counts. For three meshes, all three kinds are right too in only 5 of 48, because the kind can't be told from outside.
- The missed planetary set (seed 13) and two-mesh train (104) have unheard gears too.
- Counting a machine with the same ratio and tones as found, idlers reach 34 of 35 and belts 20 of 57.

## Whole clips, next to the simple search

Filmed, tracked and heard by the stages in service. "Plain prior" is this list under the benchmark's own prior, which has only one or two outside pairs.

| True machine in the top group (synthetic) | Simple | This search | This, plain prior |
|---|---|---|---|
| `whole --seed 300 --count 30`, clips of `score.py` | 29 | 28 | 29 |
| `whole --seed 330 --count 30`, never looked at before | 28 | 26 | 28 |
| `whole --made --seed 0 --count 10`, 30 of job 01's machines | 7 | 9 | 9 |

Both searches list the truth on all 60 of `score.py`'s clips. On job 01's, today's tracker loses the output in 11 of 30.

**For job 06.** The losses come from the rhythm a shaft has once a turn, which `weigh` takes for teeth. In 345 and 353 the winner is a worm with one thread, whose tone sits on the crank's own speed. In 307 the winners have a tone at 54/13, the speed of the true hidden shaft. In 342, which has no worm, 5 teeth on the crank sit on five times the crank's speed, again the true hidden shaft's.

**The search leans the same way, a little.** On these 60 clips `sound.py` gives a tone at a shaft's own speed 0.2 to 1.2 nats at the median, and up to 4 at the upper quartile. True gears get 8. The true machine was still listed every time. I found no fix without a number fitted to clips, so there is none.

**What the filmed clips changed.** Before `73bd3e2`, this search got 24 on seeds 300 to 329, because worms could turn wheels of 5 teeth. They now need 10, the lowest in [table 15-10 of Shigley](https://www.philadelphia.edu.jo/academics/mgogazeh/uploads/DESIGN2%20CH15.pdf#page=83). No other value was tried.

## Smaller and larger wheels

`wheels --seed 0 --count 28`: 56 machines a row, one or two outside pairs. `Space(least=..., most=...)` sets the range.

| One wheel has (synthetic) | Searched | Listed | Top group | Wrong but 90% sure | List, median and p95 | CPU s with odds, median and p95 |
|---|---|---|---|---|---|---|
| 8 to 80 teeth | 8 to 80 | 56 | 49 | 2 | 5,096 and 19,670 | 0.60 and 1.36 |
| | **5 to 80** | 56 | 48 | 2 | 6,100 and 20,040 | 0.66 and 1.36 |
| | 8 to 120 | 56 | 46 | 3 | 7,570 and 20,070 | 1.02 and 2.11 |
| 5 to 7 | 8 to 80 | 0 | 2 | 5 | 13,220 and 20,010 | 0.98 and 1.92 |
| | **5 to 80** | 55 | 31 | 3 | 14,270 and 20,060 | 1.23 and 2.08 |
| 81 to 120 | 8 to 80 | 0 | 2 | 2 | 10,760 and 20,070 | 1.21 and 2.95 |
| | 8 to 120 | 55 | 39 | 2 | 5,944 and 20,020 | 1.04 and 2.68 |

- **5 to 7 is in service.** It takes the top spot from 1 of 56 ordinary machines and costs 10% more time.
- **81 to 120 is off, by the lead's decision.** It takes the top spot from 3 of 56 and costs 70% more time. To switch it on, set `most` to 120 in `Space` (`search/prior.py`).

## Speed and memory

The slowest case with all layouts took 5.2 s of CPU (target 10), and memory peaked at 247 MB (target 1 GB). **The 0.5 s target for a typical clip isn't met:** with one or two meshes, search and odds take 0.55 to 0.66 s at the median and 0.95 to 1.20 s at p95 (target 1.3). **Nor is p95 everywhere:** two meshes alone take 1.70 s on seeds 0 to 69, and with a tone lost, one and two meshes together take 0.93 and 2.36 s. With the laptop busier, the first figures were 0.8 s and up to 1.9 s. About half of it is `weigh`.

## What it can't do

- **Not represented:** linkages, idlers in trains of three pairs, a clutch behind two pairs, two pairs with no tone, two planetary sets, belts that slip, a belt beside two pairs, and gears of more than 80 teeth unless asked for. An idler's size can't be told from outside, so one entry of 24 teeth stands for all.
- **Clutches, until job 08 is done.** The layouts in service have none, so a clutch gives a wrong ratio, and warnings that blame something else. Seeds 2, 4 and 5 read -1.93, -4.57 and -1.05 for -1.67, -4.37 and -1.00.
- **Warnings.** Every list that trains of three pairs could belong to says that a true one is often missing, and how much of the odds they hold. That covers all 50 misses above, but also all 171 listed cases I ran, so it's a standing caution and not a sign of trouble. Clips that agree only because play misled one of them are named, with each one's ratio.
- **Ratio.** On 476 motions without a clutch the error was 0.86 times the stated one (rms), but one fit was 9.6 times off. On 40 clutches it's off by 0.13% at the median and 0.62% at worst. The helper's method (`1300806`) gives 0.16% and 2.27% there. Its count by hand agrees with these priors in all six windows.
- **Today's tracker** claims an error of half a degree and does far better. Play of 2.5 to 8 times the claim can then pass for a slanted line. The true gears stay listed, but lower. Honest errors from job 03 cure it.
- **Left out of a list:** up to 5% of the odds, not the design's 1%, because even a clean clip leaves 1 to 3% on trains of three pairs.
- **Tried, didn't help:** grading lines by loudness, averaging both shafts' spectra, a wider ratio error near a rival line, longer lists, and `LOOSE` at 0.5% or 5% instead of 2%.
- **Not tested:** real clips.

## Changes wanted in shared files

Tried on a copy of `main` at `1dca705`: `test_simple.py`, `test_pipeline.py` and `test_score.py` give 200 passes and 3 failures, slow test included. Without the changes, `test_simple.py` passes.
- `stages.py`: `from .search import candidates` in place of `from .simple.search import candidates`.
- `simple/weigh.py`: import `from ..search import ratio_odds` in place of `combined_ratio`, then
  ```python
  odds = ratio_odds(evidence)                       # was: ratio, sigma = combined_ratio(evidence)
  sound = LineScore(spectra, odds.best)
  speeds = c.mechanism.speeds()                     # once per candidate, not twice
  speed, output = {name: abs(v) for name, v in speeds.items()}, speeds["output"]
  fit = odds(output)                                # when log_tracks is None
  left = getattr(candidates, "left_out", 0.0)       # in place of p /= p.sum()
  p /= p.sum() + (p[:-1].sum() * left / (1 - left) if left < 1 else 0.0)  # an empty list leaves out everything
  dropped = max(0.0, 1.0 - float(p[-1]) - sum(h.probability for h in kept))
  return Posterior(tuple(kept), float(p[-1]), dropped, getattr(candidates, "warnings", ()))
  ```
- `posterior.py`, last field of `Posterior`: `warnings: tuple[str, ...] = ()`. In `to_json`, after `"dropped"`: `"warnings": list(self.warnings),`. In `load`, after `raw["dropped"],`: `tuple(raw.get("warnings", ())),`. An empty list, and saving and loading, both work with these.
- `pipeline.py`, after `posterior = ...`: `for warning in posterior.warnings: print(f"Note: {warning}")`.

The three failures are all in `test_simple.py`, and I changed none of the tests:
- `test_one_mesh_is_found_exactly[24-24]`: 24:24 is still best, at 85% where the test wants over 90%. A crown pair of 24:24, which the simple search doesn't know, takes 3.7%. About 7% falls beyond `KEEP = 200`, and 2.2% is left out of the list.
- `test_two_stage_train_leaves_exactly_seven_that_no_one_could_tell_apart`: all seven are there, plus an idler of 24 teeth followed by a chain, which has the same ratio and tones.
- `test_too_many_trains_from_clips_that_disagree_a_little_says_to_leave_one_out`: it expects a refusal, but this search allows for the 6 degrees of play and lists the true 20:30, 15:30. The top answer is then 10:30, at 53%, which is wrong. The simple search says the same from the clean clip alone, at 85%. Both clips read 0.33333, so the new warning about play is rightly silent: one tone at 10 explains every line, which is `weigh`'s part.
