# rolling coverage

a miss uses one credit for W rounds. this code compares that rule with replenishing all credits at a block boundary. for the exact controller, call `next` for its first risk, then `send(0)` for a hit or `send(1)` for a miss.

## where to look

| file | what it does |
|---|---|
| [run.py](run.py) | routes each figure, table and check to the right file |
| [rolling.py](controllers/rolling.py) | computes exact requests for algorithm 2 |
| [count.py](controllers/count.py) | solves the count rule and constant guard |
| [learner.py](controllers/learner.py) | estimates the reserve and handles the switch after setup |
| [sim.c](simulation/sim.c) | runs the large windows |
| [certificates.py](verification/certificates.py) and [bounds.py](verification/bounds.py) | check the numerical certificates and determinant bounds |
| [deploy.py](experiments/deploy.py) and [empirical.py](experiments/empirical.py) | replay policies and summarize paired results from [data](data/) |
| [plots.py](figure_generation/plots.py) | draws all 14 figures |

## running it

use python 3.11+ and a C11 compiler on macOS or Linux.

```
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python test.py
python run.py all
```

`all` writes pngs and csvs to `out/` in about 20 seconds after font setup. for one result use `python run.py fig5` or `python run.py table13`. numbers follow the printed paper. each entry below is a separate argument to `python run.py`.

| result | arguments | approximate time | inputs |
|---|---|---|---|
| examples and paths | `fig1` `fig2` `fig3` | 2 s each | diagrams, saved traces, computed invariant law |
| horizons | `fig4` `fig12` `fig13` `fig14` `table13` | 1–3 s | saved band costs and simulations, computed bridges and envelope |
| saving | `fig5` `fig6` | 2 s | saved means, 768 large-window groups, fitted costs |
| paired widths and bike | `fig7` `fig8` | 2 s | saved streams and request bands, recomputed curve and intervals |
| stationary and finite costs | `fig9` `fig10` `fig11` | 2 s | exact witness checks and dynamic programming |
| notation | `table1` | — | no numerical result |
| empirical comparisons | `table2` `table3` `table4` `table6` | 1 s | recomputed from saved streams |
| fit | `table5` | 1 s | fresh order statistics with fixed seed |
| certificates | `table7` `table8` `table9` `table10` | 1–2 s | exact checks, saved determinant enclosures for 10 |
| timing and tuned ACI | `table11` `table12` | 1 s | saved timings and printed settings, means and errors |
| text and appendix checks | `numbers` `verify` | 10–30 s | recompute counts, contrasts, examples, rank and request checks |

## longer runs

- `bounds` checks all eight determinant bounds from integers. `bands` reruns all 30 band cells. `short` simulates the six finite cells. allow several minutes. the last cell combines two batch errors. the pooled error is also printed.
- `sim 0 256 400` runs 400 groups. use curve 0–3, W, optional group count and first index. `data/sim.csv` gives the full sizes. `bench 256`, `paths`, `sweep 1600`, `full`, `aci` and `tune 256` check timings, paths, rounding, full sets and ACI. larger runs can take hours.
- `deploy bike 0 18` replays all four policies for stream 0. use quadratic (0–63), housing or bike (0–23), and 18 or 66 blocks. `data/learn.csv` holds both horizons. `value` is adjusted excess for quadratic and normalized width otherwise.

## scope

the figures reproduce the comparisons in a new layout. the earlier fit and stress experiments, policy selection, issued-only pilot and full bike integration are saved results. model training, historical precision and dense-band checks, and original small-run, timing and ACI tuning traces are absent. reruns with different draws or hardware can differ. the short sweep uses the original small budget. pass 1600 groups for narrower intervals.

the 64-group records supersede smaller batches at the largest windows. group length follows the jobs and the paper, even where a saved summary marked it as one.

the bike full-set percentages in section 7 and F.4 resemble averages over all eight window/horizon cells. `full` separates that average from W = 80 and the specific table 3 horizon.

the inputs include frozen normalized predictions and absolute residuals. [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) comes from StatLib. we could not verify a separate dataset license. UCI lists [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) and [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). we used hourly rentals capped at 1,000 and white wine scores. no raw feature tables are included.
