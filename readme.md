# rolling coverage

> [!NOTE]
> 24.3% saving in corollary 5 applies ONLY to limiting excess width under oracle model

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
| [real.py](experiments/replication/real.py) | rebuild the regressors, choose policies on development rows and evaluate paired streams |
| [stress.py](experiments/replication/stress.py) | replay drift, dependence, ties and curvature controls |
| [bike.py](experiments/replication/bike.py) and [aci.py](experiments/replication/aci.py) | audit Bike widths and rerun the independent ACI search |
| [plots.py](figure_generation/plots.py) | draws all 14 figures |

## main results

a reset quota allows $k$ misses per aligned block of $W$ rounds. a rolling quota allows $k$ in **every** $W$ consecutive rounds. write $a=k/W$ and let $j(q)$ be the least expected width at miss probability $q$. **excess** is optimal average width above $j(a)$. the **premium** is optimal rolling width minus optimal reset width.

the oracle knows the IID law, chooses a risk before each observation and sees the outcome immediately. widths are bounded, and full and empty sets are available. the rate results assume an interior quota fraction and a continuous convex frontier with uniform two-sided quadratic growth around a negative supporting slope.

### theorem 1 · when overlap reaches its full cost

start with no live misses and run for $T=BW$ rounds. reset excess is $\Theta(\log W/W)$. for every whole-block horizon, the optimal rolling excess satisfies

$$
\Delta_{B,W}=\Theta\left(\frac{\bar B}{W}\left[1+\log\left(1+\frac{W}{\bar B^3}\right)\right]\right),
\qquad \bar B=\min\{B,W^{1/3}\}.
$$

the lower bound covers every causal policy, even one that knows the horizon and all expiration dates. rolling excess reaches order $W^{-2/3}$ at $T\asymp W^{4/3}$. the premium has the displayed order for sufficiently large $B$, and for every $B\ge2$ on the paper's quadratic frontier.

### theorem 2 · the first boundary already costs something

the two optima coincide for one block. for every $B\ge2$ and $0<k<W$, the rolling premium is strictly positive. this only requires the oracle model and a continuous, convex, nonaffine frontier with $j(0)>\min_q j(q)$.

### theorem 3 · what each policy pays in the long run

take the long run at fixed $W,k$, then let $W$ grow. counting live misses achieves the optimal rolling rate.

| policy class | optimal excess width |
|---|---|
| aligned reset | $\Theta(\log W/W)$ |
| all causal rolling policies | $\Theta(W^{-2/3})$ |
| stationary count feedback | $\Theta(W^{-2/3})$ |
| constant request with a stop at capacity | $\Theta(W^{-1/2})$ |

### theorem 4 · the exact rolling cost

let $a\to\alpha\in(0,1)$ and suppose $j$ is twice continuously differentiable near $\alpha$, with $\lambda=-j'(\alpha)>0$, $g=j''(\alpha)>0$ and $v=\alpha(1-\alpha)$. over all causal rolling policies,

$$
W^{2/3}\big[J_{\mathrm{roll}}-j(a)\big]\longrightarrow
C_{\mathrm{roll}}=\left(\frac{9\pi^2gv^2\lambda^2}{8}\right)^{1/3}.
$$

the same limit holds from empty at any deterministic horizon with $T/W^{4/3}\to\infty$. [algorithm 2](controllers/rolling.py) respects the cap on every sequence and attains the long-run constant in polynomial time.

under the paper's frozen, atomless score and observed-width assumptions, a polynomial-time learner needs neither the law nor the horizon. including setup, its expected average width is within $o(W^{-2/3})$ of the oracle at those horizons. both choose cutoffs in the same family before seeing the current features.

### corollary 5 · the value of expiration dates

under theorem 4(a), using expiration dates saves **24.3% of excess width** in the limit compared with the best stationary count rule. the fraction is the same across admissible frontiers and interior limiting quotas.

$$
\frac{J_{\mathrm{roll}}-j(a)}{J_{\mathrm{count}}-j(a)}
\longrightarrow \frac{(9\pi^2/16)^{1/3}}{|a_1|}\approx 0.757,
$$

where $a_1$ is the largest negative zero of the Airy function. for the quadratic example at $\alpha=1/4$, the count and rolling constants are $0.829$ and $0.627$.

## which checks go with each result

| claim | numerical check | scope |
|---|---|---|
| theorem 1 | [horizon calculations](experiments/horizon.py), figures 4 and 12–14 | costs of feasible policies at fixed horizons |
| theorem 2 | [finite recursion](verification/certificates.py), table 9 | strict gaps in the computed cells |
| theorem 3 | [stationary bounds](verification/certificates.py), table 7 | count, guard and reset comparisons |
| theorem 4 and corollary 5 | [exact requests](controllers/rolling.py), [determinant checks](verification/bounds.py), figures 5–6 and table 6 | finite simulations, numerical bounds and the ratio of limiting constants |

the proofs are in the paper. the 24.3% saving concerns limiting excess width. it is not a prediction for total interval width on a dataset.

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

## rebuilding from source

`python run.py all` uses saved inputs. these slower checks write separate files under `out/rebuilt/` and compare them with [data](data/). run from the project root.

### real data

put the original UCI [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) and [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) ZIPs in `out/raw/` as `bike-uci.zip` and `wine-uci.zip`. keep them compressed.

```
python -m experiments.replication.real --download
```

`--download` lets scikit-learn fetch California Housing. for local files, omit it and use `--housing DIR` for the scikit-learn data folder and `--uci DIR` for the two ZIPs.

[datasets.py](experiments/replication/datasets.py) fits ridge regression on Housing and Wine and gradient boosting on Bike. [fitting.py](experiments/replication/fitting.py) builds policies from the design split. [matching.py](experiments/replication/matching.py) selects mixtures on tuning rows before evaluation. the pilot uses its original train, development and evaluation split. chronological and shuffled Bike share the same test rows.

the checks cover both prediction banks, 902 paired rows and 192 Bike count full-set frequencies. the JSON files record the selected mixtures. differences in numerical solvers can change a fitted policy. inspect the rebuilt CSVs if a comparison fails.

### stress tests, ACI and Bike

```
python -m experiments.replication.stress
python -m experiments.replication.aci
python -m experiments.replication.bike --workers 2
```

- **stress** regenerates 48 paired streams for each of eight score laws. it checks all 1,872 rows, including conditional-risk bias, full-set frequency and peak misses.
- **ACI** searches 169 coarse and 25 local settings per window. seeds 5 and 6 are for tuning. seed label 0 marks the separate evaluation generator. the check compares with the [archived refit](data/aci_refit.csv). the [printed table](data/aci.csv) came from a different run whose full tuning traces are unavailable. at W = 65,536 the refit gives 0.71659 versus 0.71845 printed. `run.py tune` is a shorter exploratory search.
- **Bike** requires C++17 and about 4 GB of free disk space for temporary files. the [integration](simulation/bike.cpp) uses actual requests on blocks 3–66 for 24 streams. the two learner starts share the same post-setup path, so the reference rows reuse that path. the learner loses by 0.06444 rentals per interval, against 0.06413 expected. all four plotted contributions agree to three decimals. individual request bins differ. `bike/bin-differences.csv` records the discrepancy and `bike/edges.csv` counts nearby requests. rounding is a possible explanation.

## scope

the earlier spacing variants, issued-only pilot, original timing records and some historical precision checks remain saved inputs. the figures use a new layout. reruns with different draws or hardware can differ. the short sweep uses the original small budget. pass 1600 groups for narrower intervals.

the 64-group records supersede smaller batches at the largest windows. group length follows the jobs and the paper, even where a saved summary marked it as one.

the bike full-set percentages in section 7 and F.4 resemble averages over all eight window/horizon cells. `full` separates that average from W = 80 and the specific table 3 horizon.

the inputs include frozen normalized predictions and absolute residuals. [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) comes from StatLib. we could not verify a separate dataset license. UCI lists [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) and [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). we used hourly rentals capped at 1,000 and white wine scores. no raw feature tables are included.
