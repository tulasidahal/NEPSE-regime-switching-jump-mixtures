# NEPSE regime-switching jump mixtures

Reproduction code for the numerical information checks and the fixed-truth Bayesian Monte Carlo experiment in *Weak identification and tail-risk calibration in Bayesian regime-switching jump mixtures: Evidence from the Nepal Stock Exchange*.

Tulasi Dahal and Kishor Basyal, Volcus Soft, Bhaktapur, Nepal.

The repository covers Section 6.2 and Appendix A of the manuscript. It uses simulated observations and a fixed, rounded proposal factor from the original empirical fit. The Gaussian recovery experiment in Section 6.1 and the empirical NEPSE fits are outside this package.

## Setup

Tested with Python 3.12.16, GCC 14.2.0 (C++17 and OpenMP), NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0 on Linux.

From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

g++ -O3 -std=c++17 -fopenmp -fno-math-errno simulation.cpp -o simulate
```

## Reproduce the results

First, check the supplied results and rerun the numerical integration.

```sh
sha256sum -c SHA256SUMS.txt
python verify_summaries.py
python quadrature.py
```

Run the final Monte Carlo experiment and summarize the retained draws.

```sh
OMP_NUM_THREADS=7 ./simulate main
python simsummary.py main
python verify_summaries.py --rerun
```

To reproduce the preliminary experiment:

```sh
OMP_NUM_THREADS=7 ./simulate pilot
python simsummary.py pilot
python verify_summaries.py --rerun
```

The full simulations are computationally intensive. Allow at least 1.2 GB for the temporary binary draws when retaining both runs. Use the thread count appropriate for your machine. Different C++ libraries can generate different random-number streams from the same seed.

### Quick check

The four replicate IDs below select one series from each parameter setting. Subset summaries are written to a separate folder.

```sh
OMP_NUM_THREADS=4 ./simulate main 0 50 100 150
python simsummary.py main 0 50 100 150
python verify_summaries.py --rerun
```

Use the same commands with `pilot` to check the shorter runs.

## Experiment settings

Each cell uses 50 independently generated series of 1,125 observations. The zero-mean generating model has state variances 1 and 4.5, transition probabilities 0.95 and 0.95, and a stationary starting distribution.

| Replicate IDs | Jump probability (q) | Jump variance (j) |
| --- | ---: | ---: |
| 0–49 | 0.01 | 0.1 |
| 50–99 | 0.01 | 2.0 |
| 100–149 | 0.10 | 0.1 |
| 150–199 | 0.10 | 2.0 |

| Run | Chains | Iterations per chain | Burn-in | Retained draws per series |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 4 | 8,000 | 2,000 | 24,000 |
| Main | 4 | 32,000 | 8,000 | 96,000 |

For replicate ID `i`, the data seed is `20261225 + 10*i`; the four chain seeds add 1 through 4. Both runs use the same series, starting points, priors and proposal factor. Pilot and main estimates must remain separate. The rounded proposal matrix is fixed across all four cells.

The conditional Fisher information is integrated over a symmetric interval extending to 14 times the wider component's standard deviation on either side of zero. The grid contains 60 combinations of baseline variance, jump probability and jump variance.

## Files and outputs

| File or folder | Contents |
| --- | --- |
| `simulation.cpp` | Data generation, posterior calculation and Metropolis sampling |
| `quadrature.py` | Numerical information integrals and theoretical bound checks |
| `simsummary.py` | Parameter intervals, split R-hat and coverage summaries |
| `verify_summaries.py` | Checks archived results and compares any regenerated summaries |
| `results/grid.csv` | Original numerical integration results |
| `results/main/` | Original full-chain Monte Carlo results |
| `results/pilot/` | Original preliminary run results |
| `runs/` | Generated draws and summaries (ignored by Git) |

The archived CSV files are unchanged from the analysis used in the manuscript. Experiments write to `runs/`, leaving `results/` intact.

Within each Monte Carlo results folder:

- `simulation_runs.csv` contains one row per replicate and parameter. The columns `lo`, `median` and `hi` are the empirical 2.5%, 50% and 97.5% quantiles. A hit includes either endpoint, `error` is the posterior median minus the truth, and `se` is squared error. The parameter `sd` denotes the jump standard deviation.
- `simulation_all.csv` summarizes all replicates by generating cell and parameter. `simulation_screened.csv` retains fits with maximum rank-normalized folded or unfolded split R-hat below 1.01 across the six unconstrained coordinates. Both give counts, coverage, interval widths, bias, RMSE and plug-in binomial Monte Carlo standard errors. An observed coverage of 50/50 has a zero plug-in MCSE but still has finite-sample uncertainty.

Each temporary draw file stores four consecutive chains using native double-precision values in the order of the six unconstrained coordinates defined in the manuscript.

In `grid.csv`, `minimum` denotes the smallest information-matrix eigenvalue. `bound_qq` is blank when the jump variance is at least the baseline variance.

## Provenance and use

The source was reorganized for reproducibility after manuscript preparation. The seeds, proposal settings, formulas and archived results remain the same. The manuscript's AI-use declaration describes the assistance used in the analysis and code preparation.

No proprietary daily returns, transaction records or empirical posterior draws are distributed here. The rounded proposal factor is included so that the simulation can run without the data. The authors should confirm the terms for its redistribution and the software license before publishing. This archive does not grant a software license.

Cite the associated manuscript and the software release when available. Author information for repository citation is in `CITATION.cff`.
