import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, rankdata


N_SERIES = 200
N_CHAINS = 4
RETAINED = {"main": 24000, "pilot": 6000}
PARAMETERS = ["v0", "v1", "a", "b", "q", "j", "qj", "sd"]
COLUMNS = "id q j rhat param truth lo median hi width hit error se".split()


def scenario(id):
    q = .01 if id < 100 else .10
    j = .1 if (id // 50) % 2 == 0 else 2
    return q, j


def split_rhat(draws):
    ranks = rankdata(draws, method="average", axis=0)
    z = norm.ppf((ranks - .375) / (len(draws) + .25))
    z = z.reshape(2 * N_CHAINS, -1, 6)
    n = z.shape[1]
    within = z.var(axis=1, ddof=1).mean(0)
    return np.sqrt(1 - 1 / n + z.mean(1).var(0, ddof=1) / within)


def read_draws(path, mode):
    draws = np.fromfile(path, dtype=np.float64)
    expected = N_CHAINS * RETAINED[mode] * 6
    if draws.size != expected:
        raise ValueError(f"{path}: expected {expected} values, found {draws.size}")
    return draws.reshape(-1, 6)


def series_summary(id, draws):
    q, j = scenario(id)
    truth = np.array([1, 4.5, .95, .95, q, j, q * j, np.sqrt(j)])
    folded = abs(draws - np.median(draws, axis=0))
    rhat = max(split_rhat(draws).max(), split_rhat(folded).max())
    a, b, prob = expit(draws[:, 2:5]).T
    jump_var = np.exp(draws[:, 5])
    values = np.array([
        np.exp(draws[:, 0]), np.exp(draws[:, 0] + np.exp(draws[:, 1])),
        a, b, prob, jump_var, prob * jump_var, np.sqrt(jump_var),
    ])
    lo, med, hi = np.quantile(values, [.025, .5, .975], axis=1)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite draws for series {id}")

    rows = []
    for k, name in enumerate(PARAMETERS):
        error = med[k] - truth[k]
        rows.append([
            id, q, j, rhat, name, truth[k], lo[k], med[k], hi[k],
            hi[k] - lo[k], int(lo[k] <= truth[k] <= hi[k]), error, error**2,
        ])
    return rows


def summarize(data):
    summary = data.groupby(["q", "j", "param"]).agg(
        N=("id", "size"),
        hits=("hit", "sum"),
        coverage=("hit", "mean"),
        mean_width=("width", "mean"),
        bias=("error", "mean"),
        rmse=("se", lambda x: np.sqrt(x.mean())),
        maxR=("rhat", "max"),
    ).reset_index()
    summary["MCSE"] = np.sqrt(summary.coverage * (1 - summary.coverage) / summary.N)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=RETAINED, nargs="?", default="main")
    parser.add_argument("ids", type=int, nargs="*")
    args = parser.parse_args()

    ids = sorted(args.ids) if args.ids else list(range(N_SERIES))
    if len(ids) != len(set(ids)) or any(i < 0 or i >= N_SERIES for i in ids):
        parser.error("Use distinct replicate IDs from 0 to 199.")

    run = Path("runs") / args.mode
    destination = run if len(ids) == N_SERIES else run / "subset"
    destination.mkdir(parents=True, exist_ok=True)

    rows = []
    for id in ids:
        draws = read_draws(run / "draws" / f"{id}.bin", args.mode)
        rows.extend(series_summary(id, draws))

    data = pd.DataFrame(rows, columns=COLUMNS)
    data.to_csv(destination / "simulation_runs.csv", index=False)
    for label, sample in [("all", data), ("screened", data[data.rhat < 1.01])]:
        summary = summarize(sample)
        summary.to_csv(destination / f"simulation_{label}.csv", index=False)
        print(label, summary[summary.param.isin(["q", "j", "qj"])].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
