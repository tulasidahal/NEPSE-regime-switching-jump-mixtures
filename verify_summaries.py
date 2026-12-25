import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from simsummary import N_SERIES, PARAMETERS, RETAINED, scenario, summarize


RESULTS = Path("results")
RUNS = Path("runs")


def check_equal(actual, expected):
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True), expected.reset_index(drop=True),
        rtol=1e-9, atol=1e-12, check_dtype=False,
    )


def verify_archive(mode):
    folder = RESULTS / mode
    data = pd.read_csv(folder / "simulation_runs.csv")
    assert len(data) == N_SERIES * len(PARAMETERS)
    for id, rows in data.groupby("id"):
        q, j = scenario(id)
        assert len(rows) == len(PARAMETERS)
        assert rows.param.tolist() == PARAMETERS
        assert (rows.q == q).all() and (rows.j == j).all()
    assert sorted(data.id.unique()) == list(range(N_SERIES))
    np.testing.assert_array_equal(
        ((data.lo <= data.truth) & (data.truth <= data.hi)).astype(int),
        data.hit,
    )

    for label, sample in [("all", data), ("screened", data[data.rhat < 1.01])]:
        check_equal(summarize(sample), pd.read_csv(folder / f"simulation_{label}.csv"))
        print(f"{mode}: archived {label} summary matches.")
    return data


def verify_reruns(mode, archive):
    checked = 0
    for folder in [RUNS / mode, RUNS / mode / "subset"]:
        path = folder / "simulation_runs.csv"
        if not path.exists():
            continue
        actual = pd.read_csv(path)
        ids = sorted(actual.id.unique())
        if folder.name != "subset":
            assert ids == list(range(N_SERIES))
        expected = archive[archive.id.isin(ids)]
        check_equal(actual, expected)
        for label, sample in [("all", actual), ("screened", actual[actual.rhat < 1.01])]:
            check_equal(summarize(sample), pd.read_csv(folder / f"simulation_{label}.csv"))
        print(f"{folder}: {len(ids)} series match the archive.")
        checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerun", action="store_true", help="Also compare regenerated CSV files.")
    args = parser.parse_args()
    checked = 0
    for mode in RETAINED:
        archive = verify_archive(mode)
        if args.rerun:
            checked += verify_reruns(mode, archive)

    grid = RUNS / "quadrature" / "grid.csv"
    if args.rerun and grid.exists():
        check_equal(pd.read_csv(grid), pd.read_csv(RESULTS / "grid.csv"))
        print("Quadrature: regenerated grid matches the archive.")
        checked += 1

    if args.rerun and not checked:
        raise FileNotFoundError("No regenerated CSV files. Run an experiment first.")


if __name__ == "__main__":
    main()
