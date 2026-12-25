import math
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec


def information(v, q, j):
    def kernel(y):
        g, h = [
            math.exp(-y * y / (2 * t)) / math.sqrt(2 * math.pi * t)
            for t in (v, v + j)
        ]
        d = np.array([h - g, q * h * ((y * y / (v + j) - 1) / (2 * (v + j)))])
        return np.outer(d, d) / (g * (1 - q) + h * q)

    # Integrate over the positive half of the symmetric interval.
    info = quad_vec(
        kernel, 0, 14 * math.sqrt(v + j), epsabs=1e-15, epsrel=1e-12
    )[0] * 2
    bound_jj = q / (2 * (v + j)**2)
    bound_qq = ((1 - (j / v)**2)**(-.5) - 1) / (1 - q) if j < v else np.nan
    if not (info[1, 1] <= bound_jj and (j >= v or info[0, 0] <= bound_qq)):
        raise ArithmeticError(f"Information bound failed at {(v, q, j)}")

    return [
        v, q, j, info[0, 0], info[1, 1], info[0, 1],
        np.linalg.eigvalsh(info)[0], bound_jj, bound_qq,
    ]


def main():
    grid = product(
        [1, 4.5],
        [.001, .01, .05, .1, .2],
        [.01, .05, .10, .5, 1., 2.],
    )
    rows = [information(v, q, j) for v, q, j in grid]
    columns = "v q j Iqq Ijj Iqj minimum bound_jj bound_qq".split()
    out = Path("runs/quadrature")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(out / "grid.csv", index=False)
    print(f"{len(rows)} grid points checked.")


if __name__ == "__main__":
    main()
