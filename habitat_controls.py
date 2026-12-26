"""Classical front width and reference wavenumber in Section S7.1."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dct, idct

VSTAR = float(max(np.roots([0.108 / 100 - 0.07 / 200, 0.07 - 0.108 * 0.88, 1.35 - 1.296])))
SSTAR = 6 * (12 + VSTAR) * (1 - VSTAR / 100)
LOCAL = np.array([0.01, 0.015])


def crossings(x, v):
    """10%, 50% and 90% positions for an increasing front."""
    positions = []
    for level in (0.1, 0.5, 0.9):
        below = v < level * VSTAR
        (i,) = np.flatnonzero(below[:-1] & ~below[1:])
        positions.append(x[i] + (x[i + 1] - x[i]) * (level * VSTAR - v[i]) / (v[i + 1] - v[i]))
    return positions


def width(n, dt):
    """Measure a classical front at two times on a reflecting interval."""
    dx = 200 / n
    x = (np.arange(n) + 0.5) * dx
    a = 0.5 * (1 + np.tanh((x - 100) / 5))
    y = np.stack([VSTAR * a, 75 + (SSTAR - 75) * a])
    rates = LOCAL[:, None] * (np.pi * np.arange(n) / 200) ** 2
    assert dt * rates.max() < 1
    values = []
    for j in range(1, round(1500 / dt) + 1):
        diff = idct(dct(y, norm="ortho") * rates, norm="ortho")
        v, s = y
        dv = 0.06 * v * (1.0 - v / 100.0) - 0.01 * s * v / (12.0 + v)
        ds = 1.35 - 0.018 * s + 0.07 * v * (1.0 - v / 200.0)
        y += dt * np.stack([dv, ds])
        y -= dt * diff
        if j in (round(1000 / dt), round(1500 / dt)):
            x10, x50, x90 = crossings(x, y[0])
            w = abs(x90 - x10)
            values.append(
                dict(n=n, dt=dt, t=j * dt, x10=x10, x50=x50, x90=x90, width=w, k=np.log(9) / w)
            )
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/controls"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--settings", action="store_true", help="List the settings (default)")
    mode.add_argument("--run", action="store_true", help="Compute the reference wavenumber")
    args = parser.parse_args()
    n, dt = 512, 0.05
    if not args.run:
        print(f"No prevailing wind, L=200, N={n}, dt={dt}, samples at t=1000 and 1500")
        return
    table = pd.DataFrame(width(n, dt))
    k_ref = table["k"].mean()
    args.out.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.out / "widths.csv", index=False)
    print(table.to_string(index=False))
    print(f"Reference wavenumber: {k_ref:.7f} (Section S7.1, rounded to {k_ref:.4f})")


if __name__ == "__main__":
    main()
