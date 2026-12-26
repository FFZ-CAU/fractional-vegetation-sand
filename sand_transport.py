"""Sand flux along a field transect (Section 2.3 and S2).

Fit the common plateau and the advection and Feller responses.
Compute station holdouts, interval gradients and survival probabilities.
The 22 digitized stations are included below."""

from __future__ import annotations

import argparse
import csv
import os
from functools import lru_cache
from io import StringIO
from pathlib import Path

# Set the thread limits before importing the numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import mpmath as mp
import numpy as np
from scipy.optimize import (
    differential_evolution,
    least_squares,
    minimize_scalar,
)
from scipy.special import exp1, gammaincc, gammaln, roots_laguerre, roots_legendre
from scipy.stats import levy_stable

# Digitized from Elbelrhiti (2005), Fig. 3.13. A and B label the two readings.
STATIONS = """index,x_m,flux_cm2_per_day,B_L_per_m,x_A_m,B_A_L_per_m,x_B_m,B_B_L_per_m
1.0,0.26013,28.377341,2.837734,0.261159,2.852105,0.259101,2.823363
2.0,0.547705,120.807778,12.080778,0.548141,12.109323,0.547268,12.052232
3.0,0.852103,234.096865,23.409687,0.852937,23.438395,0.851268,23.380978
4.0,1.212709,341.079979,34.107998,1.213149,34.106238,1.212269,34.109758
5.0,1.553919,429.188794,42.918879,1.55357,42.922636,1.554269,42.915123
6.0,1.897307,493.815021,49.381502,1.899928,49.42473,1.894686,49.338274
7.0,2.241882,551.429765,55.142977,2.242328,55.17743,2.241436,55.108523
8.0,2.700062,599.387115,59.938711,2.699521,59.916244,2.700603,59.961179
9.0,3.169127,623.023857,62.302386,3.170568,62.296672,3.167686,62.3081
10.0,3.715183,591.559586,59.155959,3.714846,59.144809,3.71552,59.167108
11.0,4.146248,599.034194,59.903419,4.146309,59.916244,4.146187,59.890595
12.0,4.626001,644.389582,64.438958,4.629232,64.434648,4.622771,64.443268
13.0,5.064785,671.884821,67.188482,5.066633,67.233855,5.062938,67.143109
14.0,5.564528,702.334942,70.233494,5.567368,70.253471,5.561688,70.213517
15.0,6.042104,694.353258,69.435326,6.044353,69.415914,6.039855,69.454738
16.0,6.502659,664.278033,66.427803,6.501546,66.418338,6.503772,66.437268
17.0,6.998641,635.349468,63.534947,6.996343,63.508927,7.000939,63.560967
18.0,7.495811,604.502477,60.450248,7.495099,60.445228,7.496522,60.455267
19.0,7.992981,625.669768,62.566977,7.993855,62.561164,7.992106,62.57279
20.0,8.444431,647.520594,64.752059,8.44709,64.743222,8.441773,64.760896
21.0,8.951893,716.159803,71.61598,8.953762,71.642054,8.950023,71.589906
22.0,9.457573,799.131281,79.913128,9.458456,79.907428,9.45669,79.918828\n"""

d = np.genfromtxt(StringIO(STATIONS), names=True, delimiter=",")


# Plateau fit and transport integrals
x = d["x_m"]
flux = d["flux_cm2_per_day"]
Q = flux / 10.0  # L per metre of width transported in 24 hours
assert len(x) == 22 and np.all(np.diff(x) > 0) and x[0] > 0
assert np.allclose(Q, d["B_L_per_m"], rtol=0.0, atol=1.0e-6)


def shape(distance, join):
    u = np.minimum(np.asarray(distance) / join, 1.0)
    return u * (2.0 - u)


def profile(distance, observed, join):
    f = shape(distance, join)
    level = (f @ observed) / (f @ f)
    error = np.mean((observed - level * f) ** 2)
    return np.sqrt(error), join, level


def fit(distance, observed):
    # Search in inverse distance, including both limiting cases.
    # For a join below the first station the fit is constant at all stations.
    # As the join tends to infinity the scaled response becomes linear.
    def error(z):
        if z <= 0:
            slope = (distance @ observed) / (distance @ distance)
            return np.sqrt(np.mean((observed - slope * distance) ** 2))
        return profile(distance, observed, 1.0 / z)[0]

    breaks = np.r_[0.0, 1.0 / distance[::-1]]
    candidates = list(breaks)
    for left, right in zip(breaks[:-1], breaks[1:]):
        result = minimize_scalar(
            error, bounds=(left, right), method="bounded", options={"xatol": 1.0e-13}
        )
        assert result.success
        candidates.append(result.x)
    z = min(candidates, key=error)
    if z == 0.0:
        raise ValueError("The profile has a linear limiting solution.")
    return profile(distance, observed, 1.0 / z)


def save_csv(name, header, values):
    with (p / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(values)


@lru_cache(maxsize=16)
def angles(n):
    z, w = roots_legendre(n)
    # Cluster nodes near pi, where the one-sided tail is generated.
    t = (z + 1) / 2
    u = np.pi * (1 - t * t)
    return u, t * w


@lru_cache(maxsize=4)
def laguerre(n):
    return roots_laguerre(n)


def clipped_expectation(logb, p):
    """Given b, evaluate E[min((b/E)**p,1)] for unit-mean exponential E."""
    v = np.ones(logb.shape)
    mask = logb < np.log(36.0)
    if not mask.any():
        return v
    t = logb[mask]
    b = np.exp(t)
    frac = p - np.floor(p)
    # In the common range p < 1 the upper incomplete gamma is regular.
    if p < 1 - 1e-7:
        v[mask] = -np.expm1(-b) + np.exp(p * t + gammaln(1 - p)) * gammaincc(1 - p, b)
        return v
    # E_p(b)=integral from 1 to infinity of exp(-b*u)*u**(-p) du.
    # Use downward shift of the incomplete gamma shape, and Gauss-Laguerre
    # for the large-b end where cancellation in the recurrence is stronger.
    tail = np.zeros(b.shape)
    lo = b < 3.5
    if lo.any():
        x = b[lo]
        if frac < 1e-7 or 1 - frac < 1e-7:
            h = exp1(np.maximum(x, 1e-305))
            start = 1.0
        else:
            h = np.exp((frac - 1) * np.maximum(t[lo], -690.0) + gammaln(1 - frac)) * gammaincc(
                1 - frac, x
            )
            start = frac
        for j in range(int(round(p - start))):
            h = (np.exp(-x) - x * h) / (start + j)
        tail[lo] = x * h
    if (~lo).any():
        z, w = laguerre(48)
        bb = b[~lo]
        tail[~lo] = np.exp(-bb) * (np.exp(-p * np.log1p(z / bb[:, None])) @ w)
    v[mask] = -np.expm1(-b) + tail
    return v


def reach(x, m, eta, n=160):
    """E[min(Z,x)], with E[exp(-s*Z)] = exp(-m*s**eta). For eta=1, m=c*T."""
    x = np.asarray(x, dtype=float)
    m = np.asarray(m, dtype=float)
    if np.any(m <= 0) or not 0 <= eta <= 1:
        raise ValueError("Require positive exposure and order in [0,1].")
    if eta == 1:
        return np.minimum(m[..., None], np.maximum(x, 0))
    if eta == 0:
        return -np.expm1(-m[..., None]) * np.maximum(x, 0)
    xp = np.maximum(x, 1.0e-200)
    u, w = angles(n)
    # Kanter representation for the Laplace convention exp(-s**eta).
    a = (
        eta * np.log(np.sin(eta * u))
        + (1 - eta) * np.log(np.sin((1 - eta) * u))
        - np.log(np.sin(u))
    )
    logb = (np.log(m)[..., None, None] - eta * np.log(xp[..., None]) + a) / (1 - eta)
    return (clipped_expectation(logb, (1 - eta) / eta) @ w) * np.maximum(x, 0)


# Advection and Feller fits
T = 1.0


def response(z, k, eta, n=512):
    z = np.atleast_1d(z)
    if eta == 1.0:
        return np.minimum(z, k * T)
    return reach(z, k * T, eta, n=n)


def prediction(z, k, eta, b, h, plateau=True, n=512):
    z = np.atleast_1d(z)
    if plateau:
        z = np.minimum(z, b)
    r = response(np.r_[z, b], k, eta, n)
    return h * (r[:-1] / r[-1])


def rmse(pred, actual):
    return np.sqrt(np.mean((pred - actual) ** 2))


def advection(X, Y, b, h):
    # Enumerate every linear segment in inverse speed for c*T < b.
    # Beyond b all matched curves coincide with h*x/b over the rise.
    points = np.r_[X, b]
    candidates = list(points / T)
    for j in range(1, len(points)):
        slope = (X[:j] @ Y[:j]) / (X[:j] @ X[:j])
        candidates.append(np.clip(h / slope, points[j - 1], points[j]) / T)
    return min(candidates, key=lambda c: rmse(prediction(X, c, 1.0, b, h), Y))


def feller(X, Y, b, h, c, seeds):
    bounds = [(-12.0, 3.0), (0.005, 0.99999)]

    def resid(v, n):
        return prediction(X, np.exp(v[0]), v[1], b, h, n=n) - Y

    # The integer-order endpoint is part of the model comparison.
    candidates = [(rmse(prediction(X, c, 1.0, b, h), Y), c, 1.0)]
    for seed in seeds:
        de = differential_evolution(
            lambda v: np.mean(resid(v, 112) ** 2),
            bounds,
            seed=seed,
            popsize=10,
            tol=5.0e-8,
            polish=False,
        )
        sol = least_squares(
            lambda v: resid(v, 512),
            de.x,
            bounds=tuple(zip(*bounds)),
            diff_step=1.0e-5,
            ftol=2.0e-13,
            gtol=1.0e-12,
            xtol=2.0e-13,
        )
        assert sol.success
        candidates.append((np.sqrt(np.mean(sol.fun**2)), np.exp(sol.x[0]), sol.x[1]))
    if len(seeds) > 1:
        assert abs(candidates[1][0] - candidates[2][0]) < 1.0e-5
    return min(candidates)[1:]


def calibrate(X, Y, seeds=(4321, 6508)):
    _, b, h = fit(X, Y)
    keep = X < b
    c = advection(X[keep], Y[keep], b, h)
    k, eta = feller(X[keep], Y[keep], b, h, c, seeds)
    return b, h, c, k, eta


def predict_both(z, pars):
    b, h, c, k, eta = pars
    return prediction(z, c, 1.0, b, h), prediction(z, k, eta, b, h)


param_header = ["join_m", "level_L_per_m", "c_m_per_day", "K_m_eta_per_day", "eta"]


def fit_sand():
    pars = calibrate(x, Q)
    b, h, _c, _k, _eta = pars
    before = x < b
    a, f = predict_both(x, pars)
    assert np.allclose(a[~before], h) and np.allclose(f[~before], h)
    save_csv("parameters.csv", param_header, [pars])
    save_csv(
        "comparison.csv",
        ["x_m", "observed_L_per_m", "advection", "Feller", "regime"],
        zip(x, Q, a, f, np.where(before, "rise", "plateau")),
    )


def holdouts():
    """Refit the plateau and both laws after withholding each station (S2.2)."""
    predictions, fits = [], []
    for i in range(x.size):
        train = np.arange(x.size) != i
        pars = calibrate(x[train], Q[train], seeds=(2901 + i,))
        a, f = predict_both(x[~train], pars)
        predictions.append([x[i], Q[i], a.item(), f.item(), int(x[i] < pars[0])])
        fits.append([i + 1, *pars])
    save_csv(
        "predictive_checks.csv",
        ["x_m", "observed", "advection", "Feller", "before_training_join"],
        predictions,
    )
    save_csv("recalibration.csv", ["omitted_station"] + param_header, fits)


def interval_statistics():
    """Check the integrated fluxes and the uncapped survival law."""
    raw = d
    last = np.genfromtxt(
        p / "comparison.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    b, h, c, K, eta = np.loadtxt(p / "parameters.csv", delimiter=",", skiprows=1)
    T = 1.0
    edges = np.r_[0.0, raw["x_m"]]
    dx = np.diff(edges)
    mid = (edges[:-1] + edges[1:]) / 2.0
    q = np.r_[0.0, raw["flux_cm2_per_day"] * T / 10.0]
    assert len(q) == 23 and np.all(dx > 0)
    assert np.array_equal(q[1:], last["observed_L_per_m"])
    assert np.array_equal(edges[1:], last["x_m"])
    rise = edges[1:] <= b
    after = edges[:-1] >= b
    cross = ~(rise | after)
    assert (sum(rise), sum(cross), sum(after)) == (10, 1, 11)
    ref = h / b

    def responses(z):
        z = np.atleast_1d(z)
        return np.minimum(z, c * T), reach(z, K * T, eta, n=512)

    r0 = np.array(responses([b]))[:, 0]
    factor = h / r0

    def curves(z):
        return factor[:, None] * np.array(responses(np.minimum(z, b)))

    qa, qf = curves(edges)
    qa[edges >= b] = h
    qf[edges >= b] = h
    assert np.allclose(qa[1:], last["advection"], rtol=0, atol=1.0e-9)
    assert np.allclose(qf[1:], last["Feller"], rtol=0, atol=1.0e-9)

    # These are empirical and model volume changes per interval length.
    g, ga, gf = np.diff(np.vstack([q, qa, qf]), axis=1) / dx
    # The next two quantities are for the original, uncapped transport laws only.
    pa, pf = np.diff(np.array(responses(edges)), axis=1) / dx
    assert np.allclose(ga[rise], factor[0] * pa[rise], atol=1.0e-9, rtol=0.0)
    assert np.allclose(gf[rise], factor[1] * pf[rise], atol=1.0e-9, rtol=0.0)
    for prob in (pa, pf):
        assert np.min(prob) > -1.0e-9 and np.max(prob) < 1 + 1.0e-9
        assert np.all(np.diff(prob) <= 1.0e-8)
    for v, s in zip([q, qa, qf], [g, ga, gf]):
        assert np.allclose(np.cumsum(s * dx), v[1:], atol=1.0e-10, rtol=0.0)
    assert np.all(ga[after] == 0.0) and np.all(gf[after] == 0.0)

    labels = np.where(rise, "before", np.where(cross, "crossing", "after"))
    save_csv(
        "intervals.csv",
        [
            "left_m",
            "right_m",
            "midpoint_m",
            "position",
            "observed_L_per_m2",
            "advection_L_per_m2",
            "Feller_L_per_m2",
            "observed_relative",
            "advection_relative",
            "Feller_relative",
            "advection_mean_exceedance_uncapped",
            "Feller_mean_exceedance_uncapped",
        ],
        zip(
            edges[:-1],
            edges[1:],
            mid,
            labels,
            g,
            ga,
            gf,
            g / ref,
            ga / ref,
            gf / ref,
            np.clip(pa, 0, 1),
            np.clip(pf, 0, 1),
        ),
    )

    def feller_survival(z, n=640):
        # Positive stable law with E exp(-s Z) = exp(-K T s^eta).
        # Integrate the conditional exponential probability in the Kanter representation.
        z = np.atleast_1d(z)
        v, w = roots_legendre(n)
        u = np.pi * (1.0 - ((1.0 + v) * 0.5) ** 2)
        log_a = (
            eta * np.log(np.sin(eta * u))
            + (1.0 - eta) * np.log(np.sin((1.0 - eta) * u))
            - np.log(np.sin(u))
        )
        t = (np.log(K * T) - eta * np.log(np.maximum(z[:, None], 1.0e-100)) + log_a) / (1.0 - eta)
        return (-np.expm1(-np.exp(np.minimum(t, 6.0)))) @ (w * (1.0 + v) * 0.5)

    gl, wt = roots_legendre(48)
    nodes = mid[:, None] + dx[:, None] * gl[None, :] * 0.5
    check = feller_survival(nodes.ravel()).reshape(nodes.shape) @ wt * 0.5
    print("Max error in integrating survival over source intervals", np.max(abs(check - pf)))
    assert np.max(abs(check - pf)) < 1.0e-8
    p0 = np.minimum(1.0, np.maximum(0.0, c * T - edges[:-1]) / dx)
    assert max(abs(p0 - pa)) < 1.0e-10
    # Independent stable CDF with SciPy S1 scaling.
    scale = (K * T * np.cos(np.pi * eta / 2.0)) ** (1.0 / eta)
    idx = np.unique(np.r_[edges, b, mid, c * T])
    ref = levy_stable.sf(idx, eta, 1.0, scale=scale)
    err = np.abs(feller_survival(idx) - ref)
    print("Max error against independent survival function", err.max())
    assert max(err) < 1.0e-6
    # Report survival at the measured edges, midpoints and fitted breakpoints.
    save_csv(
        "theoretical_survival.csv",
        ["distance_m", "advection_exceedance", "Feller_exceedance"],
        zip(idx, (idx < c * T).astype(float), feller_survival(idx)),
    )


# Independent Laplace inversion and limiting case
def laplace_check(z, k, order):
    mp.mp.dps = 26

    def transform(s):
        return -mp.expm1(-mp.mpf(k) * T * s ** mp.mpf(order)) / (s * s)

    return np.array([float(mp.invertlaplace(transform, float(xi), method="dehoog")) for xi in z])


def verify():
    pars = np.loadtxt(p / "parameters.csv", delimiter=",", skiprows=1)
    b, h, c, k, eta = pars
    up = x < b
    a, _ = predict_both(x, pars)
    check = laplace_check(np.r_[x, b], k, eta)
    ref = h * check[:-1] / check[-1]
    assert np.max(abs(ref - prediction(x, k, eta, b, h, False))) < 1.0e-7
    assert abs(check[-1] - response([b], k, eta)[0]) < 1.0e-8
    assert np.allclose(a, h * np.minimum(x, c * T) / min(b, c * T), atol=1.0e-8, rtol=0.0)
    edges = np.r_[x[up], b]
    best = min(
        minimize_scalar(
            lambda vel: rmse(prediction(x[up], vel, 1.0, b, h), Q[up]),
            bounds=(left / T, right / T),
            method="bounded",
            options={"xatol": 1.0e-13},
        ).fun
        for left, right in zip(edges[:-1], edges[1:])
    )
    assert abs(best - rmse(a[up], Q[up])) < 1.0e-7
    print("Independent inversion and advection interval checks passed")
    for r in read("recalibration.csv"):
        keep = np.arange(x.size) != int(r["omitted_station"]) - 1
        _, bc, hc = fit(x[keep], Q[keep])
        np.testing.assert_allclose(
            [bc, hc], [float(r["join_m"]), float(r["level_L_per_m"])], rtol=0, atol=1e-7
        )


# Station and interval errors
def read(name):
    with (p / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def column_errors(rows, obs, keys):
    return [np.sqrt(np.mean([(float(r[key]) - float(r[obs])) ** 2 for r in rows])) for key in keys]


def report():
    np.testing.assert_allclose(x, (d["x_A_m"] + d["x_B_m"]) / 2, rtol=0, atol=1.1e-6)
    np.testing.assert_allclose(Q, (d["B_A_L_per_m"] + d["B_B_L_per_m"]) / 2, rtol=0, atol=1.1e-6)
    b = float(read("parameters.csv")[0]["join_m"])
    vol = [r for r in read("comparison.csv") if float(r["x_m"]) < b]
    full = read("intervals.csv")
    grad = [r for r in full if r["position"] == "before"]
    assert sum(float(r["observed_L_per_m2"]) < 0 for r in full) == 5
    single = read("predictive_checks.csv")
    withheld = [r for r in single if float(r["before_training_join"]) == 1]
    assert len(single) == len(full) == 22
    assert len(vol) == len(grad) == len(withheld) == 10
    result = [
        [
            "volume",
            "L/m",
            len(vol),
            *column_errors(vol, "observed_L_per_m", ["advection", "Feller"]),
        ],
        [
            "gradient",
            "L/m^2",
            len(grad),
            *column_errors(grad, "observed_L_per_m2", ["advection_L_per_m2", "Feller_L_per_m2"]),
        ],
        [
            "leave_one_out",
            "L/m",
            len(withheld),
            *column_errors(withheld, "observed", ["advection", "Feller"]),
        ],
    ]
    for row in result:
        assert np.isfinite(row[-2:]).all()
        print(f"{row[0]} RMSE ({row[1]}): advection={row[-2]:.2f}, Feller={row[-1]:.2f}")
    save_csv("checks.csv", ["quantity", "units", "n", "advection_RMSE", "Feller_RMSE"], result)


def main():
    global p
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/sand"),
        help="Output directory (default: %(default)s)",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to enable numerical checks.")
    args.out.mkdir(exist_ok=True, parents=True)
    p = args.out
    fit_sand()
    holdouts()
    interval_statistics()
    verify()
    report()
    print("Sand transport and prediction errors:", p)


if __name__ == "__main__":
    main()
