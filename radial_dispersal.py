"""Radial field dispersal (Section 2.1 and S1.1-S1.2).

Fit Gaussian and isotropic Riesz kernels, resample blocks and mothers,
then simulate recoveries on the observed eight-sector design.
Input: Warneke et al. field CSV (doi:10.6073/pasta/83dcd48a0d7351acc55b795f307b6f38).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

# Set the thread limits before importing the numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy import special as sc
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize, minimize_scalar


# Radial densities and conditional likelihood
def _nodes(ref=1):
    # q = t^4 on [0,1]. Composite high order quadrature on [1,42].
    t, w = leggauss(72 * ref)
    t = (t + 1) / 2
    v, a = leggauss(19 * ref)
    m = 126
    step = 41 / m
    right = 1 + step * (np.arange(m)[:, None] + (v + 1) / 2)
    k = np.r_[t**4, right.ravel()]
    w = np.r_[2 * w * t**3, np.tile(step * a / 2, m)]
    return k, w


class Kernel:
    """Survival S(u) = integral gamma * k^(gamma-1) exp(-k^gamma) J0(ku) dk.
    Differentiate to obtain the radial density. u = radius/scale.
    Interpolate the departure from the analytic Gaussian divided by (2-gamma)
    to avoid loss of precision at the Gaussian boundary.
    """

    def __init__(self, ref=1):
        k, w = _nodes(ref)
        g = np.linspace(1, 2, 401)
        u = np.linspace(0, 42, 4201)
        kk = k[None, :] ** g[:, None]
        ww = w[None, :] * np.exp(-kk) * kk * g[:, None] / k[None, :]
        dw = ww[-1] * (0.5 + (1 - k**2) * np.log(k))

        # Endpoint derivative by the multiplier derivative, including the sign.
        def tabulate(fun, factor, analytic):
            tab = np.empty((g.size, len(u)))
            for a in range(0, len(u), 512):
                x = u[a : a + 512]
                J = fun(np.outer(k, x)) * factor
                mat = ww @ J
                deviation = mat[:-1] - analytic(x)[None, :]
                mat[:-1] = deviation / (2 - g[:-1, None])
                mat[-1] = -dw @ J
                tab[:, a : a + len(x)] = mat
            return RectBivariateSpline(g, u, tab, kx=3, ky=3, s=0)

        self.ss = tabulate(sc.j0, 1.0, lambda v: np.exp(-v * v / 4))
        self.dd = tabulate(sc.j1, k[:, None], lambda v: v / 2 * np.exp(-v * v / 4))

    def raw(self, u, g, pdf=False):
        u = np.asarray(u, float)
        a = np.exp(-u * u / 4)
        if pdf:
            a = a * u * 0.5
        if g != 2.0:
            a = a + (2 - g) * (self.dd if pdf else self.ss).ev(g, u)
        return a

    def log_density(self, g, s, r):
        u = np.asarray(r) / s
        if g == 2.0:
            return np.log(u / (2 * s)) - u * u / 4
        if np.max(u) > 42:
            raise ValueError("radius/scale outside tabulation")
        d = self.raw(u, g, True)
        if np.any(d <= 0):
            raise FloatingPointError("Density evaluation error")
        return np.log(d) - np.log(s)


def direct(x, g, s, pdf=False, order=2):
    """Direct quadrature for plots and checks, including distances beyond the survey."""
    x = np.asarray(x, float)
    u = x / s
    if g == 2.0:
        z = np.exp(-u * u / 4)
        return z * u / (2 * s) if pdf else z
    k, w = _nodes(order)
    d = w * g * k ** (g - 1) * np.exp(-(k**g))
    if pdf:
        d = d * k / s
    fun = sc.j1 if pdf else sc.j0
    return np.concatenate([d @ fun(np.outer(k, v)) for v in np.array_split(u, 1 + len(u) // 240)])


SPECIES = ["AB", "AV", "CB", "LE", "SS"]
L = 5.0
X = np.arange(501) / 100.0


def dataset(p):
    path = Path(p)
    data = pd.read_csv(path, dtype={"block": str}, low_memory=False)
    z = data[data.edge == "D"].copy()
    assert z["index"].nunique() == len(z) == 12057 and z.plot_concat_sp.nunique() == 239
    assert z.distance.min() > 0 and z.distance.max() <= 500
    assert set(z.spp) == set(SPECIES)
    assert np.allclose(z.distance * 10, np.rint(z.distance * 10))
    return z


def sample(data, sp):
    t = data[data.spp == sp].copy()
    B = t.block.nunique()
    M = t.groupby("block").plot_concat_sp.transform("nunique")
    N = t.groupby(["block", "plot_concat_sp"]).distance.transform("size")
    t["wn"] = 1.0 / (B * M * N)
    t["rmm"] = np.rint(10 * t.distance).astype(int)
    # Keep records of different radial precision separate when combining ties.
    t["fine"] = t.rmm.mod(10).ne(0).groupby(t.plot_concat_sp).transform("any")
    assert np.allclose(t.groupby("block").wn.sum(), 1 / B)
    assert np.isclose(t.wn.sum(), 1)
    return t


def aggregate(t):
    v = t.groupby(["rmm", "fine"], as_index=False)["wn"].sum()
    r = v.rmm.to_numpy() / 1000
    w = v["wn"].to_numpy()
    assert np.isclose(w.sum(), 1)
    obs = (v.rmm.to_numpy()[:, None] > (10 * np.arange(501))[None, :]).T @ w
    return r, w, obs


def fit(k, t):
    r, w, obs = aggregate(t)

    def loss(q):
        s = np.exp(q[0])
        g = q[1] if len(q) > 1 else 2.0
        return -(w @ k.log_density(g, s, r)) + np.log1p(-k.raw(L / s, g))

    a, b = np.log([0.12, 2.5])
    lo, hi = 1.0001, 2.0
    u = minimize_scalar(
        lambda x: loss([x]), method="bounded", bounds=(a, b), options=dict(xatol=1e-12)
    )
    assert u.success
    fits = [(u.fun, 2.0, np.exp(u.x))]
    for g0, ratio in [
        (1.01, 0.36),
        (1.1, 0.62),
        (1.39, 0.80),
        (1.62, 0.75),
        (1.9, 0.94),
        (1.99, 1.0),
    ]:
        sol = minimize(
            loss,
            [np.clip(u.x + np.log(ratio), a, b), g0],
            method="L-BFGS-B",
            bounds=[(a, b), (lo, hi)],
            options={"maxiter": 500, "maxls": 60, "gtol": 1e-9, "ftol": 1.0e-14},
        )
        if sol.success and sol.fun < 1e8:
            fits.append((sol.fun, sol.x[1], np.exp(sol.x[0])))
    assert len(fits) >= 3

    curves = dict(distance_m=X, observed=obs)
    values = []
    for model, (v, g, s) in [("G", fits[0]), ("R", min(fits))]:
        assert np.exp(a) + 1e-6 < s < np.exp(b) - 1e-6
        raw = direct(X, g, s)
        assert np.max(np.abs(k.raw(X / s, g) - raw)) < 2e-8
        estimates = (raw - raw[-1]) / (1 - raw[-1])
        assert np.max(np.diff(estimates)) < 3e-10 and abs(estimates[-1]) < 1e-12
        assert abs(v + w @ np.log(direct(r, g, s, pdf=True)) - np.log1p(-raw[-1])) < 2e-7
        curves[model] = estimates
        values.append(dict(species=t.spp.iloc[0], model=model, gamma=g, s_m=s, objective=v))
    return pd.DataFrame(curves), pd.DataFrame(values).set_index("model")


def radial_grid(kr, d, blocks):
    """Conditional losses per mother for both resampling designs."""
    # Include the Gaussian endpoint in the bootstrap grid.
    order = np.linspace(1.0, 2.0, 201)
    order[0] = 1.0001
    scale = np.geomspace(0.12, 0.8, 251)
    plants = list(d.groupby(["block", "plot_concat_sp"]))
    groups = {b: np.array([i for i, ((u, m), _) in enumerate(plants) if u == b]) for b in blocks}
    radii = np.unique(d.rmm) / 1000.0
    H = np.array(
        [
            np.bincount(np.searchsorted(radii, g.rmm.to_numpy() / 1000.0), minlength=len(radii))
            / len(g)
            for _, g in plants
        ]
    )
    assert np.allclose(H.sum(axis=1), 1)
    # Matrix of negative log likelihoods by plant, order and scale.
    units = radii[None, :] / scale[:, None]
    L = np.empty((len(plants), len(order), len(scale)))
    for i, g in enumerate(order):
        density = kr.raw(units, g, True) / scale[:, None]
        F = 1.0 - kr.raw(5.0 / scale, g)
        assert np.all(density > 0.0) and np.all(F > 0.0)
        L[:, i] = (-H) @ np.log(density / F[:, None]).T
    return order, scale, plants, groups, radii, H, L


def fit_radial(source, out):
    """Fit five species and estimate paired confidence intervals."""
    out.mkdir(exist_ok=True, parents=True)
    raw = dataset(source)
    print(
        f"Field records={len(raw)}, mothers={raw.plot_concat_sp.nunique()}, "
        f"blocks={', '.join(map(str, sorted(raw.block.unique())))}",
        flush=True,
    )
    kr = Kernel()
    nboot = 2000
    result = []
    allboots = []
    fixed = []
    parameters = []
    for sp in SPECIES:
        d = sample(raw, sp)
        curve, par = fit(kr, d)
        parameters.append(par.reset_index())
        blocks = sorted(d.block.unique())
        order, scale, plants, groups, radii, H, L = radial_grid(kr, d, blocks)
        rng = np.random.default_rng(20261212)

        def draw(resample, rng=rng, plants=plants, blocks=blocks, groups=groups):
            w = np.zeros(len(plants))
            for b in rng.choice(blocks, len(blocks)) if resample else blocks:
                idx = groups[b]
                sel = rng.choice(idx, len(idx)) if resample else idx
                np.add.at(w, sel, 1.0 / (len(blocks) * len(idx)))
            return w

        w0 = draw(False)
        W = np.stack([draw(True) for i in range(nboot)])
        assert np.allclose(W.sum(axis=1), 1)
        assert np.allclose(w0, d.groupby(["block", "plot_concat_sp"]).wn.sum())
        rr = par.loc["R"]
        gg = par.loc["G"]
        for model, k in [("G", gg), ("R", rr)]:
            f = direct(radii, k.gamma, k.s_m, pdf=True)
            pp = 1.0 - direct(np.array([5.0]), k.gamma, k.s_m)[0]
            val = -w0 @ H @ np.log(f / pp)
            assert abs(val - k.objective) < 2e-7, (sp, model, val, k.objective)
            fixed.append(dict(species=sp, kernel=model, gamma=k.gamma, scale=k.s_m, nll=val))
        obj0 = (w0 @ L.reshape(len(plants), -1)).reshape(len(order), -1)
        assert -1e-6 <= np.min(obj0) - rr.objective < 0.0003
        assert -1e-6 <= np.min(obj0[-1]) - gg.objective < 0.0003
        draws = []
        for start in range(0, nboot, 50):
            b = W[start : start + 50]
            cost = (b @ L.reshape(len(plants), -1)).reshape(len(b), len(order), -1)
            h, j = np.unravel_index(cost.reshape(len(b), -1).argmin(axis=1), cost.shape[1:])
            k = cost[:, -1].argmin(axis=1)
            rows = np.arange(len(b))
            r = cost[rows, h, j]
            d0 = cost[rows, -1, k]
            assert np.all(d0 >= r - 1e-12)
            draws.append(
                pd.DataFrame(
                    dict(
                        species=sp,
                        replicate=start + rows + 1,
                        gamma=order[h],
                        s_R=scale[j],
                        s_D=scale[k],
                        NLL_R=r,
                        NLL_D=d0,
                        gain=d0 - r,
                    )
                )
            )
        d2 = pd.concat(draws, ignore_index=True)
        allboots.append(d2)
        del L
        sq = (curve.G - curve.observed) ** 2 - (curve.R - curve.observed) ** 2
        ox = float(d.loc[d.rmm > 3000, "wn"].sum())
        row = dict(
            species=sp,
            seeds=len(d),
            mothers=len(plants),
            blocks=len(blocks),
            gamma=rr.gamma,
            s_R=rr.s_m,
            s_D=gg.s_m,
            NLL_D=gg.objective,
            NLL_R=rr.objective,
            gain=gg.objective - rr.objective,
            order_min=int((d2.gamma == order[0]).sum()),
            order_max=int((d2.gamma == 2).sum()),
            R_scale_min=int((d2.s_R == scale[0]).sum()),
            R_scale_max=int((d2.s_R == scale[-1]).sum()),
            D_scale_min=int((d2.s_D == scale[0]).sum()),
            D_scale_max=int((d2.s_D == scale[-1]).sum()),
            share_1m=sq[curve.distance_m <= 1].sum() / sq.sum(),
            obs_gt3=ox,
            raw_gt3=int((d.rmm > 3000).sum()),
            riesz_gt3=curve.R.iloc[300],
            classical_gt3=curve.G.iloc[300],
        )
        assert abs(ox - curve.observed.iloc[300]) < 1.0e-9
        for k in ["gamma", "s_R", "s_D", "gain"]:
            row[k + "_lo"], row[k + "_hi"] = np.quantile(d2[k], [0.025, 0.975])
        print(
            f"{sp}: gamma interval=[{row['gamma_lo']:.5f}, {row['gamma_hi']:.5f}], "
            f"NLL gain interval=[{row['gain_lo']:.5f}, {row['gain_hi']:.5f}], "
            f"order boundary counts=({row['order_min']}, {row['order_max']}), "
            f"Riesz scale boundary counts=({row['R_scale_min']}, {row['R_scale_max']}), "
            f"share of squared CDF error reduction within 1 m={row['share_1m']:.4f}, "
            f"count beyond 3 m={row['raw_gt3']}, "
            f"observed tail={ox:.5f}, Riesz tail={row['riesz_gt3']:.5f}",
            flush=True,
        )
        result.append(row)
    for name, frame in [
        ("table1", pd.DataFrame(result)),
        ("bootstrap", pd.concat(allboots)),
        ("parameters", pd.concat(parameters)),
        ("direct", pd.DataFrame(fixed)),
    ]:
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.15g")


# Conditional recoveries in the observed sectors
B = 10000
SEED = 20261223
CHUNK = 64
SP = SPECIES
M = ["R", "G"]


def rd(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(out, name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def group(rows, key):
    d = defaultdict(list)
    for t in rows:
        d[t[key]].append(t)
    return d


def flag(t):
    return t["notes"] if re.fullmatch(r"From [0-9]+", t["notes"]) else "seed_" + t["index"]


def search(t):
    if t["block"] == "52":
        if t["patch"] == "E":
            return 1
        if t["patch"] == "A":
            return 1 if t["transect"] in ["III", "IV"] else 2
    return 1 if t["transect"] in ["I", "IV"] else 2


def sector(x, y):
    # Cartesian y points up toward patch centre. From the negative x axis, clockwise.
    return np.floor(np.mod(np.arctan2(-y, x) - np.pi, 2 * np.pi) / (np.pi / 4)).astype(int) % 8


t = np.pi - (np.arange(8) + 0.5) * np.pi / 4
assert np.array_equal(sector(np.cos(t), np.sin(t)), np.arange(8))


def draw(rng, n, g, s):
    # exp[-(s |k|)^gamma]; both coordinates use the same scalar per point.
    z = rng.standard_normal((2, n))
    if g < 2:
        a = g * 0.5
        u = np.maximum(rng.random(n), 1e-300) * np.pi
        e = np.maximum(rng.standard_exponential(n), 1e-300)
        logv = (
            np.log(np.sin(a * u))
            - np.log(np.sin(u)) / a
            + (1 - a) / a * (np.log(np.sin((1 - a) * u)) - np.log(e))
        )
        z *= np.exp(0.5 * logv)
    z *= np.sqrt(2.0) * s
    return z


def receive(rng, n, g, s):
    # Reject outside the 5 m survey; never move those points to the outermost bin.
    x, y = draw(rng, n, g, s)
    r = np.hypot(x, y)
    tries = n
    while True:
        bad = np.flatnonzero(r > 5)
        if not len(bad):
            break
        x[bad], y[bad] = draw(rng, len(bad), g, s)
        r[bad] = np.hypot(x[bad], y[bad])
        tries += len(bad)
    assert (np.isfinite(r) & (r <= 5)).all()
    return x, y, r, tries


def fmt(x):
    return round(float(x), 8)


def sums(a):
    return int(a.sum())


def getbins(r, w):
    # w is rounding increment in mm. A rounded zero belongs to the first bin.
    mm = np.floor(r * 1000 / w + 0.5).astype(int) * w
    return mm, np.maximum(0, (mm - 1) // 250)


def theory(g, s, weights, step):
    expected = np.zeros(20)
    var = np.zeros(20)
    for delta in [1, 10]:
        x = np.arange(21, dtype=float) / 4
        x[1:-1] += delta / 2000
        surv = direct(x, g, s)
        surv[0] = 1.0
        p = np.maximum(0, -np.diff(surv) / (1.0 - surv[-1])) / 8
        assert abs(p.sum() * 8 - 1) < 1e-9
        expected += weights[step == delta].sum() * p
        var += np.sum(weights[step == delta] ** 2) * p * (1 - p)
    return expected, np.sqrt(var / B), 1.0 - surv[-1]


def simulate(sp, model, params, units, rng):
    g, s = params
    n = len(units)
    weight = np.array([q["seeds"] for q in units], int)
    step = np.array([q["step_mm"] for q in units], int)
    out = np.empty((B, 8, 20), np.int32)
    drawn = 0
    N = sums(weight)
    for i in range(0, B, CHUNK):
        m = min(CHUNK, B - i)
        x, y, r, total = receive(rng, m * n, g, s)
        drawn += total
        mm, j = getbins(r.reshape(m, n), step)
        sec = sector(x, y).reshape(m, n)
        ix = sec * 20 + j + np.arange(m)[:, None] * 160
        hist = np.bincount(
            ix.ravel(), weights=np.broadcast_to(weight, (m, n)).ravel(), minlength=m * 160
        )
        out[i : i + m] = hist.reshape(m, 8, 20).astype(np.int32)
        if i == 0:
            for k, row in enumerate(units):
                row.update(
                    {
                        model + "_x_m": float(x[k]),
                        model + "_y_m": float(y[k]),
                        model + "_recorded_mm": int(mm[0, k]),
                        model + "_sector": int(sec[0, k]) + 1,
                    }
                )
    assert (out.sum(axis=(1, 2)) == N).all()
    expected, se, accept = theory(g, s, weight, step)
    mean = out.mean(axis=0)
    dev = np.abs(mean - expected[None, :])
    ratio = dev / (se[None, :] + weight.max() / B)
    assert ratio.max() < 6 and abs((n * B / drawn) - accept) < 0.00045
    check = dict(
        species=sp,
        model=model,
        gamma=g,
        s_m=s,
        replicates=B,
        units=n,
        seeds=N,
        accepted=n * B,
        generated=drawn,
        proportion_in_survey=fmt(n * B / drawn),
        expected_in_survey=fmt(accept),
        max_abs_cell_error=fmt(dev.max()),
        max_scaled_cell_error=fmt(ratio.max()),
        all_totals_match=True,
    )
    print(
        f"{sp} {model}: N={N}, acceptance={fmt(n * B / drawn)}, "
        f"maximum cell error={fmt(dev.max())}",
        flush=True,
    )
    return out, check, expected


def add_stats(q, label, x):
    q[label + "_first"] = int(x[0])
    q[label + "_mean"] = float(x.mean())
    q[label + "_q025"], q[label + "_q975"] = map(
        int, np.quantile(x, [0.025, 0.975], method="inverted_cdf")
    )


def simulate_recoveries(source, out):
    """Draw 10000 replicates per fitted kernel and species."""
    raw = rd(source)
    D = [t for t in raw if t["edge"] == "D"]
    assert (
        len(raw) == 40427
        and len(D) == 12057
        and len(group(D, "plot_concat_sp")) == 239
        and len(group(D, "index")) == 12057
    )
    for t in D:
        t["sec"] = int(t["direction"])
        t["mm"] = int(round(float(t["distance"]) * 10))
        t["unit"] = flag(t)
        assert (
            0 < t["mm"] <= 5000
            and 1 <= t["sec"] <= 8
            and t["int_ext"] == ("to.cen" if t["sec"] <= 4 else "to.edg")
        )
    params = {
        (t["species"], t["model"]): (float(t["gamma"]), float(t["s_m"]))
        for t in rd(out / "parameters.csv")
    }
    assert len(params) == 10
    streams = np.random.SeedSequence(SEED).spawn(10)
    sectorrows = []
    cells = []
    qa = []
    landings = []
    radials = []
    moms = []
    arrays = {}
    for ix, sp in enumerate(SP):
        rows = group(D, "spp")[sp]
        obs = np.zeros((8, 20), int)
        parents = defaultdict(set)
        us = []
        plants = group(rows, "plot_concat_sp")
        for mom, ts in sorted(plants.items()):
            step = 1 if any(t["mm"] % 10 for t in ts) else 10
            t = ts[0]
            events = group(ts, "unit")
            common = dict(
                species=sp,
                block=t["block"],
                patch=t["patch"],
                transect=t["transect"],
                mother=mom,
                search_round=search(t),
                step_mm=step,
            )
            moms.append(dict(**common, recovered_seeds=len(ts), locations=len(events)))
            for k, ev in events.items():
                assert len({(q["mm"], q["sec"]) for q in ev}) == 1
                u = ev[0]
                j = (u["mm"] - 1) // 250
                a = u["sec"] - 1
                obs[a, j] += len(ev)
                parents[(a, j)].add(mom)
                us.append(
                    dict(**common, unit=k, seeds=len(ev), obs_mm=u["mm"], obs_sector=u["sec"])
                )
        assert obs.sum() == len(rows) and len(us) == [705, 2809, 1151, 1441, 4492][ix]
        sims = {}
        th = {}
        for im, model in enumerate(M):
            sims[model], check, th[model] = simulate(
                sp, model, params[(sp, model)], us, np.random.default_rng(streams[ix * 2 + im])
            )
            qa.append(check)
            arrays[sp + "_" + model] = sims[model]
        landings.extend(us)
        arrays[sp + "_O"] = obs
        for a in range(8):
            q = dict(species=sp, sector=a + 1, observed=sums(obs[a]))
            for model in M:
                add_stats(q, model, sims[model][:, a, :].sum(axis=1))
            q["isotropic_expectation"] = len(rows) / 8
            sectorrows.append(q)
            for j in range(20):
                q = dict(
                    species=sp,
                    sector=a + 1,
                    lower_m=j / 4,
                    upper_m=(j + 1) / 4,
                    observed=int(obs[a, j]),
                    mothers=len(parents[a, j]),
                )
                for model in M:
                    add_stats(q, model, sims[model][:, a, j])
                    q[model + "_expected"] = float(th[model][j])
                cells.append(q)
        for lo, hi in [(j, j + 1) for j in range(20)] + [
            (0, 4),
            (4, 8),
            (8, 12),
            (12, 16),
            (16, 20),
            (8, 20),
        ]:
            q = dict(species=sp, lower_m=lo / 4, upper_m=hi / 4, observed=sums(obs[:, lo:hi]))
            for model in M:
                add_stats(q, model, sims[model][:, :, lo:hi].sum(axis=(1, 2)))
            radials.append(q)
    assert len(landings) == 10598 and len(moms) == 239 and sum(q["step_mm"] == 1 for q in moms) == 4
    assert sum(q["seeds"] for q in landings if q["unit"].startswith("From ")) == 1536
    assert sum(q["unit"].startswith("From ") for q in landings) == 77
    for name, records in [
        ("cells", cells),
        ("sectors", sectorrows),
        ("radial", radials),
        ("first_draw", landings),
        ("validation", qa),
        ("mothers", moms),
    ]:
        save(out, name, records)
    np.savez_compressed(out / "simulations.npz", **arrays)
    print(
        f"Field simulation: landing records={len(landings)}, "
        f"cells={len(cells)}, sector records={len(sectorrows)}"
    )


def recovery_counts(source):
    """Report observed and expected counts beyond 2 m."""
    dest = source
    d = pd.read_csv(source / "cells.csv", float_precision="round_trip")
    q = pd.read_csv(source / "validation.csv", float_precision="round_trip").set_index(
        ["species", "model"]
    )
    m = pd.read_csv(source / "mothers.csv")
    v = np.load(source / "simulations.npz")
    out = []
    designs = []
    for sp, t in d.groupby("species", sort=False):
        assert len(t) == 160 and t.sector.nunique() == 8
        assert np.array_equal(v[sp + "_O"].ravel(), t.observed)
        tot = int(t.observed.sum())
        ms = m.loc[m.species == sp]
        assert tot == ms.recovered_seeds.sum()
        designs.append(
            dict(
                species=sp,
                seeds=tot,
                plants=len(ms),
                gamma=q.at[(sp, "R"), "gamma"],
                s_R_m=q.at[(sp, "R"), "s_m"],
                s_G_m=q.at[(sp, "G"), "s_m"],
            )
        )
        s = t[t.lower_m >= 2]
        record = {"species": sp, "observed": int(s.observed.sum())}
        for k in ["R", "G"]:
            arr = v[sp + "_" + k]
            assert arr.shape == (10000, 8, 20) and np.all(arr.sum(axis=(1, 2)) == tot)
            assert np.array_equal(arr[0].ravel(), t[k + "_first"])
            assert np.max(abs(arr.mean(axis=0).ravel() - t[k + "_mean"].to_numpy())) < 1e-9
            assert abs(t[k + "_expected"].sum() - tot) < 1e-8
            z = arr[:, :, 8:].sum(axis=(1, 2))
            lo, hi = np.quantile(z, [0.025, 0.975], method="inverted_cdf")
            record.update(
                {
                    k + "_first": int(z[0]),
                    k + "_expected": float(s[k + "_expected"].sum()),
                    k + "_q025": int(lo),
                    k + "_q975": int(hi),
                    k + "_mean": float(z.mean()),
                    k + "_zeros": int((z == 0).sum()),
                }
            )
        out.append(record)
    assert len(designs) == 5 and sum(t["seeds"] for t in designs) == 12057
    pd.DataFrame(out).to_csv(dest / "over_2m.csv", index=False, float_format="%.14g")
    pd.DataFrame(designs).to_csv(dest / "design.csv", index=False, float_format="%.15g")


# Predictive checks on entire landscape blocks
BLOCKS = ("8", "10", "52", "53N", "53S", "54N", "54S", "57")
N_HOLDOUT = 2000


def score_blocks(k, data, sp, test_blocks):
    """Recompute the hierarchical weights on each side of a spatial split."""
    test = data.block.isin(test_blocks)
    tr, te = sample(data[~test], sp), sample(data[test], sp)
    assert set(tr.block).isdisjoint(te.block)
    assert set(tr.plot_concat_sp).isdisjoint(te.plot_concat_sp)
    curve, par = fit(k, tr)
    r, w, observed = aggregate(te)
    row = dict(
        species=sp,
        test_blocks=" ".join(test_blocks),
        train_m=tr.plot_concat_sp.nunique(),
        test_m=te.plot_concat_sp.nunique(),
        train_n=len(tr),
        test_n=len(te),
        gamma=par.loc["R", "gamma"],
    )
    for model, name in [("G", "D"), ("R", "R")]:
        g, s = par.loc[model, ["gamma", "s_m"]].to_numpy()
        row["s_" + name] = s
        row[name] = -w @ k.log_density(g, s, r) + np.log1p(-k.raw(L / s, g))
        row["MSE_" + name] = np.mean((curve[model].to_numpy() - observed) ** 2)
    row["gain"] = row["D"] - row["R"]
    row["MSE_gain"] = row["MSE_D"] - row["MSE_R"]
    return row


def resample_blocks(rng, groups, ids, require_two=False):
    """Draw blocks and then whole mothers independently in each sampled copy."""
    b, m = N_HOLDOUT, len(ids)
    picks = rng.choice(ids, size=(b, m))
    if require_two:
        # A leave-one-block-out split requires at least two distinct blocks.
        while np.any(bad := np.all(picks == picks[:, :1], axis=1)):
            picks[bad] = rng.choice(ids, size=(bad.sum(), m))
    wt = np.zeros((b, sum(map(len, groups))))
    for j, ix in enumerate(groups):
        rows = np.where(picks == j)[0]
        if len(rows):
            n = len(ix)
            counts = rng.multinomial(n, np.full(n, 1 / n), size=len(rows))
            np.add.at(wt, (rows[:, None], ix[None, :]), counts / (m * n))
    assert np.allclose(wt.sum(1), 1)
    return wt


def paired_grid(train, test, loss, order, scale):
    """Select by training loss alone. The last order is the Gaussian endpoint."""
    assert not np.any((train > 0) & (test > 0))
    assert np.allclose(train.sum(1), 1) and np.allclose(test.sum(1), 1)
    n = len(scale)
    batches = []
    for j in range(0, len(train), 64):
        vals = train[j : j + 64] @ loss
        w = test[j : j + 64]
        ri = vals.argmin(1)
        di = vals[:, -n:].argmin(1) + loss.shape[1] - n
        d = (w * loss[:, di].T).sum(1)
        r = (w * loss[:, ri].T).sum(1)
        batches.append(
            pd.DataFrame(
                dict(
                    D=d, R=r, gain=d - r, gamma=order[ri // n], s_R=scale[ri % n], s_D=scale[di % n]
                )
            )
        )
    return pd.concat(batches, ignore_index=True)


def cdf_mse(k, observed, scale, gamma):
    """Average squared CDF discrepancy on the 501 radii from 0 to 5 m."""
    y = []
    for j in range(0, len(observed), 100):
        x = X[None, :] / scale[j : j + 100, None]
        g = gamma[j : j + 100, None]
        s = np.exp(-x * x / 4) + (2 - g) * k.ss.ev(np.broadcast_to(g, x.shape), x)
        cond = (s - s[:, -1:]) / (1 - s[:, -1:])
        y.extend(np.mean((cond - observed[j : j + 100]) ** 2, axis=1))
    return np.asarray(y)


def holdout_radial(source, out):
    """Compare conditional negative log likelihoods on omitted blocks (Table S1)."""
    raw, k = dataset(source), Kernel()
    assert set(raw.block) == set(BLOCKS)
    out.mkdir(exist_ok=True, parents=True)
    summaries, folds, replicates = [], [], []
    for i, sp in enumerate(SPECIES):
        data = sample(raw, sp)
        blocks = [b for b in BLOCKS if b in set(data.block)]
        scores = pd.DataFrame([score_blocks(k, data, sp, [b]) for b in blocks])
        assert scores.test_n.sum() == len(data)
        assert scores.test_m.sum() == data.plot_concat_sp.nunique()
        folds.append(scores.assign(design="LOBO"))
        order, scale, plants, index, radii, hist, grid = radial_grid(k, data, blocks)
        groups = [index[b] for b in blocks]
        loss = grid.reshape(len(plants), -1)
        ids = np.arange(len(blocks))
        rng = np.random.default_rng([20261226, 7, i, 0])
        weights = resample_blocks(rng, groups, ids, require_two=True)
        totals = np.zeros((N_HOLDOUT, 2))
        for ix in groups:
            # Exclude every copy of the test block and retain its multiplicity in the mean.
            test = np.zeros_like(weights)
            test[:, ix] = weights[:, ix]
            mass = test.sum(1)
            keep = mass > 0
            w = mass[keep, None]
            train = (weights[keep] - test[keep]) / (1 - w)
            pair = paired_grid(train, test[keep] / w, loss, order, scale)
            totals[keep] += w * pair[["D", "R"]].to_numpy()
        boot = pd.DataFrame(totals, columns=["D", "R"])
        boot["gain"] = boot.D - boot.R
        lo, hi = np.quantile(boot.gain, [0.025, 0.975])
        replicates.append(boot.assign(species=sp, design="LOBO", draw=np.arange(1, len(boot) + 1)))
        summaries.append(
            dict(
                species=sp,
                design="LOBO",
                blocks=len(blocks),
                wins=int((scores.gain > 0).sum()),
                D=scores.D.mean(),
                R=scores.R.mean(),
                gain=scores.gain.mean(),
                lo=lo,
                hi=hi,
            )
        )
        print(
            f"{sp} block holdout: mean NLL gain={scores.gain.mean()}, "
            f"95% bootstrap range=[{lo}, {hi}]",
            flush=True,
        )
        if sp == "AB":
            # Also evaluate the original four training and four test blocks.
            fixed = score_blocks(k, data, sp, BLOCKS[4:])
            folds.append(pd.DataFrame([fixed]).assign(design="fixed"))
            rng = np.random.default_rng([20261226, 7, i, 1])
            train = resample_blocks(rng, groups, ids[:4])
            test = resample_blocks(rng, groups, ids[4:])
            alt = paired_grid(train, test, loss, order, scale)
            observed = test @ (
                hist @ (np.rint(radii[:, None] * 1000) > np.arange(501)[None, :] * 10).astype(float)
            )
            alt["MSE_R"] = cdf_mse(k, observed, alt.s_R.to_numpy(), alt.gamma.to_numpy())
            alt["MSE_D"] = cdf_mse(k, observed, alt.s_D.to_numpy(), np.full(len(alt), 2.0))
            alt["MSE_gain"] = alt.MSE_D - alt.MSE_R
            replicates.append(
                alt.assign(species=sp, design="fixed", draw=np.arange(1, len(alt) + 1))
            )
            qa = {
                key: fixed[key] for key in ["D", "R", "gain", "gamma", "MSE_D", "MSE_R", "MSE_gain"]
            }
            for key, prefix in [("gain", ""), ("gamma", "gamma_"), ("MSE_gain", "mse_")]:
                qa[prefix + "lo"], qa[prefix + "hi"] = np.quantile(alt[key], [0.025, 0.975])
            pd.DataFrame(
                [
                    dict(
                        species=sp,
                        train_blocks=" ".join(BLOCKS[:4]),
                        test_blocks=fixed["test_blocks"],
                        gamma_at_2=(alt.gamma == 2.0).sum(),
                        **qa,
                    )
                ]
            ).to_csv(out / "AB_fixed.csv", index=False, float_format="%.15g")
    for name, frame in [
        ("summary", pd.DataFrame(summaries)),
        ("folds", pd.concat(folds)),
        ("bootstrap", pd.concat(replicates)),
    ]:
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.15g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Warneke et al. field CSV")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/radial"),
        help="Output directory (default: %(default)s)",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Run only the landscape-block holdouts and paired resampling.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to enable numerical checks.")
    if not args.input.is_file():
        parser.error(f"Missing input file {args.input}. See README.txt for the data source.")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.holdout:
        holdout_radial(args.input, args.out / "holdout")
        print("Held-out scores:", args.out / "holdout")
        return
    fit_radial(args.input, args.out)
    simulate_recoveries(args.input, args.out)
    recovery_counts(args.out)
    print("Parameter estimates and sector counts:", args.out)


if __name__ == "__main__":
    main()
