"""Wind-tunnel seed dispersal (Section 2.2 and S1.3-S1.4).

Fit advection and one-sided Feller transport to wind-tunnel endpoints.
Use the code appendix ZIP from Van Den Elzen et al. (doi:10.5281/zenodo.7793442)."""

from __future__ import annotations

import argparse
import io
import math
import os
import warnings
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

# Set the thread limits before importing the numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.fft import irfft, rfft
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq, least_squares, minimize
from scipy.stats import levy_stable

# Observation weights and fixed-time transport
V = "Velocity_Vals_m_sec"
ID = "Tube ID"
MOM = "Plant ID"
SP = ["californica", "fremontii", "glaberrima"]
H = 0.76


def read_source(file):
    def read(z, n):
        pick = [i for i in z.namelist() if (i == n or i.endswith("/" + n)) and "__MACOSX" not in i]
        assert len(pick) == 1
        return pd.read_csv(
            io.BytesIO(z.read(pick[0]).removeprefix(b"\xef\xbb\xbf")), encoding="cp1252"
        )

    with zipfile.ZipFile(file) as z:
        tube = read(z, "Drop Tube Cleaned Data - Traits and Velocities.csv")
        wind = read(z, "Wind Tunnel Raw Data - Distance and Categorical Data Found Seeds.csv")
    tube = tube.loc[tube.Seed_Type == "d", ["Species", "Video_Code", "Plant_ID", V]].copy()
    tube["species"] = tube.Species.str.split().str[-1]
    tube["time_s"] = H / tube[V]
    assert tube.Video_Code.is_unique and len(tube) == 105 and np.all(tube[V] > 0)
    assert [len(tube[tube.species == s]) for s in SP] == [37, 33, 35]
    wind = wind.loc[(wind.Type == "pappus") & (wind.Study != "side") & (wind[ID] != "G40S1")].copy()
    wind["x_m"] = wind.Total_Y_Distance * 0.01
    assert wind[ID].is_unique and len(wind) == 288 and np.all(wind.x_m > 0)
    assert [len(wind[wind.Species == s]) for s in SP] == [96, 92, 100]
    return tube, wind


def ranks(x, w):
    pos, j = np.unique(x, return_inverse=True)
    ww = np.bincount(j, weights=w)
    return pos, ww, ww.cumsum() - 0.5 * ww


def obs_group(wind, sp):
    d = wind.loc[wind.Species == sp, [ID, MOM, "x_m"]].reset_index(drop=True).copy()
    d["origin"] = d[MOM].str[0]
    d["weight"] = (
        0.5 / d.groupby("origin")[MOM].transform("nunique") / d.groupby(MOM)[ID].transform("size")
    )
    assert np.allclose(d.groupby("origin").weight.sum(), 0.5)
    return d


L = 6.4
RES = [1024, 4096, 16384, 32768, 65536]
ETA_RANGE = (0.05, 0.9999)
K_RANGE = (1e-5, 16.0)


def shift_steps(t, c, steps, start=0.0):
    # Conservative characteristic update of the mass of the point release.
    # Repeated numerical addition in time, with no interpolation across cells.
    y = np.empty(steps + 1)
    y[0] = start
    y[1:] = c * (t / steps)
    return np.cumsum(y)


def A(x, t, c):
    y = shift_steps(t, c, 2 * RES[0])[-1]
    return (x >= y).astype(float)


def fit_c(x, w, h, t):
    # Only forward predictions enter the loss. A monotone interval search
    # finds every minimum plateau without pairing wind and drop-tube seeds.
    def error(f):
        return float(w @ np.square(f - h))

    def step(c):
        return A(x, t, c)

    lo = 0.0
    hi = 1.0
    while np.any(step(hi) > 0):
        hi *= 2
    best = 1.0
    solutions = []
    stack = [(lo, hi, step(lo), step(hi))]
    while stack:
        lower, upper, f_lower, f_upper = stack.pop()
        bound = error(np.clip(h, f_upper, f_lower))
        if bound > best + 1e-14:
            continue
        if np.array_equal(f_lower, f_upper) or upper - lower < 5.0e-11:
            z = (lower + upper) / 2
            value = error(step(z))
            if value < best - 1e-14:
                best = value
                solutions = []
            if abs(value - best) < 1e-14:
                solutions.append((lower, upper))
        else:
            m = (lower + upper) / 2
            fm = step(m)
            best = min(best, error(fm))
            stack.extend([(lower, m, f_lower, fm), (m, upper, fm, f_upper)])
    intervals = []
    for lower, upper in sorted(solutions):
        if abs(error(step((lower + upper) / 2)) - best) > 1e-14:
            continue
        if intervals and lower - intervals[-1][1] < 9.0e-11:
            intervals[-1] = (intervals[-1][0], upper)
        else:
            intervals.append((lower, upper))
    assert intervals
    left, right = max(intervals, key=lambda v: v[1] - v[0])
    mid = (left + right) * 0.5
    assert abs(best - error(step(mid))) < 1.0e-13
    return mid, best, left, right, intervals


@lru_cache(maxsize=12)
def jlist(n):
    return np.arange(2, n + 1, dtype=float)


def step_weights(n, t, k, g, L, steps):
    # Forward Euler on the one-sided Grunwald lattice. All coefficients are
    # nonnegative and sum to one on the half line. Missing mass travels past L.
    dx = L / n
    dt = t / steps
    r = k * dt / dx**g
    assert 0 < r <= 1
    row = np.empty(n + 1)
    row[0] = 1.0 - r
    row[1] = r * g
    row[2:] = 1 - (1 + g) / jlist(n)
    np.cumprod(row[1:], out=row[1:])
    assert row.min() >= 0 and row.sum() <= 1.0 + 1.0e-12
    return row, r


def to_power(row, steps):
    # Compose the discrete step repeatedly, by doubling. Truncate only terms
    # above the largest represented displacement. A one-sided flow cannot return.
    assert steps > 0 and steps & (steps - 1) == 0
    z = row.copy()
    n = len(row) - 1
    for _ in range(steps.bit_length() - 1):
        a = rfft(z, n=2 * n)
        # Coefficient 2*n would wrap onto cell 0. Remove exactly that term.
        v = irfft(a * a, n=2 * n)[: n + 1]
        v[0] -= z[n] ** 2
        z = v
    return z


def field(n, t, k, g, L=L, steps=None):
    steps = steps or 2 * n
    row, _ratio = step_weights(n, t, k, g, L, steps)
    return to_power(row, steps)


def cdf_grid(u, dx, x):
    # Trapezoidal mass to the observation point, with half cells at the ends.
    return np.interp(x, np.arange(len(u)) * dx, np.cumsum(u) - 0.5 * u)


def replay(n, t, k, g, block, L=L, steps=None):
    steps = steps or 2 * n
    assert steps % block == 0 and (steps // block) % 4 == 0
    single, r = step_weights(n, t, k, g, L, steps)
    trans = to_power(single, block)
    kernel = rfft(trans, n=2 * n)
    q = np.zeros(n + 1)
    q[0] = 1
    every = steps // (4 * block)
    samples = [q.copy()]
    last = 1.0
    for i in range(1, 1 + steps // block):
        z = irfft(rfft(q, n=2 * n) * kernel, n=2 * n)[: n + 1]
        z[0] -= q[-1] * trans[-1]
        q = z
        if i % every == 0:
            assert q.min() > -3e-10 and q.sum() <= last + 1e-8
            samples.append(q.copy())
            last = float(q.sum())
    assert len(samples) == 5
    return np.array(samples), r


def fit_one(sp, d, t, p):
    x, w, h = ranks(d.x_m.to_numpy(), d.weight.to_numpy())
    c, el, lo, hi, iv = fit_c(x, w, h, t)
    print(
        f"{sp} advection: c={c}, minimizing interval=[{lo}, {hi}], CDF error={el}",
        flush=True,
    )
    assert len(iv) == 1
    best = None
    f_history = []
    grid_rough = []
    bounds = [K_RANGE, ETA_RANGE]
    for n in RES:
        dx = L / n

        @lru_cache(None)
        def evalat(k, g, n=n, dx=dx):
            u = field(n, t, k, g)
            return float(w @ np.square(cdf_grid(u, dx, x) - h))

        def loss(params):
            k, g = map(float, params)
            if not (K_RANGE[0] <= k <= K_RANGE[1] and ETA_RANGE[0] <= g <= ETA_RANGE[1]):
                return 1.0
            return evalat(k, g)

        if n == RES[0]:
            # Broad fixed grid. Neither the continuous fit nor a target quantile is used.
            for g in [
                0.05,
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.75,
                0.8,
                0.85,
                0.9,
                0.925,
                0.95,
                0.975,
                0.99,
                0.9999,
            ]:
                for k in np.r_[
                    0.01, 0.125, np.arange(0.25, 8.01, 0.25), 9.0, 10.0, 12.0, 14.0, 16.0
                ]:
                    grid_rough.append((k, g, loss([k, g])))
            pd.DataFrame(grid_rough, columns=["K", "eta", "weighted_CDF_loss"]).to_csv(
                p / "initial_scan.csv", index=False
            )
            seeds = []
            for k, g, _loss in sorted(grid_rough, key=lambda r: r[2]):
                if all(abs(k - s[0]) > 0.45 or abs(g - s[1]) > 0.04 for s in seeds):
                    seeds.append((k, g))
                if len(seeds) == 5:
                    break
        else:
            assert best is not None
            seeds = [best.x]
        candidates = []
        for init in seeds:
            dk, dg = (0.09, 0.012) if n == RES[0] else (0.004, 0.0006)
            simplex = np.vstack([init, np.array(init) + [-dk, 0], np.array(init) + [0, -dg]])
            sol = minimize(
                loss,
                np.array(init),
                method="Nelder-Mead",
                bounds=bounds,
                options=dict(xatol=2e-7, fatol=2e-13, maxiter=180, initial_simplex=simplex),
            )
            assert sol.success
            candidates.append(sol)
        best = min(candidates, key=lambda r: r.fun)
        k, g = best.x
        v = field(n, t, k, g)
        steps = 2 * n
        # Full single-step replay on the coarse grids, grouped substeps on fine grids.
        blk = 1 if n <= 4096 else n // 256
        snaps, ratio = replay(n, t, k, g, blk)
        delta = np.abs(np.cumsum(snaps[-1] - v)).max()
        assert delta < 8.0e-8
        xp = shift_steps(t, c, steps)[:: steps // 4]
        assert len(xp) == 5
        assert abs(float(w @ np.square((x >= xp[-1]).astype(float) - h)) - el) < 1.0e-10
        ck = dict(
            species=sp,
            N=n,
            M=steps,
            dx_m=dx,
            dt_s=t / steps,
            ratio=ratio,
            block=blk,
            c=c,
            c_min=lo,
            c_max=hi,
            adv_end=xp[-1],
            K=k,
            eta=g,
            loss_adv=el,
            loss_F=best.fun,
            forward_evaluations=evalat.cache_info().currsize,
            replay_cdf_difference=delta,
        )
        print(
            f"{sp} Feller fit: n={n}, K={ck['K']}, eta={ck['eta']}, "
            f"CDF error={ck['loss_F']}, replay difference={ck['replay_cdf_difference']}",
            flush=True,
        )
        f_history.append(ck)
        pd.DataFrame(f_history).to_csv(p / "refinement.csv", index=False, float_format="%.15g")
        if n in [4096, RES[-1]]:
            np.savez_compressed(
                p / ("states_%d.npz" % n),
                X=np.arange(n + 1) * dx,
                time=np.arange(5) * t / 4,
                advection_m=xp,
                mass_F=snaps,
                outside=1.0 - snaps.sum(axis=1),
            )
    # Check outflow at the fitted parameters by doubling the domain at fixed resolution.
    wide = field(2 * n, t, k, g, L=2 * L, steps=steps)
    gap = max(abs(np.cumsum(wide[: n + 1]) - np.cumsum(v)))
    assert gap < 5.0e-8
    pd.DataFrame(
        dict(
            x=x,
            weight=w,
            empirical_midrank=h,
            F_A=(x >= xp[-1]).astype(int),
            F_F=cdf_grid(snaps[-1], dx, x),
        )
    ).to_csv(p / "fitted_points.csv", index=False, float_format="%.15g")
    return dict(
        species=sp,
        n=len(d),
        n_mothers=d[MOM].nunique(),
        time_s=t,
        c=c,
        c_min=lo,
        c_max=hi,
        adv_end=xp[-1],
        K=k,
        eta=g,
        loss_adv=el,
        loss_F=best.fun,
        wide_grid_max_error=gap,
    )


def fit_wind(archive, out):
    tube, wind = read_source(archive)
    out.mkdir(exist_ok=True, parents=True)
    tube.to_csv(out / "tube_times.csv", index=False)
    result = []
    for sp in SP:
        p = out / sp
        p.mkdir(exist_ok=True)
        d = obs_group(wind, sp)
        d.to_csv(p / "wind.csv", index=False, float_format="%.16g")
        dt = tube[tube.species == sp]
        t = float(dt.time_s.mean())
        result.append(fit_one(sp, d, t, p))
        pd.DataFrame(result).to_csv(out / "fits.csv", index=False, float_format="%.16g")


# Fourier inversion and simulated release checks
def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def fourier_check(x, t, K, g):
    # Independent check only, after the optimization has finished.
    a = K * t * math.cos(math.pi * g / 2)
    b = K * t * math.sin(math.pi * g / 2)

    def fn(v):
        if v == 0:
            return b / a / g
        return math.exp(-v) * math.sin(b * v / a - x * (v / a) ** (1 / g)) / (v * g)

    def regular(y):
        return 8 * y**7 * fn(y**8)

    return (
        0.5
        - quad(
            regular,
            0,
            36**0.125,
            points=[q**0.125 for q in [0.000001, 0.01, 0.08, 0.5, 1.0, 3.0, 7.0, 13.0, 19.0, 27.0]],
            epsabs=4e-10,
            epsrel=4e-10,
            limit=450,
        )[0]
        / math.pi
    )


def tracks(out):
    met = read(out / "fits.csv")
    report = []
    for i, sp in enumerate(SP):
        r = met.iloc[i]
        p = out / sp
        d = read(p / "wind.csv")
        T = r.time_s
        c = r.c
        K = r.K
        g = r.eta
        N = RES[-1]
        M = 2 * N
        orig = np.load(p / ("states_%d.npz" % N))
        # Transport 10,000 finite populations through four independent quarter steps.
        rng = np.random.default_rng([20261223, 599, i])
        n = len(d)
        U = np.maximum(orig["mass_F"][1], 0.0).cumsum()
        samples = np.zeros((10000, n), dtype=np.int32)
        mcgap = []
        for jj in range(1, 5):
            jump = np.searchsorted(U, rng.random(samples.shape), side="left").astype(np.int32)
            samples = np.minimum(N + 1, samples + jump)
            F = np.bincount(samples.ravel(), minlength=N + 2).cumsum()[:-1] / samples.size
            mcgap.append(max(abs(F - orig["mass_F"][jj].cumsum())))
        assert max(mcgap) < 0.003
        aobs = read(p / "fitted_points.csv")
        test = np.array([fourier_check(z, T, K, g) for z in aobs.x])
        ref = levy_stable.cdf(
            aobs.x.to_numpy(), g, 1, scale=(K * T * np.cos(np.pi * g / 2)) ** (1 / g)
        )
        check = max(abs(test - ref))
        assert check < 5.0e-7
        dif = max(abs(aobs.F_F.to_numpy() - test))
        assert dif < 0.0011
        assert np.allclose(aobs.F_A, (aobs.x >= shift_steps(T, c, M)[-1]).astype(int))
        el = aobs.weight @ (aobs.F_A - aobs.empirical_midrank) ** 2
        ef = aobs.weight @ (aobs.F_F - aobs.empirical_midrank) ** 2
        assert abs(el - r.loss_adv) < 1.0e-10 and abs(ef - r.loss_F) < 1.0e-10
        assert check < 5e-7 and max(mcgap) < 0.0015
        report.append(
            dict(species=sp, max_prob_delta=dif, check_fourier=check, mc_max_delta=max(mcgap))
        )
        print(
            f"{sp} validation: maximum CDF difference={dif}, "
            f"Fourier inversion error={check}, simulation error={max(mcgap)}",
            flush=True,
        )
    pd.DataFrame(report).to_csv(out / "checks.csv", index=False)


# Maternal resampling and upper-tail errors
BASERNG = 20261223
N = 65536
M = 2 * N
dx = 6.4 / N


def rd(f):
    return pd.read_csv(f, float_precision="round_trip")


class NumericalCDF:
    """Evaluate the same Euler-Grunwald forward operator with coefficient extraction.
    Its one-step generating function is 1 - K*dt*((1-z)/dx)**eta.
    Its M-fold product is evaluated inside the unit circle. Weighted Fourier
    coefficients evaluate the interpolated cumulative mass directly at each x.
    Aliases are bounded by exp(-25)/(1-exp(-25)). The cut is extended as needed.
    """

    def __init__(self, x, T):
        self.x = x
        self.T = T
        self.maxharm = 0
        self.cache = {}
        self.nfft = 131072
        self.dt = T / M
        self.fallback = 0

    def basis(self, last):
        if last not in self.cache:
            n = self.nfft
            modes = np.arange(last, dtype=float)
            u = (-25.0 - 2j * np.pi * modes) / n
            h = -np.expm1(u)
            scale = (1 + np.exp(u)) / (2 * h)
            scale *= 2 / n
            scale[0] *= 0.5
            idx = self.x / dx
            a = np.floor(idx).astype(int)
            v = idx - a
            coefs = np.exp(-a[:, None] * u[None, :]) * scale[None, :]
            coefs *= 1 + v[:, None] * np.expm1(-u)[None, :]
            self.cache[last] = (np.log(h / dx), np.ascontiguousarray(coefs))
        return self.cache[last]

    def eval(self, par):
        rate, eta = par
        for stop in (640, 1280, 2560, 5120, 10240):
            D, W = self.basis(stop)
            y = (self.dt * np.exp(rate)) * np.exp(eta * D)
            if abs(1 - y[-1]) ** M < 1.0e-21:
                break
        else:
            self.fallback += 1

            def pred(a, b):
                v = field(N, self.T, np.exp(a), b)
                return cdf_grid(v, dx, self.x)

            E = 1e-6
            return pred(rate, eta), np.column_stack(
                (
                    (pred(rate + E, eta) - pred(rate - E, eta)) / (2 * E),
                    (pred(rate, eta + E) - pred(rate, eta - E)) / (2 * E),
                )
            )
        self.maxharm = max(self.maxharm, stop)
        U = np.exp(M * np.log1p(-y))
        der = -M * y * U / (1 - y)
        F = (W @ np.column_stack((U, der, der * D))).real
        return F[:, 0], F[:, 1:]


def ffit(engine, wt, y, guess):
    mult = np.sqrt(wt)

    def loss(z):
        F, J = engine.eval(z)
        loss.J = J * mult[:, None]
        return (F - y) * mult

    res = least_squares(
        loss,
        guess,
        jac=lambda _z: loss.J,
        bounds=([np.log(K_RANGE[0]), ETA_RANGE[0]], [np.log(K_RANGE[1]), ETA_RANGE[1]]),
        x_scale="jac",
        gtol=1e-9,
        ftol=2.0e-11,
        xtol=1.0e-9,
        max_nfev=100,
    )
    assert res.success, res.message
    k, g = np.exp(res.x[0]), res.x[1]
    F = engine.eval(res.x)[0]
    assert abs(res.cost * 2 - wt @ (F - y) ** 2) < 1e-11
    return k, g, F, 2 * res.cost


def bootstrap_wind(inp, out, B):
    out.mkdir(exist_ok=True, parents=True)
    fits = rd(inp / "fits.csv")
    info = []
    for s, sp in enumerate(SP):
        d = rd(inp / sp / "wind.csv")
        r = fits.iloc[s]
        t = r.time_s
        x, ii = np.unique(d.x_m, return_inverse=True)
        ref = rd(inp / sp / "fitted_points.csv")
        assert r.species == sp and len(x) == len(ref) and np.max(abs(x - ref.x)) < 1.0e-12
        w0 = np.bincount(ii, weights=d.weight)
        assert abs(sum(w0) - 1) < 1e-12
        gen = NumericalCDF(x, t)
        guess = (np.log(r.K), r.eta)
        F, J = gen.eval(guess)
        delta = np.max(abs(F - ref.F_F))
        print(f"{sp}: maximum CDF difference at fitted parameters={delta}", flush=True)
        assert delta < 2e-8
        # Derivative check independent of the accelerated representation.
        for i in range(2):
            q = np.array(guess)
            E = 1.0e-5

            def fwd(a, t=t, x=x):
                return cdf_grid(field(N, t, np.exp(a[0]), a[1]), dx, x)

            perturb = np.eye(2)[i] * E
            numerical = (fwd(q + perturb) - fwd(q - perturb)) / (2 * E)
            assert np.max(abs(numerical - J[:, i])) < 4.0e-5
        cv = np.r_[
            0.0,
            [brentq(lambda c, t=t, a=a: shift_steps(t, c, 2048)[-1] - a, 0.0, 16.0) for a in x],
            16.0,
        ]
        DA = (
            x[None, :]
            >= np.array([shift_steps(t, c, 2048)[-1] for c in 0.5 * (cv[1:] + cv[:-1])])[:, None]
        ).astype(float)
        ww = np.zeros((B + 1, len(x)))
        ww[0] = w0
        rng = np.random.default_rng([BASERNG, 320, s])
        for origin in ("F", "G"):
            ids = np.unique(d.loc[d.origin == origin, "Plant ID"])
            n = len(ids)
            unit = np.array(
                [np.bincount(ii[d["Plant ID"] == mom], minlength=len(x)) for mom in ids],
                dtype=float,
            )
            unit /= unit.sum(axis=1)[:, None]
            freq = rng.multinomial(n, np.repeat(1 / n, n), size=B)
            ww[1:] += 0.5 * freq @ unit / n
        assert np.max(abs(ww.sum(axis=1) - 1)) < 1e-12
        hs = ww.cumsum(axis=1) - 0.5 * ww
        ret = []
        worst = 0.0
        gaps = []
        for j, (w, h) in enumerate(zip(ww, hs)):
            ak = (DA - h) ** 2 @ w
            sols = np.flatnonzero(ak <= ak.min() + 5e-13)
            cl, ch = cv[sols[0]], cv[sols[-1] + 1]
            c = 0.5 * (cl + ch)
            assert (
                abs((w @ ((x >= shift_steps(t, c, 2048)[-1]).astype(float) - h) ** 2) - ak.min())
                < 5.0e-12
            )
            k, g, p, ll = ffit(gen, w, h, guess)
            if j == 0:
                assert abs(k - r.K) < 2e-5 and abs(g - r.eta) < 3e-6
                assert abs(c - r.c) < 1e-8 and abs(ll - r.loss_F) < 2e-8
                k, g, p, ll = r.K, r.eta, ref.F_F.to_numpy(), r.loss_F
            # A second start for all replicates.
            if j > 0:
                k1, g1, p1, ll1 = ffit(gen, w, h, (guess[0] - 0.035, 0.9))
                gaps.append(abs(ll - ll1))
                if ll1 < ll:
                    k, g, p, ll = k1, g1, p1, ll1
            qindex = np.searchsorted(w.cumsum() + 1e-13, 0.9, side="left")
            assert w[qindex] > 0
            obs = float(w[qindex + 1 :].sum())
            pred = 1.0 - p[qindex]
            ret.append(
                [
                    sp,
                    j,
                    c,
                    cl,
                    ch,
                    k,
                    g,
                    (k * t) ** (1.0 / g),
                    float(ak.min()),
                    ll,
                    x[qindex],
                    obs,
                    pred,
                    pred - obs,
                    float(shift_steps(t, c, 2048)[-1] > x[qindex]),
                ]
            )
            if j and j % 250 == 0:
                print(f"{sp}: bootstrap replicate {j} of {B}", flush=True)
        frame = pd.DataFrame(
            ret,
            columns=[
                "species",
                "replicate",
                "c",
                "c_low",
                "c_high",
                "K",
                "eta",
                "q",
                "loss_adv",
                "loss_F",
                "x90",
                "observed",
                "feller",
                "bias",
                "advection",
            ],
        )
        selected = np.unique(
            np.r_[
                np.linspace(0, B, min(B + 1, 11)).astype(int),
                frame[["K", "eta", "bias", "q"]].idxmin(),
                frame[["K", "eta", "bias", "q"]].idxmax(),
            ]
        )
        for j in selected:
            rr = frame.iloc[int(j)]
            fv = cdf_grid(field(N, t, rr.K, rr.eta), dx, x)
            fast = gen.eval((np.log(rr.K), rr.eta))[0]
            worst = max(worst, max(abs(fv - fast)))
            assert abs(ww[j] @ (fv - hs[j]) ** 2 - rr.loss_F) < 1.0e-8
        assert worst < 1.0e-8 and frame.advection.sum() == 0
        print(
            f"{sp} bootstrap: maximum CDF difference={worst}, maximum loss gap={max(gaps)}, "
            f"maximum harmonics={gen.maxharm}, fallback evaluations={gen.fallback}",
            flush=True,
        )
        frame.to_csv(out / (sp + ".csv"), index=False, float_format="%.15g")
        row = {"species": sp, "B": B, "max_CDF_diff": worst, "gap": max(gaps)}
        for name in frame.columns[2:]:
            y = frame[name].to_numpy()
            a, b = np.percentile(y[1:], [2.5, 97.5], method="linear")
            row.update({name: y[0], name + "_lo": a, name + "_hi": b})
        info.append(row)
        pd.DataFrame(info).to_csv(out / "bootstrap.csv", index=False)
        print(
            f"{sp}: x90={row['x90']:.6f} m, observed fraction={row['observed']:.6f}, "
            f"Feller fraction={row['feller']:.6f}, excess={row['bias']:.6f}, "
            f"95% bootstrap range=[{row['bias_lo']:.6f}, {row['bias_hi']:.6f}]",
            flush=True,
        )


# Whole-mother prediction within each origin
class MotherSample:
    """One empirical distance distribution per mother, grouped by origin."""

    def __init__(self, d, T):
        self.T = T
        self.mid = d[MOM].to_numpy()
        self.x, ii = np.unique(d.x_m.to_numpy(), return_inverse=True)
        self.x = self.x.astype(float)
        self.m = sorted(set(self.mid))
        self.engine = NumericalCDF(self.x, T)
        self.fit_counts = Counter()
        self.H = np.array(
            [np.bincount(ii[self.mid == p], minlength=len(self.x)) for p in self.m], float
        )
        self.H /= self.H.sum(1, keepdims=True)
        self.ind = {o: np.array([j for j, u in enumerate(self.m) if u[0] == o]) for o in "FG"}
        self.P = np.zeros(len(self.m), float)
        for ind in self.ind.values():
            self.P[ind] = 0.5 / len(ind)
        assert abs(self.P.sum() - 1) < 1.0e-12
        self.ww = self.P @ self.H

    def draw(self, rng, n):
        wt = np.zeros((n, len(self.m)), float)
        for ind in self.ind.values():
            a = len(ind)
            wt[:, ind] = 0.5 * rng.multinomial(a, [1 / a] * a, size=n) / a
        assert np.allclose(wt.sum(1), 1.0)
        return wt @ self.H


def step_area(x, wt, h):
    """Midpoint of the training interval minimizing the step-CDF loss."""
    mask = wt > 0
    xi = x[mask]
    wi = wt[mask]
    hi = h[mask]
    loss = (((xi[:, None] >= xi[None, :]).T.astype(float) - hi) ** 2) @ wi
    loss = np.r_[loss, float(wi @ (hi**2))]
    accept = np.where(loss <= loss.min() + 2.0e-13)[0]
    cuts = np.r_[0.0, xi, 16.0]
    center = float((cuts[accept[0]] + cuts[accept[-1] + 1]) / 2.0)
    assert abs(np.sum(wi * ((xi >= center) - hi) ** 2) - loss.min()) < 2.0e-11
    return center


def endpoint_scores(x, wt, cdf, center, x90, tail):
    rank = wt.cumsum() - 0.5 * wt
    adv = float(wt @ ((x >= center) - rank) ** 2)
    feller = float(wt @ (cdf - rank) ** 2)
    observed = wt[x > x90].sum()
    return dict(
        A=adv,
        F=feller,
        gain=adv - feller,
        x90=x90,
        obs_gt90=observed,
        adv_gt90=float(center > x90),
        feller_gt90=tail,
        bias_pp=100 * (tail - observed),
    )


def split_score(sp, fold, tr, te, t, out):
    """Use the same grid refinement as the full-sample fits for each training set."""
    assert set(tr[MOM]).isdisjoint(te[MOM]) and set(tr[ID]).isdisjoint(te[ID])
    with TemporaryDirectory(dir=out) as tmp:
        par = fit_one(sp, tr, t, Path(tmp))
    xt, wt, _ = ranks(tr.x_m.to_numpy(), tr.weight.to_numpy())
    x90 = xt[np.searchsorted(wt.cumsum() + 1e-13, 0.90)]
    center = par["c"] * t
    mass = field(N, t, par["K"], par["eta"])
    x, w, _ = ranks(te.x_m.to_numpy(), te.weight.to_numpy())
    cdf = cdf_grid(mass, dx, x)
    tail = 1 - cdf_grid(mass, dx, np.array([x90]))[0]
    scores = endpoint_scores(x, w, cdf, center, x90, tail)
    return dict(
        species=sp,
        fold=fold,
        train_m=tr[MOM].nunique(),
        test_m=te[MOM].nunique(),
        train_n=len(tr),
        test_n=len(te),
        T=t,
        c=par["c"],
        K=par["K"],
        eta=par["eta"],
        **scores,
    )


def refit_endpoints(tr, te, aw, bw):
    assert abs(aw.sum() - 1.0) < 1.0e-12 and abs(bw.sum() - 1.0) < 1.0e-12
    h = aw.cumsum() - 0.5 * aw
    x = tr.x
    mid = step_area(x, aw, h)
    size = mid / tr.T
    guesses = [(np.log(size * 1.045), 0.94), (np.log(size * 1.09), 0.895)]
    candidates = []
    for start in guesses:
        tr.fit_counts["attempts"] += 1
        try:
            k, eta, P, f = ffit(tr.engine, aw, h, start)
            if np.isfinite(f):
                candidates.append((f, k, eta, P))
            else:
                tr.fit_counts["nonfinite"] += 1
        except (AssertionError, ValueError, FloatingPointError):
            tr.fit_counts["exceptions"] += 1
    if (
        len(candidates) < 2
        or max(c[0] for c in candidates) - min(c[0] for c in candidates) > 1.0e-8
    ):
        for g0, ratio in [(0.96, 1.02), (0.91, 1.06)]:
            tr.fit_counts["attempts"] += 1
            try:
                k, eta, P, f = ffit(tr.engine, aw, h, (np.log(size * ratio), g0))
                if np.isfinite(f):
                    candidates.append((f, k, eta, P))
                else:
                    tr.fit_counts["nonfinite"] += 1
            except (AssertionError, ValueError, FloatingPointError):
                tr.fit_counts["exceptions"] += 1
    assert len(candidates) >= 1, "No optimization start returned a finite loss for this refit."
    _loss, k, g, P = min(candidates, key=lambda z: z[0])
    assert np.all(np.isfinite(P)) and -2.0e-6 <= min(P) and max(P) <= 1.0 + 2.0e-6
    j = np.searchsorted(aw.cumsum() + 1e-13, 0.90)
    assert aw[j] > 0
    cdf = te.engine.eval((np.log(k), g))[0]
    return endpoint_scores(te.x, bw, cdf, mid, tr.x[j], 1 - P[j])


def both_directions(sp, j, p, q, w, v):
    for fold, a, b, x, y in [("forward", p, q, w, v), ("reverse", q, p, v, w)]:
        yield dict(species=sp, draw=j, fold=fold, **refit_endpoints(a, b, x, y))


def holdout_wind(source, out):
    """Alternate mothers in numeric order within origin, then exchange training and test sets."""
    out.mkdir(exist_ok=True, parents=True)
    tube, wind = read_source(source)
    boot, randomized, folds, summary = [], [], [], []
    for i, sp in enumerate(SP):
        sub = wind[wind.Species == sp]
        t = float(tube.loc[tube.species == sp, "time_s"].mean())
        mothers = set(sub[MOM])
        origin = [sorted([m for m in mothers if m[0] == o], key=lambda m: int(m[1:])) for o in "FG"]
        first = {m for ids in origin for m in ids[::2]}
        a, b = [obs_group(sub[sub[MOM].isin(ids)], sp) for ids in (first, mothers - first)]
        assert len(a) + len(b) == len(sub)
        scores = pd.DataFrame(
            [split_score(sp, "forward", a, b, t, out), split_score(sp, "reverse", b, a, t, out)]
        )
        folds.append(scores)

        # Use the finest-grid CDF and its derivatives for refitting in resamples.
        p, q = MotherSample(a, t), MotherSample(b, t)
        check = pd.DataFrame(both_directions(sp, 0, p, q, p.ww, q.ww))
        assert np.max(abs(check.F - scores.F)) < 1e-6 and np.max(abs(check.A - scores.A)) < 1e-9
        rng = np.random.default_rng([20261226, 31, i])
        reps = 1000
        w, v = p.draw(rng, reps), q.draw(rng, reps)
        bs = []
        for j in range(reps):
            bs.extend(both_directions(sp, j + 1, p, q, w[j], v[j]))
        boot.extend(bs)
        fit_counts = p.fit_counts + q.fit_counts
        paired = pd.DataFrame(bs).groupby("draw")[["gain", "bias_pp"]].mean()
        lo, hi = np.quantile(paired.gain, [0.025, 0.975])
        bias_lo, bias_hi = np.quantile(paired.bias_pp, [0.025, 0.975])

        # Reassign mothers without replacement, keeping both origin-specific sizes.
        rng = np.random.default_rng([20261226, 32, i])
        splits = []
        for j in range(100):
            left = {m for ids in origin for m in rng.permutation(ids)[::2]}
            assert len(first) == len(left)
            p, q = [MotherSample(sub[sub[MOM].isin(ids)], t) for ids in (left, mothers - left)]
            splits.extend(both_directions(sp, j + 1, p, q, p.ww, q.ww))
            fit_counts.update(p.fit_counts)
            fit_counts.update(q.fit_counts)
        randomized.extend(splits)
        diffs = pd.DataFrame(splits).groupby("draw").gain.mean()
        summary.append(
            dict(
                species=sp,
                A=scores.A.mean(),
                F=scores.F.mean(),
                gain=scores.gain.mean(),
                lo=lo,
                hi=hi,
                bias_pp=scores.bias_pp.mean(),
                bias_lo=bias_lo,
                bias_hi=bias_hi,
                reduction_pct=100 * scores.gain.mean() / scores.A.mean(),
                random_wins=(diffs > 0).sum(),
                random_splits=len(diffs),
                random_min=diffs.min(),
                random_max=diffs.max(),
            )
        )
        print(
            f"{sp} maternal holdout: mean CDF error reduction={scores.gain.mean()}, "
            f"95% bootstrap range=[{lo}, {hi}]",
            flush=True,
        )
        failed = fit_counts["exceptions"] + fit_counts["nonfinite"]
        print(
            f"{sp} refits: {fit_counts['attempts']} optimization starts, {failed} failed "
            f"({fit_counts['exceptions']} exceptions, {fit_counts['nonfinite']} nonfinite losses)",
            flush=True,
        )
    for name, frame in [
        ("summary", pd.DataFrame(summary)),
        ("folds", pd.concat(folds)),
        ("bootstrap", pd.DataFrame(boot)),
        ("random_splits", pd.DataFrame(randomized)),
    ]:
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.15g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="Original code appendix ZIP from the wind-tunnel study"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/wind"),
        help="Output directory (default: %(default)s)",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Run only the whole-mother holdouts and paired resampling.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to enable numerical checks.")
    if not args.input.is_file():
        parser.error(f"Missing input file {args.input}. See README.txt for the data source.")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.holdout:
        holdout_wind(args.input, args.out / "holdout")
        print("Held-out scores:", args.out / "holdout")
        return
    fit_wind(args.input, args.out)
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        tracks(args.out)
    bootstrap_wind(args.out, args.out / "bootstrap", 1000)
    print("Wind-tunnel fits and bootstrap intervals:", args.out)


if __name__ == "__main__":
    main()
