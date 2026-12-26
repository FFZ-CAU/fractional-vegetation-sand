"""Front speeds and moving-habitat tracking (Section 4.2 and S7.1-S7.3).

The fitted-order and classical cases use the same reaction parameters.
In a uniform habitat, match the classical front to each fractional front
by scaling both diffusivities together at fixed advection. Then restore
the moving habitat and measure long-term tracking and extinction."""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

# Set the thread limits before importing the numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from numba import njit
from scipy.fft import dct, idct, irfft, rfft

# Local reaction step


@njit(inline="always")
def rates(v, s, k, e, m):
    return (
        0.06 * v * (1.0 - v / 100.0) - 0.01 * s * v / (e + v),
        k - 0.018 * s + m * v * (1.0 - v / 200.0),
    )


@njit(cache=True, nogil=True)
def reaction_step(y, dt, k0, e, m, rk4):
    """Advance the local reactions in place. A length-one k0 means uniform forcing."""
    v = y[0].ravel()
    s = y[1].ravel()
    for i in range(v.size):
        x, z = v[i], s[i]
        k = k0[i] if k0.size > 1 else k0[0]
        a, b = rates(x, z, k, e, m)
        if rk4:
            c, d = rates(x + dt * 0.5 * a, z + dt * 0.5 * b, k, e, m)
            u, w = rates(x + dt * 0.5 * c, z + dt * 0.5 * d, k, e, m)
            f, g = rates(x + dt * u, z + dt * w, k, e, m)
            a, b = (a + 2 * (c + u) + f) / 6, (b + 2 * (d + w) + g) / 6
        v[i], s[i] = x + dt * a, z + dt * b


# Transport parameters and tracking criteria

DIFF = (0.010, 0.015)
KREF = 0.8884
ETA = 0.90
SETTINGS = ("calm", "down")
MODELS = ("local", "AB", "AV", "matchAB", "matchAV")
CASES = tuple(f"{m}:{d}:1" for d in SETTINGS for m in MODELS)
VSTAR = float(max(np.roots([0.108 / 100 - 0.07 / 200, 0.07 - 0.108 * 0.88, 1.35 - 1.296])))
SSTAR = 6 * (12 + VSTAR) * (1 - VSTAR / 100)


def write(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# AB and AV label parameter sets of order 1.87 and 1.62, respectively.
# The fitted radial scales s_D and s_R use metres (Table 1).
RADIAL = {
    "AB": {"order_v": 1.87084808638523, "s_D": 0.328719829218915, "s_R": 0.291155587761822},
    "AV": {"order_v": 1.62268046023212, "s_D": 0.344354545207446, "s_R": 0.277313319691012},
}
# The vegetation fit uses the median wind-tunnel order. The sand fit uses the field transect.
# The time units (seconds for vegetation, days for sand) cancel in each K/c ratio.
# Both fitted orders are dimensionless.
WIND = {
    "V": {"eta": 0.952444994802495, "c": 3.383455694507575, "K": 3.538456612155827},
    "S": {"eta": 0.8909088372647955, "c": 2.5590373327462004, "K": 2.1830249533161608},
}


@dataclass(frozen=True)
class Law:
    gv: float
    gs: float
    dv: float
    ds: float
    ev: float
    es: float
    kv: float
    ks: float
    direction: int

    def losses(self, k):
        """Negative of the laboratory-frame transport symbol at k >= 0."""
        q = np.asarray(k)[None, :]
        g, e, d, a = (
            np.array(v)[:, None]
            for v in (
                (self.gv, self.gs),
                (self.ev, self.es),
                (self.dv, self.ds),
                (self.kv, self.ks),
            )
        )
        phi = e * np.pi / 2
        return d * q**g + a * q**e * (
            np.where(e == 1, 0, np.cos(phi)) + 1j * self.direction * np.sin(phi)
        )

    def rates(self, k, c=0):
        """Moving-frame symbol for a real FFT on an even grid."""
        z = 1j * c * k - self.losses(k)
        z[:, -1] = z[:, -1].real
        return z


def law(name, factor=1.0):
    if name not in CASES:
        raise ValueError(name)
    code, wind, _ = name.split(":")
    direction = int(wind == "down")
    adv = np.array(DIFF) * (0.5 * direction)
    if code == "local" or code.startswith("match"):
        if factor <= 0 or (code == "local" and factor != 1):
            raise ValueError((name, factor))
        return Law(2.0, 2.0, DIFF[0] * factor, DIFF[1] * factor, 1.0, 1.0, *adv, direction)
    if factor != 1:
        raise ValueError("Only the classical control can be rescaled.")
    row = RADIAL[code]
    g = row["order_v"]
    dv = DIFF[0] * row["s_R"] ** g / row["s_D"] ** 2
    ds = DIFF[1] * KREF ** (2 - g)
    coeff = []
    for speed, component in zip(adv, ("V", "S")):
        fit = WIND[component]
        ratio = fit["K"] / fit["c"]
        coeff.append(speed * ratio * KREF ** (fit["eta"] - ETA))
    return Law(g, g, dv, ds, ETA, ETA, *coeff, direction)


def window(n=1024, L=800):
    x = (np.arange(n) + 0.5) * (L / n) - L / 2
    w = 0.5 * (np.tanh((x + 60) / 6) - np.tanh((x - 60) / 6))
    initial = np.stack([VSTAR * w, SSTAR * w + (1 - w) * 1.65 / 0.018])
    return x, w, 1.65 - 0.30 * w, initial


def summarize(t, core, vmax, length):
    """Apply the 10,000-unit slope tests and the first extinction criterion."""
    idx = t >= t[-1] - 10000
    h = t[idx] - t[idx].mean()
    a, b = (float(h @ col[idx] / (h @ h)) for col in (core, length))
    ext = t[vmax < 1e-6]
    if vmax[-1] < 1e-6:
        state = "extinct"
    elif core[-1] > 0.6 and abs(a) < 2e-6 and abs(b) < 1e-4:
        state = "tracking"
    elif a < -2e-6 or b < -1e-4:
        state = "retreat"
    else:
        state = "marginal"
    return dict(
        last_time=t[-1],
        state=state,
        core=core[-1],
        length=length[-1],
        slope_core=a,
        slope_length=b,
        vmax=vmax[-1],
        extinction_time=ext[0] if len(ext) else "",
    )


# Uniform fronts and moving-habitat time series

DV, DS = DIFF


def react(y, dt, k0):
    reaction_step(y, dt, k0, 12.0, 0.07, True)


def uniform(r, L=None, dx=0.390625, dt=0.5, detail=False):
    # Without wind, an even extension recovers the spectral Neumann problem.
    # In wind the periodic strip has two fronts. Follow its right edge.
    calm = r.direction == 0
    if L is None:
        L = 800 if calm else 1600
    n = round(L / dx)
    x = (np.arange(n) + 0.5) * dx - L / 2
    k0 = np.full(n, 1.35)
    if calm:
        w = 0.5 * (1 - np.tanh(x / 5))
        k = np.pi * np.arange(n) / L
        H = np.exp(-0.5 * dt * r.losses(k).real)

        def fft(u):
            return dct(u, norm="ortho", overwrite_x=True)

        def ifft(u):
            return idct(u, norm="ortho", overwrite_x=True)
    else:
        w = 0.5 * (np.tanh((x + L / 4) / 5) - np.tanh((x - L / 4) / 5))
        k = 2 * np.pi * np.fft.rfftfreq(n, dx)
        H = np.exp(0.5 * dt * r.rates(k))

        def fft(u):
            return rfft(u, overwrite_x=True)

        def ifft(u):
            return irfft(u, overwrite_x=True)

    y = ifft(fft(np.stack([VSTAR * w, SSTAR * w + 75 * (1 - w)])) * H)
    F = H * H
    xs = []
    ts = []
    for j in range(1, round(3500 / dt) + 1):
        react(y, dt, k0)
        z = fft(y)
        if j * dt >= 1000 and j % round(50 / dt) == 0:
            v = ifft(z[0] * H[0])
            i = np.flatnonzero(v > VSTAR / 2)[-1]
            assert 0 < i < n - 1
            xs.append(x[i] + dx * (v[i] - VSTAR / 2) / (v[i] - v[i + 1]))
            ts.append(j * dt)
        z *= F
        y = ifft(z)
    slope, intercept = np.polyfit(ts, xs, 1)
    if not detail:
        return slope
    return dict(
        L=L,
        n=n,
        dt=dt,
        c_hom=slope,
        c_late=np.polyfit(ts[-31:], xs[-31:], 1)[0],
        rms=np.mean((np.array(xs) - intercept - slope * np.array(ts)) ** 2) ** 0.5,
    )


def match(job):
    name, target, u0 = job
    _, d, w = name.split(":")
    local = law("local:" + d + ":" + w)
    store = {1.0: u0}

    def val(a):
        if a not in store:
            assert a > 0
            store[a] = uniform(law("match" + name, a))
        return store[a] - target

    h = local.kv
    init = max(0.05, ((target - h) / (u0 - h)) ** 2)
    a = init
    for _ in range(9):
        err = val(a)
        if abs(err) < max(1e-10, abs(target) * 5e-8):
            break
        alt = min((v for v in store if v != a), key=lambda z: abs(z - a))
        a = max(0.02, a - err * (a - alt) / (store[a] - store[alt]))
    assert abs(val(a)) < max(1e-10, abs(target) * 1e-7)
    rec = dict(
        case="match" + name,
        source=name,
        target=target,
        c_hom=store[a],
        factor=a,
        dv=DV * a,
        ds=DS * a,
        absolute_error=abs(val(a)),
        iterations=len(store) - 1,
    )
    print(
        f"{name} matched front: multiplier={a}, absolute speed error={rec['absolute_error']}",
        flush=True,
    )
    return rec


def lengths(v, dx):
    a = v - 0.5 * VSTAR
    b = np.roll(a, -1)
    cut = (a > 0) != (b > 0)
    frac = np.maximum(a[cut], b[cut]) / abs(a[cut] - b[cut])
    return (a > 0).sum() * dx, dx * (((a > 0) & (b > 0)).sum() + frac.sum())


def trajectory(job):
    settings, r = job
    n, L, T = (int(settings[k]) for k in ("n", "L", "horizon"))
    dt, c = float(settings["dt"]), float(settings["c"])
    dx = L / n
    x, w, k0, initial = window(n, L)
    k = 2 * np.pi * np.fft.rfftfreq(n, dx)
    h = np.exp(0.5 * dt * r.rates(k, c))
    full = h * h
    samples, profiles = [], []
    capture = (
        n == 1024
        and settings["case"].split(":")[0] in ("local", "AB", "AV")
        and (settings["case"].split(":")[1], c) in (("calm", 0.0145), ("down", 0.018))
    )
    in_view = np.abs(x) < 90
    finished = False

    def sample(t, state):
        if not np.isfinite(state).all():
            raise ArithmeticError(settings["tag"])
        v = state[0]
        if capture and t <= 80000:
            profiles.append(v[in_view])
        if finished:
            return
        samples.append((t, v[w > 0.8].mean() / VSTAR, v.max() / VSTAR, lengths(v, dx)[1]))

    step_count, stride = round(T / dt), round(500 / dt)
    assert stride * dt == 500 and step_count % stride == 0
    sample(0, initial)
    y = irfft(rfft(initial) * h)
    for step in range(1, step_count + 1):
        react(y, dt, k0)
        z = rfft(y, overwrite_x=True)
        if step % stride == 0:
            time = round(step * dt)
            sample(time, irfft(z * h))
            # Record the full time axis of Fig. 11 even after the core series ends.
            finished = time >= 10000 and samples[-1][2] < 1e-8
            if finished and (not capture or time >= 80000):
                break
        y = irfft(z * full, overwrite_x=True)
    summary = dict(**settings, **summarize(*np.array(samples).T))
    return summary, samples, profiles


def plan():
    """Base and refinement sweeps. Each speed is in model length per time."""
    models = ("local", "AB", "AV")
    base = (
        ("calm", 0.0145, models),
        ("down", 0.0180, models),
        ("down", 0.0220, models + ("matchAV",)),
    )
    runs = []
    for wind, c, cases in base:
        for m in cases:
            for n, dt in ((1024, 1), (2048, 0.5)):
                if n == 2048 and c == 0.022 and m in ("local", "AB"):
                    continue
                case = f"{m}:{wind}:1"
                tag = f"{m}-{wind}-1_{c:.9f}_{n}_{dt:g}_800"
                horizon = 1500000
                runs.append(dict(tag=tag, case=case, c=c, n=n, dt=dt, L=800, horizon=horizon))
    return runs


def front(job):
    name, r = job
    return dict(case=name, **uniform(r, detail=True))


def refinement(job):
    name, r, test = job
    args = (
        dict(L=3200 if r.direction else 1600) if test == "domain" else dict(dx=0.1953125, dt=0.25)
    )
    return dict(case=name, test=test, **uniform(r, detail=True, **args))


def calculate(workers, records):
    records.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        laws = {s: law(s) for s in CASES if not s.startswith("match")}
        print("Computing uniform fronts and diffusivity multipliers.", flush=True)
        fronts = list(pool.map(front, laws.items()))
        write(records / "uniform.csv", fronts)
        speed = {r["case"]: r["c_hom"] for r in fronts}
        pairs = [
            (s, speed[s], speed["local:" + s.split(":", 1)[1]])
            for s in laws
            if not s.startswith("local")
        ]
        matches = list(pool.map(match, pairs))
        write(records / "matches.csv", matches)
        for r in matches:
            name = r["case"]
            laws[name] = law(name, r["factor"])
        write(records / "parameters.csv", [dict(case=s, **asdict(laws[s])) for s in CASES])
        trials = [(s, laws[s], t) for s in CASES for t in ("domain", "mesh")]
        write(records / "uniform_checks.csv", pool.map(refinement, trials))
        print(f"Integrating {len(plan())} moving-habitat trajectories.", flush=True)
        inputs = [(settings, laws[settings["case"]]) for settings in plan()]
        outcomes, fields = [], {}
        with (records / "series.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(("tag", "time", "core", "vmax", "length"))
            for j, (row, samples, profiles) in enumerate(pool.map(trajectory, inputs), 1):
                if profiles:
                    fields[row["tag"]] = np.stack(profiles)
                w.writerows((row["tag"], *a) for a in samples)
                outcomes.append(row)
                print(f"Trajectory {j} ({row['tag']}): {row['state']}", flush=True)
        write(records / "outcomes.csv", outcomes)
        assert len(fields) == 6
        np.savez_compressed(records / "vegetation_profiles.npz", **fields)


# Convergence, matched speeds and long-time classification

KEYS = ("local", "AB", "AV")
COLUMNS = ("classical", "fractional_187", "fractional_162")
LABELS = {"calm": "No prevailing wind", "down": "Downwind"}


def frame(path):
    return pd.read_csv(path, float_precision="round_trip")


def check_speeds(ref, out):
    props = frame(ref / "parameters.csv").set_index("case", verify_integrity=True)
    uniform = frame(ref / "uniform.csv").set_index("case", verify_integrity=True)
    matches = frame(ref / "matches.csv").set_index("case", verify_integrity=True)
    compare = frame(ref / "uniform_checks.csv").set_index(["case", "test"], verify_integrity=True)
    assert set(props.index) == set(CASES)
    assert set(matches.index) == {s for s in CASES if s.startswith("match")}
    assert set(uniform.index) == set(CASES) - set(matches.index)
    assert len(compare) == 2 * len(CASES)
    convergence = []
    for name in CASES:
        scale = matches.at[name, "factor"] if name in matches.index else 1.0
        parameters = asdict(law(name, scale))
        for k, value in parameters.items():
            np.testing.assert_allclose(props.at[name, k], value, rtol=1e-12, atol=1e-15)
        speed = (matches if name in matches.index else uniform).at[name, "c_hom"]
        row = dict(case=name)
        for test in ("domain", "mesh"):
            row["uniform_change_" + test] = abs(compare.at[(name, test), "c_hom"] - speed)
        convergence.append(row)
    conv = pd.DataFrame(convergence)
    conv.to_csv(out / "convergence.csv", index=False)
    table = []
    for d in SETTINGS:
        base = f"local:{d}:1"
        for code in ("AB", "AV"):
            target = f"{code}:{d}:1"
            matched = "match" + target
            match = matches.loc[matched]
            assert match.source == target
            assert abs(match.target - uniform.at[target, "c_hom"]) < 1e-12
            relative = abs(match.c_hom / match.target - 1)
            assert relative < 1e-7
            for k in ("dv", "ds"):
                assert abs(match[k] - props.at[matched, k]) < 1e-12
                assert abs(props.at[matched, k] / props.at[base, k] - match.factor) < 1e-12
            for k in ("kv", "ks"):
                assert props.at[matched, k] == props.at[base, k]
            table.append(
                [
                    LABELS[d],
                    props.at[target, "gv"],
                    uniform.at[base, "c_hom"],
                    match.target,
                    match.factor,
                    match.c_hom,
                    relative,
                ]
            )
    columns = [
        "setting",
        "gamma",
        "classical_speed",
        "fractional_speed",
        "lambda",
        "adjusted_classical_speed",
        "relative_error",
    ]
    pd.DataFrame(table, columns=columns).to_csv(out / "front_matching.csv", index=False)
    print("Verified all four uniform-habitat front-speed matches.")


def check_runs(ref, out):
    runs = frame(ref / "outcomes.csv").set_index("tag", verify_integrity=True)
    series = frame(ref / "series.csv").groupby("tag", sort=False)
    assert len(runs) == len(series) == len(plan())
    assert set(runs.index) == set(series.groups) == {job["tag"] for job in plan()}
    check, grid = [], {}
    for tag, row in runs.iterrows():
        assert row["case"] in CASES and row.L == 800
        assert (row.n, row["dt"]) in ((1024, 1), (2048, 0.5))
        assert tag == f"{row['case'].replace(':', '-')}_{row.c:.9f}_{row.n}_{row['dt']:g}_{row.L}"
        a = series.get_group(tag)
        t, core, vmax, length = a[["time", "core", "vmax", "length"]].to_numpy().T
        assert t[0] == 0 and np.all(np.diff(t) == 500)
        assert t[-1] <= row.horizon and np.isfinite([core, vmax, length]).all()
        _, w, _, _ = window(n=int(row.n), L=row.L)
        assert abs(core[0] - w[w > 0.8].mean()) < 1e-12
        result = summarize(t, core, vmax, length)
        assert result["state"] == row.state
        if row.state == "extinct":
            assert row.extinction_time == result["extinction_time"]
            assert vmax[-1] < 1e-8 or t[-1] == row.horizon
        else:
            assert t[-1] == row.horizon and pd.isna(row.extinction_time)
        for field in ("last_time", "core", "length", "slope_core", "slope_length", "vmax"):
            np.testing.assert_allclose(result[field], row[field], rtol=1e-8, atol=1e-12)
        check.append(dict(tag=tag, **result))
        grid[row["case"], row.c, row.n] = result
    pd.DataFrame(check).to_csv(out / "tracking.csv", index=False)
    delta, pairs = [], []
    for (name, c, n), trial in grid.items():
        if n == 2048:
            base = grid[name, c, 1024]
            assert trial["state"] == base["state"]
            assert trial["extinction_time"] == base["extinction_time"]
            if trial["state"] == "tracking":
                delta.append(abs(trial["core"] - base["core"]))
            pairs.append(
                dict(
                    case=name,
                    c=c,
                    state=trial["state"],
                    base=base["core"],
                    refined=trial["core"],
                    extinction=trial["extinction_time"],
                )
            )
    assert len(pairs) == 8
    print("Maximum change in core mean under refinement:", max(delta, default=0))
    pd.DataFrame(pairs).to_csv(out / "refinements.csv", index=False)
    table = []
    for d in SETTINGS:
        speeds = sorted({c for name, c, n in grid if name.split(":")[1] == d and n == 1024})
        for c in speeds:
            line = [LABELS[d], f"{c:.4f}"]
            for key in KEYS:
                r = grid[f"{key}:{d}:1", c, 1024]
                if r["state"] == "tracking":
                    line.append(f"{r['core']:.4f}")
                elif r["state"] != "extinct":
                    line.append(r["state"])
                else:
                    line.append(f"E({r['extinction_time'] / 1000:g})")
            table.append(line)
    pd.DataFrame(table, columns=["setting", "c", *COLUMNS]).to_csv(
        out / "TableS11.csv", index=False
    )
    matched = grid["matchAV:down:1", 0.022, 1024]
    pd.DataFrame(
        [[LABELS["down"], 0.022, "fractional_162", matched["state"], matched["core"]]],
        columns=["setting", "c", "front_speed_target", "state", "normalized_core_mean"],
    ).to_csv(out / "matched_tracking.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/tracking"),
        help="Output directory (default: %(default)s)",
    )
    parser.add_argument("--workers", type=int, default=1, help="Concurrent jobs (default: 1)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--settings", action="store_true", help="List simulation settings only (default)"
    )
    modes.add_argument(
        "--run", action="store_true", help="Compute uniform fronts and moving-habitat trajectories"
    )
    modes.add_argument(
        "--analyze",
        type=Path,
        metavar="RECORDS",
        help="Recompute summary tables from an existing records directory",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to enable numerical checks.")
    if args.workers < 1:
        parser.error("Choose a positive worker count.")
    if args.analyze is not None and not args.analyze.is_dir():
        parser.error("Choose a records directory generated by --run.")
    if args.run or args.analyze is not None:
        args.out.mkdir(exist_ok=True, parents=True)

    if args.run:
        records = args.out / "records"
        calculate(args.workers, records)
    elif args.analyze is not None:
        records = args.analyze
    else:
        print(f"Reference wavenumber={KREF}, directional order={ETA}")
        print(
            pd.DataFrame(
                [dict(case=s, **asdict(law(s))) for s in CASES if not s.startswith("match")]
            ).to_string(index=False)
        )
        print("Matched diffusivity factors are determined by the uniform fronts.")
        print(pd.DataFrame(plan()).drop(columns="tag").to_string(index=False))
        return
    check_speeds(records, args.out)
    check_runs(records, args.out)
    print("Front-speed matches and tracking outcomes written to", args.out)


if __name__ == "__main__":
    main()
