"""Critical modes, amplitude coefficients and pattern dynamics (Sections 3, 4.1 and S3-S6).

The default calculation uses the dispersion relation and amplitude equations.
The onset, prepared, random and all stages also integrate the PDEs. The tables
stage reads saved prepared states and regenerates Tables S5 and S9.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# Set the thread limits before importing the numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from numba import njit
from scipy.fft import irfft, irfft2, rfft, rfft2
from scipy.linalg import eigvals
from scipy.optimize import brentq, minimize, minimize_scalar

# Local reactions and transport parameters


@dataclass(frozen=True)
class ReactionParameters:
    beta: float = 0.06
    V_m: float = 100.0
    delta: float = 0.01
    e: float = 12.0
    k0: float = 1.2
    alpha: float = 0.018
    m: float = 0.07
    V0: float = 200.0

    @classmethod
    def supercritical(cls, **updates: float) -> "ReactionParameters":
        return replace(cls(e=24.0, m=0.16), **updates)

    def validate(self) -> None:
        values = (self.beta, self.V_m, self.delta, self.e, self.alpha, self.V0)
        if not all((math.isfinite(x) and x > 0 for x in values)):
            raise ValueError("beta, V_m, delta, e, alpha, and V0 must be positive")
        if not math.isfinite(self.k0) or not math.isfinite(self.m):
            raise ValueError("k0 and m must be finite")


@dataclass(frozen=True)
class TransportParameters:
    D11: float = 0.01
    D12: float = 0.0
    D22: float = 0.6
    phi: float = 2.0
    psi: float = 2.0
    theta_v: float = 0.0
    theta_s: float = 0.0

    def validate(self) -> None:
        if self.D11 < 0 or self.D22 < 0:
            raise ValueError("D11 and D22 must be non-negative")
        if not (1.0 < self.phi <= 2.0 and 1.0 < self.psi <= 2.0):
            raise ValueError("fractional orders must lie in (1, 2]")
        for order, skew, label in (
            (self.phi, self.theta_v, "theta_v"),
            (self.psi, self.theta_s, "theta_s"),
        ):
            limit = min(order, 2.0 - order)
            if abs(skew) > limit + 1e-12:
                raise ValueError(f"{label}={skew} violates |theta| <= {limit}")


@dataclass(frozen=True)
class TwoProcessTransportParameters:
    D_V: float
    D_S: float
    K_V: float
    K_S: float
    gamma: float
    eta: float
    theta: float

    def validate(self) -> None:
        coefficients = (self.D_V, self.D_S, self.K_V, self.K_S)
        if not all((math.isfinite(value) and value >= 0.0 for value in coefficients)):
            raise ValueError("D_V, D_S, K_V, and K_S must be finite and non-negative")
        if not 1.0 < self.gamma <= 2.0:
            raise ValueError("gamma must lie in (1, 2]")
        if not 0.0 < self.eta < 2.0 or self.eta == 1.0:
            raise ValueError("eta must lie in (0, 1) or (1, 2)")
        limit = min(self.eta, 2.0 - self.eta)
        if not math.isfinite(self.theta) or abs(self.theta) > limit + 1e-12:
            raise ValueError(f"theta={self.theta} violates |theta| <= {limit}")

    @classmethod
    def strict_feller(
        cls, *, D_V: float, D_S: float, K_V: float, K_S: float, gamma: float, eta: float
    ) -> "TwoProcessTransportParameters":
        if not 0.0 < eta < 1.0:
            raise ValueError("strict one-sided Feller requires 0 < eta < 1")
        result = cls(D_V, D_S, K_V, K_S, gamma, eta, eta)
        result.validate()
        return result

    def with_sand_mobility(self, mobility: float) -> "TwoProcessTransportParameters":
        if not math.isfinite(mobility) or mobility < 0.0:
            raise ValueError("mobility must be finite and non-negative")
        return replace(self, D_S=mobility * self.D_S, K_S=mobility * self.K_S)


def reaction_terms(
    V: np.ndarray | float, S: np.ndarray | float, p: ReactionParameters
) -> tuple[np.ndarray | float, np.ndarray | float]:
    p.validate()
    f = p.beta * V * (1.0 - V / p.V_m) - p.delta * S * V / (p.e + V)
    g = p.k0 - p.alpha * S + p.m * V * (1.0 - V / p.V0)
    return (f, g)


def coexistence_equilibria(p: ReactionParameters) -> list[tuple[float, float]]:
    p.validate()
    c0 = p.alpha * p.beta * p.e / p.delta - p.k0
    c1 = p.alpha * p.beta / p.delta * (1.0 - p.e / p.V_m) - p.m
    c2 = -p.alpha * p.beta / (p.delta * p.V_m) + p.m / p.V0
    roots = np.roots([c2, c1, c0]) if abs(c2) > 1e-15 else np.roots([c1, c0])
    out: list[tuple[float, float]] = []
    for root in roots:
        if abs(root.imag) > 1e-09 or root.real <= 0:
            continue
        V = float(root.real)
        S = p.beta / p.delta * (p.e + V) * (1.0 - V / p.V_m)
        if S > 0:
            out.append((V, float(S)))
    return sorted(out)


def upper_coexistence_equilibrium(p: ReactionParameters) -> tuple[float, float]:
    equilibria = coexistence_equilibria(p)
    if not equilibria:
        raise ValueError("no positive coexistence equilibrium exists")
    return equilibria[-1]


def jacobian(p: ReactionParameters, equilibrium: tuple[float, float] | None = None) -> np.ndarray:
    V, S = equilibrium if equilibrium is not None else upper_coexistence_equilibrium(p)
    J11 = p.beta * (1.0 - 2.0 * V / p.V_m) - p.delta * S * p.e / (p.e + V) ** 2
    J12 = -p.delta * V / (p.e + V)
    J21 = p.m * (1.0 - 2.0 * V / p.V0)
    J22 = -p.alpha
    return np.array([[J11, J12], [J21, J22]], dtype=float)


# Critical point of the symmetric system


def _determinant_symmetric(
    k: float, reaction: ReactionParameters, transport: TransportParameters
) -> float:
    J = jacobian(reaction)
    kp = k**transport.phi
    kq = k**transport.psi
    return float(
        transport.D11 * transport.D22 * k ** (transport.phi + transport.psi)
        - transport.D11 * J[1, 1] * kp
        - (transport.D22 * J[0, 0] - transport.D12 * J[1, 0]) * kq
        + np.linalg.det(J)
    )


def critical_d22_symmetric(
    reaction: ReactionParameters,
    transport: TransportParameters,
    d22_bounds: tuple[float, float] = (1e-05, 5.0),
    k_max: float = 5.0,
) -> dict[str, float]:
    if abs(transport.theta_v) > 1e-14 or abs(transport.theta_s) > 1e-14:
        raise ValueError("critical_d22_symmetric requires zero skewness")
    J = jacobian(reaction)
    det_j = float(np.linalg.det(J))
    if abs(transport.phi - transport.psi) < 1e-12:
        if J[0, 0] <= 0:
            raise ValueError("closed-form Turing threshold requires J11 > 0")
        radicand = J[1, 0] * (transport.D12 * J[0, 0] - transport.D11 * J[0, 1])
        if radicand < 0:
            raise ValueError("parameters do not satisfy the equal-order Turing radicand condition")
        d22 = ((math.sqrt(transport.D11 * det_j) + math.sqrt(radicand)) / J[0, 0]) ** 2
        kc = (det_j / (transport.D11 * d22)) ** (1.0 / (2.0 * transport.phi))
        return {"D22_T": float(d22), "kc": float(kc)}

    def minimum_for(d22: float) -> tuple[float, float]:
        candidate = replace(transport, D22=float(d22))
        result = minimize_scalar(
            lambda kval: _determinant_symmetric(float(kval), reaction, candidate),
            bounds=(1e-08, k_max),
            method="bounded",
            options={"xatol": 1e-11},
        )
        return (float(result.fun), float(result.x))

    lo, hi = d22_bounds
    flo, _ = minimum_for(lo)
    fhi, _ = minimum_for(hi)
    if flo <= 0 or fhi >= 0:
        raise ValueError("D22 bounds do not bracket the finite-wavenumber threshold")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fmid, _ = minimum_for(mid)
        if fmid > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-11:
            break
    d22 = 0.5 * (lo + hi)
    _, kc = minimum_for(d22)
    return {"D22_T": float(d22), "kc": float(kc)}


# Nonlinear derivatives and resonant projections


def nonlinear_derivatives(p: ReactionParameters) -> dict[str, float]:
    V, S = upper_coexistence_equilibrium(p)
    eV = p.e + V
    return {
        "a20": -2.0 * p.beta / p.V_m + 2.0 * p.e * p.delta * S / eV**3,
        "a11": -p.e * p.delta / eV**2,
        "a21": 2.0 * p.e * p.delta / eV**3,
        "a30": -6.0 * p.e * p.delta * S / eV**4,
        "b20": -2.0 * p.m / p.V0,
    }


def critical_eigenvector_ratios(
    p: ReactionParameters, t: TransportParameters, kc: float
) -> tuple[float, float]:
    J = jacobian(p)
    m11 = J[0, 0] - t.D11 * kc**t.phi
    m12 = J[0, 1] - t.D12 * kc**t.psi
    Phi = -m12 / m11
    Psi = -m11 / J[1, 0]
    return (float(Phi), float(Psi))


def _second_order_corrections(
    p: ReactionParameters, t: TransportParameters, kc: float
) -> dict[str, float]:
    J = jacobian(p)
    nl = nonlinear_derivatives(p)
    Phi, Psi = critical_eigenvector_ratios(p, t, kc)
    rx = nl["a20"] * Phi**2 + 2.0 * nl["a11"] * Phi
    ry = nl["b20"] * Phi**2
    det_j = float(np.linalg.det(J))
    X0 = (J[0, 1] * ry - J[1, 1] * rx) / det_j
    Y0 = (-J[0, 0] * ry + J[1, 0] * rx) / det_j

    def solve(multiplier: float) -> tuple[float, float]:
        km = multiplier * kc
        m11 = J[0, 0] - t.D11 * km**t.phi
        m12 = J[0, 1] - t.D12 * km**t.psi
        m22 = J[1, 1] - t.D22 * km**t.psi
        determinant = m11 * m22 - m12 * J[1, 0]
        if multiplier == 2.0:
            rhs_x = 0.5 * nl["a20"] * Phi**2 + nl["a11"] * Phi
            rhs_y = 0.5 * nl["b20"] * Phi**2
        else:
            rhs_x = rx
            rhs_y = ry
        X = -(m22 * rhs_x - m12 * rhs_y) / determinant
        Y = -(m11 * rhs_y - J[1, 0] * rhs_x) / determinant
        return (float(X), float(Y))

    X2, Y2 = solve(2.0)
    Xm, Ym = solve(np.sqrt(3.0))
    right = np.array([Phi, 1.0])
    left_normalized = np.array([1.0, Psi]) / (Phi + Psi)
    projector = np.outer(right, left_normalized)
    critical_matrix = J - np.array(
        [[t.D11 * kc**t.phi, t.D12 * kc**t.psi], [0.0, t.D22 * kc**t.psi]]
    )
    forcing = np.array([rx, ry])
    resonant_stable = -np.linalg.solve(
        critical_matrix + projector, (np.eye(2) - projector) @ forcing
    )
    return {
        "X0": X0,
        "Y0": Y0,
        "X2": X2,
        "Y2": Y2,
        "Xm": Xm,
        "Ym": Ym,
        "XH": float(resonant_stable[0]),
        "YH": float(resonant_stable[1]),
    }


def cubic_projection(p: ReactionParameters, t: TransportParameters, kc: float) -> dict[str, float]:
    nl = nonlinear_derivatives(p)
    sec = _second_order_corrections(p, t, kc)
    Phi, _ = critical_eigenvector_ratios(p, t, kc)
    xi1 = (
        -(sec["X2"] + sec["X0"]) * (nl["a20"] * Phi + nl["a11"])
        - nl["a11"] * Phi * (sec["Y2"] + sec["Y0"])
        - 0.5 * nl["a30"] * Phi**3
        - 1.5 * nl["a21"] * Phi**2
    )
    xi2 = (
        -(sec["Xm"] + sec["X0"] + sec["XH"]) * (nl["a20"] * Phi + nl["a11"])
        - nl["a11"] * Phi * (sec["Ym"] + sec["Y0"] + sec["YH"])
        - nl["a30"] * Phi**3
        - 3.0 * nl["a21"] * Phi**2
    )
    eta1 = -(sec["X2"] + sec["X0"]) * nl["b20"] * Phi
    eta2 = -(sec["Xm"] + sec["X0"] + sec["XH"]) * nl["b20"] * Phi
    return {"xi1": float(xi1), "xi2": float(xi2), "eta1": float(eta1), "eta2": float(eta2)}


def amplitude_coefficients(
    p: ReactionParameters, t: TransportParameters
) -> dict[str, float | bool]:
    if abs(t.theta_v) > 1e-14 or abs(t.theta_s) > 1e-14:
        raise ValueError("stationary amplitude coefficients require zero skewness")
    critical = critical_d22_symmetric(p, t)
    d22_t, kc = (critical["D22_T"], critical["kc"])
    critical_transport = replace(t, D22=d22_t)
    Phi, Psi = critical_eigenvector_ratios(p, critical_transport, kc)
    nl = nonlinear_derivatives(p)
    cubic = cubic_projection(p, critical_transport, kc)
    denominator = -Psi * d22_t * kc**t.psi
    tau0 = (Phi + Psi) / denominator
    mu = (t.D22 - d22_t) / d22_t
    nu0 = nl["a20"] * Phi**2 + 2.0 * nl["a11"] * Phi + Psi * nl["b20"] * Phi**2
    nu = nu0 / denominator
    g1 = (cubic["xi1"] + Psi * cubic["eta1"]) / denominator
    g2 = (cubic["xi2"] + Psi * cubic["eta2"]) / denominator
    delta_g = g2 - g1
    total_g = g1 + 2.0 * g2
    mu1 = -(abs(nu) ** 2) / (4.0 * total_g) if abs(total_g) > 1e-15 else np.nan
    mu3 = abs(nu) ** 2 * g1 / delta_g**2 if abs(delta_g) > 1e-15 else np.nan
    mu4 = abs(nu) ** 2 * (2.0 * g1 + g2) / delta_g**2 if abs(delta_g) > 1e-15 else np.nan
    return {
        **critical,
        "Phi": Phi,
        "Psi": Psi,
        "tau0": float(tau0),
        "mu": float(mu),
        "nu": float(nu),
        "g1": float(g1),
        "g2": float(g2),
        "mu1": float(mu1),
        "mu3": float(mu3),
        "mu4": float(mu4),
        "supercritical": bool(g1 > 0 and g2 > g1),
    }


# Three-mode amplitudes and stationary branches


@dataclass(frozen=True)
class SymmetricThreeModeCoefficients:
    critical_mobility: float
    critical_sand_strength: float
    critical_wavenumber: float
    tau: float
    quadratic: float
    self_cubic: float
    cross_cubic: float
    right_ratio: float
    adjoint_ratio: float
    saddle_node: float
    stripe_stability_threshold: float
    hexagon_stability_threshold: float

    @property
    def cubic_sum(self) -> float:
        return float(self.self_cubic + 2.0 * self.cross_cubic)

    @property
    def standard_pattern_ordering(self) -> bool:
        return bool(
            self.tau > 0.0
            and self.self_cubic > 0.0
            and (self.cross_cubic > self.self_cubic)
            and (self.cubic_sum > 0.0)
        )


def symmetric_limit_coefficients(
    reaction: ReactionParameters, transport: TwoProcessTransportParameters
) -> SymmetricThreeModeCoefficients:
    if transport.D_S <= 0.0:
        raise ValueError("the symmetric sand strength D_S must be positive")
    reduced = TransportParameters(
        D11=transport.D_V,
        D12=0.0,
        D22=transport.D_S,
        phi=transport.gamma,
        psi=transport.gamma,
        theta_v=0.0,
        theta_s=0.0,
    )
    raw = amplitude_coefficients(reaction, reduced)
    critical_sand_strength = float(raw["D22_T"])
    return SymmetricThreeModeCoefficients(
        critical_mobility=critical_sand_strength / transport.D_S,
        critical_sand_strength=critical_sand_strength,
        critical_wavenumber=float(raw["kc"]),
        tau=float(raw["tau0"]),
        quadratic=float(raw["nu"]),
        self_cubic=float(raw["g1"]),
        cross_cubic=float(raw["g2"]),
        right_ratio=float(raw["Phi"]),
        adjoint_ratio=float(raw["Psi"]),
        saddle_node=float(raw["mu1"]),
        stripe_stability_threshold=float(raw["mu3"]),
        hexagon_stability_threshold=float(raw["mu4"]),
    )


# Dispersion and eigenvectors with both transport processes


@dataclass(frozen=True)
class CriticalMode:
    mobility: float
    kx: float
    ky: float
    eigenvalue: complex
    growth_rate: float
    omega: float

    @property
    def wavenumber(self) -> float:
        return float(math.hypot(self.kx, self.ky))


def transport_losses(
    kx: np.ndarray | float, ky: np.ndarray | float, transport: TwoProcessTransportParameters
) -> tuple[np.ndarray, np.ndarray]:
    transport.validate()
    kx_arr = np.asarray(kx, dtype=float)
    ky_arr = np.asarray(ky, dtype=float)
    q_gamma = (kx_arr * kx_arr + ky_arr * ky_arr) ** (transport.gamma / 2.0)
    phase = 0.5 * math.pi * transport.theta * np.sign(kx_arr)
    axial = np.abs(kx_arr) ** transport.eta * np.exp(1j * phase)
    zeta_v = transport.D_V * q_gamma + transport.K_V * axial
    zeta_s = transport.D_S * q_gamma + transport.K_S * axial
    return (np.asarray(zeta_v, dtype=complex), np.asarray(zeta_s, dtype=complex))


def dispersion_matrix_two_process(
    kx: float,
    ky: float,
    reaction: ReactionParameters,
    transport: TwoProcessTransportParameters,
    sand_mobility: float = 1.0,
) -> np.ndarray:
    if not math.isfinite(sand_mobility) or sand_mobility < 0.0:
        raise ValueError("sand_mobility must be finite and non-negative")
    J = jacobian(reaction)
    zeta_v, zeta_s = transport_losses(kx, ky, transport)
    return np.array(
        [
            [J[0, 0] - complex(zeta_v), J[0, 1]],
            [J[1, 0], J[1, 1] - sand_mobility * complex(zeta_s)],
        ],
        dtype=complex,
    )


def dispersion_eigenvalues_two_process(
    kx: np.ndarray | float,
    ky: np.ndarray | float,
    reaction: ReactionParameters,
    transport: TwoProcessTransportParameters,
    sand_mobility: float = 1.0,
) -> np.ndarray:
    if not math.isfinite(sand_mobility) or sand_mobility < 0.0:
        raise ValueError("sand_mobility must be finite and non-negative")
    J = jacobian(reaction)
    zeta_v, zeta_s = transport_losses(kx, ky, transport)
    a = J[0, 0] - zeta_v
    d = J[1, 1] - sand_mobility * zeta_s
    trace = a + d
    determinant = a * d - J[0, 1] * J[1, 0]
    root = np.sqrt(trace * trace - 4.0 * determinant + 0j)
    return np.stack(((trace + root) / 2.0, (trace - root) / 2.0), axis=-1)


def dominant_eigenvalue_two_process(
    kx: float,
    ky: float,
    reaction: ReactionParameters,
    transport: TwoProcessTransportParameters,
    sand_mobility: float = 1.0,
) -> complex:
    values = dispersion_eigenvalues_two_process(
        float(kx), float(ky), reaction, transport, sand_mobility
    )
    return complex(values[int(np.argmax(values.real))])


def dominant_mode_two_process(
    reaction: ReactionParameters,
    transport: TwoProcessTransportParameters,
    sand_mobility: float = 1.0,
    kx_max: float = 3.0,
    ky_max: float = 3.0,
    n_kx: int = 181,
    n_ky: int = 181,
) -> CriticalMode:
    if kx_max <= 0.0 or ky_max <= 0.0 or n_kx < 21 or (n_ky < 21):
        raise ValueError("invalid wavenumber search grid")
    kx = np.linspace(0.0, kx_max, n_kx)
    ky = np.linspace(0.0, ky_max, n_ky)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    values = dispersion_eigenvalues_two_process(KX, KY, reaction, transport, sand_mobility)
    growth = np.max(values.real, axis=-1)
    coarse_index = np.unravel_index(int(np.argmax(growth)), growth.shape)
    start = np.array([kx[coarse_index[0]], ky[coarse_index[1]]], dtype=float)

    def objective(point: np.ndarray) -> float:
        eig = dominant_eigenvalue_two_process(
            float(point[0]), float(point[1]), reaction, transport, sand_mobility
        )
        return -eig.real

    refined = minimize(
        objective,
        start,
        method="Powell",
        bounds=((0.0, kx_max), (0.0, ky_max)),
        options={"ftol": 1e-14, "xtol": 1e-12, "maxiter": 1000},
    )
    point = refined.x if refined.success else start
    eig = dominant_eigenvalue_two_process(
        float(point[0]), float(point[1]), reaction, transport, sand_mobility
    )
    return CriticalMode(
        mobility=float(sand_mobility),
        kx=float(point[0]),
        ky=float(point[1]),
        eigenvalue=eig,
        growth_rate=float(eig.real),
        omega=float(-eig.imag),
    )


def critical_sand_mobility_two_process(
    reaction: ReactionParameters,
    transport: TwoProcessTransportParameters,
    bounds: tuple[float, float],
    kx_max: float = 3.0,
    ky_max: float = 3.0,
    n_kx: int = 181,
    n_ky: int = 181,
    tolerance: float = 1e-09,
) -> CriticalMode:
    lo, hi = (float(bounds[0]), float(bounds[1]))
    if not 0.0 <= lo < hi:
        raise ValueError("bounds must satisfy 0 <= lower < upper")

    def mode(mobility: float) -> CriticalMode:
        return dominant_mode_two_process(
            reaction, transport, mobility, kx_max=kx_max, ky_max=ky_max, n_kx=n_kx, n_ky=n_ky
        )

    mode_lo = mode(lo)
    mode_hi = mode(hi)
    if mode_lo.growth_rate >= 0.0 or mode_hi.growth_rate <= 0.0:
        raise ValueError(
            "mobility bounds do not bracket the instability threshold: "
            f"growth(lower)={mode_lo.growth_rate:.6g}, growth(upper)={mode_hi.growth_rate:.6g}"
        )
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        mode_mid = mode(mid)
        if mode_mid.growth_rate > 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= tolerance * max(1.0, abs(mid)):
            break
    critical = mode(0.5 * (lo + hi))
    if critical.wavenumber <= 1e-08:
        raise ValueError("the bracketed crossing is homogeneous rather than finite-wavenumber")
    return critical


def critical_eigenvectors_two_process(
    reaction: ReactionParameters, transport: TwoProcessTransportParameters, critical: CriticalMode
) -> tuple[np.ndarray, np.ndarray]:
    matrix = dispersion_matrix_two_process(
        critical.kx, critical.ky, reaction, transport, critical.mobility
    )
    values, vectors = np.linalg.eig(matrix)
    index = int(np.argmin(np.abs(values - critical.eigenvalue)))
    right = vectors[:, index].astype(complex)
    right *= np.exp(-1j * np.angle(right[1]))
    right /= np.linalg.norm(right)
    adjoint_values, adjoint_vectors = np.linalg.eig(matrix.conj().T)
    adjoint_index = int(np.argmin(np.abs(adjoint_values - np.conj(critical.eigenvalue))))
    left = adjoint_vectors[:, adjoint_index].astype(complex)
    overlap = np.vdot(left, right)
    if abs(overlap) < 1e-12:
        raise np.linalg.LinAlgError("critical left and right eigenvectors are nearly orthogonal")
    left = left / np.conj(overlap)
    return (right, left)


# Complex amplitude equation for the traveling branch


@dataclass(frozen=True)
class ComplexCGLCoefficients:
    sigma: complex
    diffusion: np.ndarray
    cubic: complex
    group_velocity: np.ndarray
    right_eigenvector: np.ndarray
    left_eigenvector: np.ndarray
    mean_correction: np.ndarray
    second_harmonic_correction: np.ndarray

    @property
    def supercritical(self) -> bool:
        return bool(self.cubic.real > 0.0)

    @property
    def spectrally_localized(self) -> bool:
        eigenvalues = np.linalg.eigvalsh(self.diffusion.real)
        return bool(np.all(eigenvalues > 0.0))


def reaction_derivatives_two_process(reaction: ReactionParameters) -> dict[str, float]:
    V, S = upper_coexistence_equilibrium(reaction)
    eV = reaction.e + V
    return {
        "f_VV": -2.0 * reaction.beta / reaction.V_m + 2.0 * reaction.delta * S * reaction.e / eV**3,
        "f_VS": -reaction.delta * reaction.e / eV**2,
        "g_VV": -2.0 * reaction.m / reaction.V0,
        "f_VVV": -6.0 * reaction.delta * S * reaction.e / eV**4,
        "f_VVS": 2.0 * reaction.delta * reaction.e / eV**3,
    }


def _bilinear(w: np.ndarray, z: np.ndarray, derivatives: dict[str, float]) -> np.ndarray:
    return np.array(
        [
            derivatives["f_VV"] * w[0] * z[0] + derivatives["f_VS"] * (w[0] * z[1] + w[1] * z[0]),
            derivatives["g_VV"] * w[0] * z[0],
        ],
        dtype=complex,
    )


def _trilinear(
    w: np.ndarray, z: np.ndarray, y: np.ndarray, derivatives: dict[str, float]
) -> np.ndarray:
    first = derivatives["f_VVV"] * w[0] * z[0] * y[0] + derivatives["f_VVS"] * (
        w[0] * z[0] * y[1] + w[0] * z[1] * y[0] + w[1] * z[0] * y[0]
    )
    return np.array([first, 0.0], dtype=complex)


def _tracked_eigenvalue(
    kx: float,
    ky: float,
    reaction: ReactionParameters,
    transport: TwoProcessTransportParameters,
    critical: CriticalMode,
) -> complex:
    values = dispersion_eigenvalues_two_process(kx, ky, reaction, transport, critical.mobility)
    return complex(values[int(np.argmin(np.abs(values - critical.eigenvalue)))])


def complex_cgl_coefficients(
    reaction: ReactionParameters,
    transport: TwoProcessTransportParameters,
    critical: CriticalMode,
    derivative_step: float | None = None,
) -> ComplexCGLCoefficients:
    right, left = critical_eigenvectors_two_process(reaction, transport, critical)
    derivatives = reaction_derivatives_two_process(reaction)
    J = jacobian(reaction).astype(complex)
    omega = critical.omega
    mean_forcing = _bilinear(right, np.conj(right), derivatives)
    mean_correction = -np.linalg.solve(J, mean_forcing)
    second_forcing = _bilinear(right, right, derivatives)
    second_matrix = dispersion_matrix_two_process(
        2.0 * critical.kx, 2.0 * critical.ky, reaction, transport, critical.mobility
    ) + 2j * omega * np.eye(2)
    second_correction = -0.5 * np.linalg.solve(second_matrix, second_forcing)
    cubic_forcing = (
        _bilinear(right, mean_correction, derivatives)
        + _bilinear(np.conj(right), second_correction, derivatives)
        + 0.5 * _trilinear(right, right, np.conj(right), derivatives)
    )
    cubic = -complex(np.vdot(left, cubic_forcing))
    _, base_sand_loss = transport_losses(critical.kx, critical.ky, transport)
    parameter_matrix = np.array([[0.0, 0.0], [0.0, -complex(base_sand_loss)]], dtype=complex)
    sigma = critical.mobility * complex(np.vdot(left, parameter_matrix @ right))
    base_scale = max(1.0, abs(critical.kx), abs(critical.ky))
    step = float(derivative_step) if derivative_step is not None else 0.0002 * base_scale
    if step <= 0.0:
        raise ValueError("derivative_step must be positive")
    kx, ky = (critical.kx, critical.ky)
    lam0 = critical.eigenvalue
    lam_x_plus = _tracked_eigenvalue(kx + step, ky, reaction, transport, critical)
    lam_x_minus = _tracked_eigenvalue(kx - step, ky, reaction, transport, critical)
    lam_y_plus = _tracked_eigenvalue(kx, ky + step, reaction, transport, critical)
    lam_y_minus = _tracked_eigenvalue(kx, ky - step, reaction, transport, critical)
    hessian_xx = (lam_x_plus - 2.0 * lam0 + lam_x_minus) / step**2
    hessian_yy = (lam_y_plus - 2.0 * lam0 + lam_y_minus) / step**2
    lam_pp = _tracked_eigenvalue(kx + step, ky + step, reaction, transport, critical)
    lam_pm = _tracked_eigenvalue(kx + step, ky - step, reaction, transport, critical)
    lam_mp = _tracked_eigenvalue(kx - step, ky + step, reaction, transport, critical)
    lam_mm = _tracked_eigenvalue(kx - step, ky - step, reaction, transport, critical)
    hessian_xy = (lam_pp - lam_pm - lam_mp + lam_mm) / (4.0 * step**2)
    diffusion = -0.5 * np.array([[hessian_xx, hessian_xy], [hessian_xy, hessian_yy]], dtype=complex)
    omega_x_plus = -lam_x_plus.imag
    omega_x_minus = -lam_x_minus.imag
    omega_y_plus = -lam_y_plus.imag
    omega_y_minus = -lam_y_minus.imag
    group_velocity = np.array(
        [
            (omega_x_plus - omega_x_minus) / (2.0 * step),
            (omega_y_plus - omega_y_minus) / (2.0 * step),
        ],
        dtype=float,
    )
    return ComplexCGLCoefficients(
        sigma=sigma,
        diffusion=diffusion,
        cubic=cubic,
        group_velocity=group_velocity,
        right_eigenvector=right,
        left_eigenvector=left,
        mean_correction=mean_correction,
        second_harmonic_correction=second_correction,
    )


def uniform_amplitude_branch(
    coefficients: ComplexCGLCoefficients, mu: float
) -> dict[str, float | bool]:
    radial_drive = coefficients.sigma.real * float(mu)
    if coefficients.cubic.real == 0.0:
        amplitude_squared = np.nan
    else:
        amplitude_squared = radial_drive / coefficients.cubic.real
    exists = bool(amplitude_squared > 0.0)
    amplitude = float(np.sqrt(amplitude_squared)) if exists else float("nan")
    frequency_shift = (
        float(coefficients.cubic.imag * amplitude_squared - coefficients.sigma.imag * mu)
        if exists
        else float("nan")
    )
    return {
        "exists": exists,
        "amplitude": amplitude,
        "amplitude_squared": float(amplitude_squared),
        "frequency_shift": frequency_shift,
        "supercritical": coefficients.supercritical,
        "spectrally_localized": coefficients.spectrally_localized,
    }


# Critical mode and refinement checks


def complex_pair(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag)}


def vector_pairs(values: np.ndarray) -> list[dict[str, float]]:
    return [complex_pair(complex(value)) for value in np.ravel(values)]


def critical_for(reaction: ReactionParameters, transport: TwoProcessTransportParameters, grid: int):
    return critical_sand_mobility_two_process(
        reaction,
        transport,
        bounds=(0.2, 2.0),
        kx_max=2.0,
        ky_max=2.0,
        n_kx=grid,
        n_ky=grid,
        tolerance=2e-11,
    )


def directional_coefficients(output_dir):
    reaction = ReactionParameters.supercritical()
    transport = TwoProcessTransportParameters.strict_feller(
        D_V=0.01, D_S=0.15, K_V=0.001, K_S=0.075, gamma=1.5, eta=0.9
    )
    refinement_rows: list[dict[str, float | int | str | bool]] = []
    critical = None
    for grid in (101, 201, 401):
        critical = critical_for(reaction, transport, grid)
        coefficients = complex_cgl_coefficients(reaction, transport, critical)
        refinement_rows.append(
            {
                "kind": "critical_grid",
                "grid": grid,
                "derivative_step": "",
                "p_c": critical.mobility,
                "k_cx": critical.kx,
                "k_cy": critical.ky,
                "omega_c": critical.omega,
                "growth_rate": critical.growth_rate,
                "sigma_real": coefficients.sigma.real,
                "sigma_imag": coefficients.sigma.imag,
                "g_real": coefficients.cubic.real,
                "g_imag": coefficients.cubic.imag,
                "d_xx_real": coefficients.diffusion[0, 0].real,
                "d_yy_real": coefficients.diffusion[1, 1].real,
                "d_xy_real": coefficients.diffusion[0, 1].real,
                "group_x": coefficients.group_velocity[0],
                "group_y": coefficients.group_velocity[1],
            }
        )
    assert critical is not None
    coefficients_by_step = {}
    for step in (0.0004, 0.0002, 0.0001, 5e-05):
        coefficients = complex_cgl_coefficients(reaction, transport, critical, derivative_step=step)
        coefficients_by_step[step] = coefficients
        refinement_rows.append(
            {
                "kind": "derivative_step",
                "grid": 401,
                "derivative_step": step,
                "p_c": critical.mobility,
                "k_cx": critical.kx,
                "k_cy": critical.ky,
                "omega_c": critical.omega,
                "growth_rate": critical.growth_rate,
                "sigma_real": coefficients.sigma.real,
                "sigma_imag": coefficients.sigma.imag,
                "g_real": coefficients.cubic.real,
                "g_imag": coefficients.cubic.imag,
                "d_xx_real": coefficients.diffusion[0, 0].real,
                "d_yy_real": coefficients.diffusion[1, 1].real,
                "d_xy_real": coefficients.diffusion[0, 1].real,
                "group_x": coefficients.group_velocity[0],
                "group_y": coefficients.group_velocity[1],
            }
        )
    coefficients = coefficients_by_step[0.0001]
    matrix = dispersion_matrix_two_process(
        critical.kx, critical.ky, reaction, transport, critical.mobility
    )
    critical_eigenvalues = np.linalg.eigvals(matrix)
    critical_gap = abs(critical_eigenvalues[0] - critical_eigenvalues[1])
    second_matrix = dispersion_matrix_two_process(
        2.0 * critical.kx, 2.0 * critical.ky, reaction, transport, critical.mobility
    ) + 2j * critical.omega * np.eye(2)
    payload = {
        "reaction": reaction.__dict__,
        "transport_base": transport.__dict__,
        "critical": {
            "p_c": critical.mobility,
            "D_S_c": critical.mobility * transport.D_S,
            "K_S_c": critical.mobility * transport.K_S,
            "k_cx": critical.kx,
            "k_cy": critical.ky,
            "k_c": critical.wavenumber,
            "lambda_c": complex_pair(critical.eigenvalue),
            "omega_c": critical.omega,
            "phase_speed": critical.omega / critical.kx,
            "growth_rate": critical.growth_rate,
        },
        "cgl": {
            "sigma": complex_pair(coefficients.sigma),
            "diffusion_shape": list(coefficients.diffusion.shape),
            "diffusion": vector_pairs(coefficients.diffusion),
            "g": complex_pair(coefficients.cubic),
            "group_velocity": coefficients.group_velocity.tolist(),
            "right_eigenvector": vector_pairs(coefficients.right_eigenvector),
            "left_eigenvector": vector_pairs(coefficients.left_eigenvector),
            "h11": vector_pairs(coefficients.mean_correction),
            "h20": vector_pairs(coefficients.second_harmonic_correction),
            "supercritical": coefficients.supercritical,
            "spectrally_localized": coefficients.spectrally_localized,
            "mu_0p02_branch": uniform_amplitude_branch(coefficients, 0.02),
        },
        "nonresonance": {
            "critical_eigenvalue_gap": float(critical_gap),
            "minimum_abs_homogeneous_eigenvalue": float(
                np.min(np.abs(np.linalg.eigvals(jacobian(reaction))))
            ),
            "minimum_second_harmonic_singular_value": float(
                np.min(np.linalg.svd(second_matrix, compute_uv=False))
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(output_dir / "refinement.csv", refinement_rows)
    (output_dir / "coefficients.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


# Symmetric coefficients and critical circle


def write_rows(path: Path, rows: list[dict[str, float | int | str | bool]]) -> None:
    if not rows:
        raise ValueError(f"no rows available for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def symmetric_coefficients(full_theory_dir, output_dir):
    payload = json.loads((full_theory_dir / "coefficients.json").read_text(encoding="utf-8"))
    reaction = ReactionParameters(**payload["reaction"])
    full_transport = TwoProcessTransportParameters(**payload["transport_base"])
    coefficients = symmetric_limit_coefficients(reaction, full_transport)
    if not coefficients.standard_pattern_ordering:
        raise ValueError(
            "the no-Feller coefficient set does not support the standard triad ordering"
        )
    symmetric_transport = replace(full_transport, K_V=0.0, K_S=0.0, theta=0.0)
    independent = critical_sand_mobility_two_process(
        reaction,
        symmetric_transport,
        bounds=(0.7 * coefficients.critical_mobility, 1.3 * coefficients.critical_mobility),
        kx_max=1.4,
        ky_max=1.4,
        n_kx=121,
        n_ky=121,
        tolerance=2e-10,
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 181, endpoint=False)
    kx = coefficients.critical_wavenumber * np.cos(angles)
    ky = coefficients.critical_wavenumber * np.sin(angles)
    ring_values = dispersion_eigenvalues_two_process(
        kx, ky, reaction, symmetric_transport, coefficients.critical_mobility
    )
    ring_growth = np.max(ring_values.real, axis=-1)
    ring_frequency = -ring_values[
        np.arange(ring_values.shape[0]), np.argmax(ring_values.real, axis=-1)
    ].imag
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(
        output_dir / "critical_ring.csv",
        [
            {
                "angle": float(angle),
                "kx": float(kx_value),
                "ky": float(ky_value),
                "growth_rate": float(growth),
                "frequency": float(frequency),
            }
            for angle, kx_value, ky_value, growth, frequency in zip(
                angles, kx, ky, ring_growth, ring_frequency
            )
        ],
    )
    summary = {
        "reaction": payload["reaction"],
        "symmetric_limit": {
            "K_V": 0.0,
            "K_S": 0.0,
            "theta": 0.0,
            "D_V": full_transport.D_V,
            "D_S_base": full_transport.D_S,
            "gamma": full_transport.gamma,
        },
        "three_mode_coefficients": asdict(coefficients),
        "independent_critical_search": {
            "mobility": independent.mobility,
            "kx": independent.kx,
            "ky": independent.ky,
            "wavenumber": independent.wavenumber,
            "growth_rate": independent.growth_rate,
            "frequency": independent.omega,
        },
        "numerical_checks": {
            "critical_mobility_abs_difference": abs(
                independent.mobility - coefficients.critical_mobility
            ),
            "critical_wavenumber_abs_difference": abs(
                independent.wavenumber - coefficients.critical_wavenumber
            ),
            "maximum_ring_growth_spread": float(np.ptp(ring_growth)),
            "maximum_ring_frequency_abs": float(np.max(np.abs(ring_frequency))),
            "maximum_ring_neutral_residual": float(np.max(np.abs(ring_growth))),
        },
        "amplitude_equation": (
            "tau dA_j/dt = mu A_j + nu conj(A_k)conj(A_l) - [g1 |A_j|^2 + g2(|A_k|^2+|A_l|^2)]A_j"
        ),
        "mu_definition": "mu=(p-p_c)/p_c",
    }
    (output_dir / "coefficients.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# Time integration and spectral diagnostics


@njit(inline="always")
def rates(v, s, k, e, m):
    return (
        0.06 * v * (1.0 - v / 100.0) - 0.01 * s * v / (e + v),
        k - 0.018 * s + m * v * (1.0 - v / 200.0),
    )


@njit(cache=True, nogil=True)
def react(y, dt, k0, e, m, rk4):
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


seeds = (20261008, 20261009, 20261010, 20261011)


def cx(z):
    return complex(**z)


def configure(base):
    """Load coefficients in the parent process and in spawned workers."""
    global BASE, OUT, p, symdata, rx, tp, eq, pc, kc, K, DS, right, left, J
    BASE = Path(base)
    OUT = BASE / "dynamics"
    OUT.mkdir(parents=True, exist_ok=True)
    p = json.loads((BASE / "directional/coefficients.json").read_text())
    symdata = json.loads((BASE / "symmetric/coefficients.json").read_text())[
        "three_mode_coefficients"
    ]
    rx = ReactionParameters(**p["reaction"])
    tp = TwoProcessTransportParameters(**p["transport_base"])
    eq = np.array(upper_coexistence_equilibrium(rx))
    pc = p["critical"]["p_c"]
    kc = p["critical"]["k_cx"]
    K = symdata["critical_wavenumber"]
    DS = symdata["critical_sand_strength"]
    right, left = [
        np.array([cx(z) for z in p["cgl"][name + "_eigenvector"]]) for name in ("right", "left")
    ]
    J = jacobian(rx)


def process_pool(workers):
    return ProcessPoolExecutor(max_workers=workers, initializer=configure, initargs=(BASE,))


def steps(u, sym, dt, count, rk=True, late_frames=None):
    """Periodic IMEX Euler or Strang splitting with the local RK4 step."""
    h = np.exp(sym * dt / 2) if rk else 1
    g = h * h if rk else 1 / (1 - dt * sym)
    src = np.array([rx.k0])
    if rk:
        u = irfft2(rfft2(u) * h)
    else:
        u = np.array(u, order="C", copy=True)
    assert u.flags.c_contiguous and u.dtype == np.float64
    for j in range(count):
        react(u, dt, src, rx.e, rx.m, bool(rk))
        z = rfft2(u, overwrite_x=True)
        # Observe the completed Strang step without perturbing the integration.
        if late_frames is not None and (j + 1) % 200 == 0 and j + 1 < count:
            late_frames.append(irfft2(z * h)[0] - eq[0])
        z *= h if rk and j == count - 1 else g
        u = irfft2(z, overwrite_x=True)
    if not np.isfinite(u).all():
        raise ArithmeticError("Nonfinite PDE state")
    return u


def symmetric_symbol(n, mu):
    kx = 2 * np.pi * np.fft.fftfreq(n, (16 * np.pi / K) / n)
    ky = 2 * np.pi * np.fft.rfftfreq(n, (32 * np.pi / (np.sqrt(3) * K)) / n)
    return (
        -np.array([0.01, DS * (1 + mu)])[:, None, None]
        * (kx[:, None] ** 2 + ky[None, :] ** 2) ** 0.75
    )


def symbol(n, mu=0.02):
    k = kc * n * np.fft.fftfreq(n) / 8
    op = -np.stack(
        transport_losses(
            k[:, None], abs(k[None, : n // 2 + 1]), tp.with_sand_mobility(pc * (1 + mu))
        )
    )
    op[:, n // 2] = op[:, n // 2].real
    return op


def initial(n, seed):
    noise = np.random.default_rng(seed).uniform(-1, 1, (2, n, n))
    noise -= noise.mean(axis=(1, 2), keepdims=True)
    noise /= abs(noise).max(axis=(1, 2), keepdims=True)
    return eq[:, None, None] * (1 + 0.01 * noise)


def stationarity(a, b, rms):
    x, y = a - a.mean(), b - b.mean()
    u, v = abs(np.fft.fft2(x)), abs(np.fft.fft2(y))
    norm = np.linalg.norm
    change = norm(x - y) / norm(y)
    lower = norm(u - v) / norm(v)
    spread = np.ptp(rms) / np.mean(rms)
    tv = abs((u / norm(u)) ** 2 - (v / norm(v)) ** 2).sum() / 2
    return dict(
        change=change,
        shift_lower=lower,
        rms_range=spread,
        tv=tv,
        passed=bool(change < 0.01 and spread < 0.015 and tv < 0.02),
        peak_pair=2 * v.max() ** 2 / (v * v).sum(),
    )


def symmetric_run(job):
    mu, spacing, terminal, seed = job
    n, dt = 96, 0.5
    op = symmetric_symbol(n, mu)
    u = initial(n, seed)
    horizons = [terminal, 2 * terminal]
    times = sorted(set([4 * t // 5 for t in horizons] + horizons))
    rows, trace, saved = [], [], {}
    onset = None
    for t in range(0, horizons[-1] + 1, spacing):
        if t:
            u = steps(u, op, dt, int(spacing / dt), False)
        trace.append((t, u[0].std()))
        if onset is None and trace[-1][1] >= 0.02 * eq[0]:
            onset = t
            saved["onset"] = u[0].copy()
        if t in times:
            saved[str(t)] = u[0].copy()
        if t in horizons:
            start = 4 * t // 5
            a = stationarity(saved[str(start)], u[0], [r for b, r in trace if b >= start])
            power = abs(np.fft.fft2(u[0] - u[0].mean())) ** 2
            peak = np.unravel_index(power.argmax(), power.shape)
            hi = np.argsort(power.ravel())[-6:][::-1]
            modes = [
                tuple(int((i + n // 2) % n - n // 2) for i in np.unravel_index(j, power.shape))
                for j in hi
            ]
            rows.append(
                dict(
                    mu=mu,
                    seed=seed,
                    start=start,
                    end=t,
                    onset=onset,
                    peak_x=(peak[0] + n // 2) % n - n // 2,
                    peak_y=(peak[1] + n // 2) % n - n // 2,
                    modes=str(modes),
                    **a,
                )
            )
    label = f"radial_{mu:.2f}_{seed}"
    np.savez_compressed(OUT / (label + ".npz"), **saved, trace=np.asarray(trace))
    pd.DataFrame(rows).to_csv(OUT / (label + ".csv"), index=False)
    print(
        f"{label}: stationarity check={rows[-1]['passed']}, "
        f"shift lower bound={rows[-1]['shift_lower']}",
        flush=True,
    )
    return rows


def traveling_run(job):
    seed, dt = job
    n = 96
    op = symbol(n)
    u = initial(n, seed)
    trace = []
    saved = {}
    capture = dt == 0.125
    fields, late = [], []
    for t in range(0, 200001, 1000):
        if t:
            dense = late if capture and t > 192000 else None
            u = steps(u, op, dt, round(1000 / dt), late_frames=dense)
        if capture:
            fields.append(u[0] - eq[0])
            if t >= 192000:
                late.append(fields[-1])
            if t % 20000 == 0:
                print(f"Traveling wave: seed={seed}, t={t}", flush=True)
        z = np.fft.fft2(u, norm="forward")
        power = abs(z[0]) ** 2
        power[0, 0] = 0
        power /= power.sum()
        i, j = np.unravel_index(power.argmax(), power.shape)
        if i > n // 2:
            i, j = (-i) % n, (-j) % n
        rv, rs = abs(z[:, 8, 0] / right)
        trace.append(
            dict(
                t=t,
                rho_V=rv,
                rho_S=rs,
                phase=np.angle(np.vdot(left, z[:, 8, 0])),
                power8=power[8, 0] + power[-8, 0],
                transverse=power[:, 1:].sum(),
                peak_x=i,
                peak_y=j if j <= n // 2 else j - n,
            )
        )
        if t in [0, 10000, 40000, 200000]:
            saved[str(t)] = u.copy()
    if capture:
        raw = OUT / "waves"
        raw.mkdir(parents=True, exist_ok=True)
        assert len(fields) == 201 and len(late) == 321
        np.savez(
            raw / f"wave_{seed}.npz",
            fields=np.stack(fields),
            late=np.stack(late),
            kc=kc,
            Vstar=eq[0],
            seed=seed,
            eta=tp.eta,
            gamma=tp.gamma,
            dt=dt,
        )
    label = f"wave_{seed}_{dt:g}"
    x = pd.DataFrame(trace)
    x.to_csv(OUT / (label + ".csv"), index=False)
    np.savez_compressed(OUT / (label + ".npz"), **saved)
    row = traveling_summary(x, seed, dt)
    print(
        f"{label}: mode=({row['mode_x']}, {row['mode_y']}), "
        f"V amplitude={row['ampV']}, S amplitude={row['ampS']}, omega={row['omega']}, "
        f"power share={row['share']}, transverse fraction={row['transverse']}, "
        f"amplitude error={row['amplitude_error']}%, frequency error={row['frequency_error']}%",
        flush=True,
    )
    return row


def traveling_summary(x, seed, dt):
    """Use 30 amplitude samples and 40 phase samples after the initial record."""
    assert len(x) == 201 and np.array_equal(x.t.to_numpy(), np.arange(0, 200001, 1000))
    tail = x.tail(30)
    phase = x.tail(40)
    omega = -np.polyfit(phase.t, np.unwrap(phase.phase), 1)[0]
    sigma, g = (cx(p["cgl"][k]) for k in ("sigma", "g"))
    rho = np.sqrt(sigma.real * 0.02 / g.real)
    expected = p["critical"]["omega_c"] + g.imag * rho**2 - sigma.imag * 0.02
    i, j = int(x.peak_x.iloc[-1]), int(x.peak_y.iloc[-1])
    axial = i == 8 and j == 0
    ampV, ampS = tail.rho_V.mean(), tail.rho_S.mean()
    return dict(
        seed=seed,
        dt=dt,
        mode_x=i,
        mode_y=j,
        ampV=ampV if axial else np.nan,
        ampS=ampS if axial else np.nan,
        omega=omega if axial else np.nan,
        share=tail.power8.mean(),
        transverse=tail.transverse.mean(),
        amplitude_error=100 * max(abs(ampV / rho - 1), abs(ampS / rho - 1)) if axial else np.nan,
        frequency_error=100 * abs(omega / expected - 1) if axial else np.nan,
    )


def random_patterns(nworkers):
    jobs = [(0.02, 1000, 360000), (0.08, 300, 180000), (0.25, 120, 144000)]
    with process_pool(nworkers) as pool:
        rows = list(pool.map(symmetric_run, [(*a, b) for a in jobs for b in seeds[:3]]))
        pd.DataFrame([r for g in rows for r in g]).to_csv(OUT / "stationarity.csv", index=False)
        rows = list(pool.map(traveling_run, [(seeds[0], 0.0625)] + [(s, 0.125) for s in seeds]))
        pd.DataFrame(rows).to_csv(OUT / "traveling.csv", index=False)


# Growth rates and the matched classical model


def eigen(kx, ky, ds, ks):
    radial = (kx**2 + ky**2) ** 0.75
    axial = (1j * kx) ** tp.eta
    a = J[0, 0] - tp.D_V * radial - tp.K_V * axial
    b = J[1, 1] - ds * radial - ks * axial
    return 0.5 * (a + b + np.sqrt((a - b) ** 2 + 4 * J[0, 1] * J[1, 0] + 0j))


def axial_modes(n, dt, epsilon):
    """Estimate temporal rates from separate, transversely uniform PDE solutions."""
    ratio = np.repeat([0.98, 1.00, 1.02], 8)
    mode = np.tile(np.arange(5, 13), 3)
    row = np.arange(mode.size)
    q = 2 * np.pi * np.fft.rfftfreq(n, 16 * np.pi / (kc * n))
    phase = (2 * np.pi / n) * mode[:, None] * np.arange(n)
    state = np.broadcast_to(eq[:, None, None], (2, mode.size, n)).copy()
    state[0] *= 1 + epsilon * np.cos(phase)
    v_loss, s_loss = transport_losses(q, 0.0, tp)
    loss = np.stack([np.broadcast_to(v_loss, (mode.size, q.size)), pc * ratio[:, None] * s_loss])
    loss[:, :, -1] = loss[:, :, -1].real
    half = np.exp(-0.5 * dt * loss)
    full = half * half
    src = np.array([rx.k0])
    y = irfft(rfft(state) * half)
    trace = []
    for step in range(1, round(800 / dt) + 1):
        react(y, dt, src, rx.e, rx.m, True)
        z = rfft(y, overwrite_x=True)
        if step >= round(400 / dt) and step % round(20 / dt) == 0:
            trace.append(z[0, row, mode] * half[0, row, mode] / n)
        y = irfft(z * full, overwrite_x=True)
    a = np.asarray(trace)
    time = np.arange(400, 801, 20)
    if a.shape != (time.size, mode.size) or not np.isfinite(a).all() or np.any(abs(a) == 0):
        raise ArithmeticError("Invalid vegetation Fourier amplitudes")
    growth = np.polyfit(time, np.log(abs(a)), 1)[0]
    frequency = -np.polyfit(time, np.unwrap(np.angle(a), axis=0), 1)[0]
    root = eigen(q[mode], 0, ratio * pc * tp.D_S, ratio * pc * tp.K_S)
    return pd.DataFrame(
        dict(
            n=n,
            dt=dt,
            epsilon=epsilon,
            p_over_pc=ratio,
            mode=mode,
            kx=q[mode],
            growth_pde=growth,
            growth_theory=root.real,
            omega_pde=frequency,
            omega_theory=-root.imag,
            growth_error=abs(growth - root.real),
        )
    )


def check_onset():
    """Vary one discretization or perturbation setting at a time."""
    settings = [
        (96, 0.03125, 1e-4),
        (128, 0.03125, 1e-4),
        (96, 0.015625, 1e-4),
        (96, 0.03125, 5e-5),
    ]
    rates = pd.concat([axial_modes(*args) for args in settings], ignore_index=True)
    rates.to_csv(OUT / "onset_rates.csv", index=False)


def stability_map():
    """Maximize growth over the two-dimensional wavenumber grid at each parameter pair."""
    k = np.linspace(0, 2, 101)
    spread = (k[:, None] ** 2 + k[None, :] ** 2) ** 0.75
    drift = (1j * k[:, None]) ** tp.eta
    a = J[0, 0] - tp.D_V * spread - tp.K_V * drift
    records = []
    for ks in np.linspace(0.005, 0.095, 55):
        for ds in np.linspace(0.025, 0.21, 55):
            b = J[1, 1] - ds * spread - ks * drift
            growth = 0.5 * (a + b + np.sqrt((a - b) ** 2 + 4 * J[0, 1] * J[1, 0] + 0j)).real
            i, j = np.unravel_index(growth.argmax(), growth.shape)
            assert i < len(k) - 1 and j < len(k) - 1
            records.append(dict(D_S=ds, K_S=ks, max_growth=growth[i, j], kx=k[i], ky=k[j]))
    pd.DataFrame(records).to_csv(OUT / "transport_parameter_map.csv", index=False)
    m = pc * 1.02
    print(
        "Axial and tilted growth rates",
        eigen(kc, kc * np.arange(2) / 8, m * tp.D_S, m * tp.K_S).real,
    )


def directional_test(mode, n):
    g = 2 if mode == "all_local" else 1.5

    def loss(x, y, D, K):
        if mode == "feller":
            wind = (1j * x) ** tp.eta
        else:
            z = (1j * kc) ** tp.eta
            wind = 1j * z.imag * x / kc + z.real * (x / kc) ** 2
        return D * kc ** (1.5 - g) * (x * x + y * y) ** (g / 2) + K * wind

    def eig(x, y, m):
        a = J[0, 0] - loss(x, y, 0.01, 0.001)
        d = J[1, 1] - m * loss(x, y, 0.15, 0.075)
        return (a + d + np.sqrt((a - d) ** 2 + 4 * J[1, 0] * J[0, 1] + 0j)) / 2

    axis = np.linspace(0, 3, n)
    X, Y = np.meshgrid(axis, axis, indexing="ij")

    def peak(m):
        z = eig(X, Y, m)
        v = np.unravel_index(z.real.argmax(), z.shape)
        sol = minimize(
            lambda q: -eig(*q, m).real,
            [X[v], Y[v]],
            method="Nelder-Mead",
            bounds=((0, 3), (0, 3)),
            options={"xatol": 1e-11, "fatol": 1e-15},
        )
        assert sol.success
        return *sol.x, eig(*sol.x, m)

    m = brentq(lambda m: peak(m)[2].real, 0.05, 2, xtol=1e-11)
    x, y, z = peak(m)
    assert x > 0.01 and max(x, y) < 2.98

    def vg(h):
        return -(eig(x + h, y, m).imag - eig(x - h, y, m).imag) / (2 * h)

    return dict(
        mode=mode,
        n=n,
        critical=m,
        kx=x,
        ky=y,
        omega=-z.imag,
        phase=-z.imag / x,
        group=vg(1e-5),
        group2=vg(5e-6),
        growth=z.real,
        matched_growth=eig(kc, 0, pc).real,
        matched_frequency=-eig(kc, 0, pc).imag,
    )


def directional_controls():
    df = pd.DataFrame(
        [directional_test(m, n) for m in ("feller", "all_local") for n in (81, 161, 321)]
    )
    df.to_csv(OUT / "direction.csv", index=False)
    print(df[df.n == 321].to_string(index=False))


# Prepared states, spectra and stability under perturbations

SETUPS = {
    "H02": (0.02, (0.1, 0.08, -0.06), 60000),
    "H08": (0.08, (1.9706213400967902, 1.9706213400967902, -1.9706213400967902), 20000),
    "S08": (0.08, (3.7006654689801084, 0.0, 0.0), 20000),
    "S25": (0.25, (0.1, 0.08, -0.06), 24000),
}


def errors(anomaly, prediction):
    r = np.corrcoef(anomaly.ravel(), prediction.ravel())[0, 1]
    return dict(
        correlation=r,
        field_error=100 * np.linalg.norm(anomaly - prediction) / np.linalg.norm(anomaly),
    )


def stationary_amplitudes(case, mu, co):
    """Active modal magnitudes on the stripe or large H_pi branch (Table S5)."""
    if case.startswith("S"):
        return np.array([np.sqrt(mu / co.self_cubic), 0.0, 0.0])
    root = np.sqrt(co.quadratic**2 + 4 * co.cubic_sum * mu)
    return np.full(3, (root - co.quadratic) / (2 * co.cubic_sum))


def planform(job):
    name, n, dt = job
    mu, start, end = SETUPS[name]
    co = SymmetricThreeModeCoefficients(**symdata)
    pred = stationary_amplitudes(name, mu, co)
    r = np.array([co.right_ratio, 1.0])
    ell = np.array([1.0, co.adjoint_ratio]) / (co.right_ratio + co.adjoint_ratio)
    i = np.array([8, -4, -4])
    j = np.array([0, 8, -8])
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    phase = np.exp(2j * np.pi / n * (x * i[:, None, None] + y * j[:, None, None]))
    base = 2 * np.real(np.einsum("a,aij->ij", start, phase))
    u = eq[:, None, None] + base * r[:, None, None]
    deviation = abs(u / eq[:, None, None] - 1).max(axis=(1, 2))
    z = symmetric_symbol(n, mu)
    trace = []
    for t in range(0, end + 1, 20):
        if t:
            u = steps(u, z, dt, round(20 / dt), False)
        modes = ell @ np.fft.fft2(u, norm="forward")[:, i, j]
        trace.append([t, *abs(modes)])
    a = np.asarray(trace)
    observed = a[-round(0.1 * len(a)) :, 1:].mean(axis=0)
    fitted = 2 * r[0] * np.real(np.einsum("a,aij->ij", pred * np.exp(1j * np.angle(modes)), phase))
    name_out = f"{name}_{n}_{dt:g}"
    np.savez_compressed(OUT / (name_out + ".npz"), final=u, prediction=fitted, trace=a)
    result = dict(
        case=name,
        n=n,
        dt=dt,
        mu=mu,
        t=end,
        devV=deviation[0],
        devS=deviation[1],
        A1=observed[0],
        A2=observed[1],
        A3=observed[2],
        predicted=pred[0],
        **errors(u[0] - u[0].mean(), fitted),
    )
    print(f"{name_out}: field error={result['field_error']}", flush=True)
    return result


CARRIER_END = {0.01: 40000, 0.02: 30000, 0.04: 20000}


def carrier_prediction(mu):
    sigma, g = (cx(p["cgl"][k]) for k in ("sigma", "g"))
    rho = np.sqrt(sigma.real * mu / g.real)
    omega = p["critical"]["omega_c"] + g.imag * rho**2 - sigma.imag * mu
    return rho, omega


def carrier_frequency(trace):
    """Fit the unwrapped phase over the last 35 percent of the run."""
    cut = int(0.65 * len(trace))
    return -np.polyfit(trace[cut:, 0], np.unwrap(trace[:, 3])[cut:], 1)[0]


def carrier(job):
    mu, n, dt = job
    rho, omega = carrier_prediction(mu)
    end = CARRIER_END[mu]
    length = 16 * np.pi / kc
    x = np.arange(n) * length / n
    u = eq[:, None] + 2 * np.real(rho * right[:, None] * np.exp(1j * kc * x))
    k = 2 * np.pi * np.fft.rfftfreq(n, length / n)
    z = -np.stack(transport_losses(k, 0 * k, tp.with_sand_mobility(pc * (1 + mu))))
    z[:, -1] = z[:, -1].real
    half = np.exp(0.5 * dt * z)
    full = half * half
    src = np.array([rx.k0])
    trace = []
    stride = round(20 / dt)
    y = irfft(rfft(u) * half)
    for step in range(round(end / dt) + 1):
        if step:
            react(y, dt, src, rx.e, rx.m, True)
            v = rfft(y, overwrite_x=True)
            if step % stride == 0:
                u = irfft(v * half)
            y = irfft(v * full, overwrite_x=True)
        if step % stride == 0:
            a = rfft(u, norm="forward")[:, 8] / right
            trace.append([step * dt, *abs(a), np.angle(a.mean())])
    trace = np.asarray(trace)
    mags = trace[-round(0.15 * len(trace)) :, 1:3].mean(axis=0)
    observed = carrier_frequency(trace)
    pred = 2 * np.real(rho * right[0] * np.exp(1j * (kc * x - omega * end)))
    np.savez_compressed(
        OUT / f"carrier_{mu:g}_{n}_{dt:g}.npz", x=x, final=u, prediction=pred, trace=trace
    )
    result = dict(
        mu=mu,
        n=n,
        dt=dt,
        end=end,
        rho=rho,
        ampV=mags[0],
        ampS=mags[1],
        amplitude_error=100 * max(abs(mags / rho - 1)),
        omega=omega,
        observed=observed,
        frequency_error=100 * abs(observed / omega - 1),
        **errors(u[0] - u[0].mean(), pred),
    )
    print(
        f"Carrier: mu={mu}, n={n}, dt={dt}, amplitude error={result['amplitude_error']}",
        flush=True,
    )
    return result


def prepared_states(workers):
    stationary = [(s, 96, 0.5) for s in SETUPS] + [("S25", 128, 0.5), ("S25", 96, 0.25)]
    traveling = [(m, 96, h) for h in (0.125, 0.0625, 0.03125) for m in CARRIER_END] + [
        (0.02, 128, 0.03125)
    ]
    with process_pool(workers) as pool:
        pd.DataFrame(pool.map(planform, stationary)).to_csv(OUT / "planforms.csv", index=False)
        pd.DataFrame(pool.map(carrier, traveling)).to_csv(OUT / "carrier.csv", index=False)
    prepared_tables()


def prepared_record(filename, end):
    """Read a full run and compare the saved terminal vegetation anomaly and prediction."""
    with np.load(OUT / filename, allow_pickle=False) as run:
        trace, vegetation, fitted = run["trace"], run["final"][0], run["prediction"]
    if (
        trace.shape != (end // 20 + 1, 4)
        or not np.array_equal(trace[:, 0], np.arange(0, end + 1, 20))
        or vegetation.shape != fitted.shape
        or not np.isfinite(trace).all()
    ):
        raise ValueError(f"Incomplete prepared state: {filename}")
    field = errors(vegetation - vegetation.mean(), fitted)
    if not np.isfinite(list(field.values())).all():
        raise ValueError(f"Invalid terminal field: {filename}")
    return trace, field["correlation"], field["field_error"]


def prepared_tables():
    """Recompute Tables S5 and S9 from saved fields, traces and amplitude coefficients."""
    co = SymmetricThreeModeCoefficients(**symdata)
    stationary, traveling = [], []
    for case, (mu, _, end) in SETUPS.items():
        trace, corr, rms = prepared_record(f"{case}_96_0.5.npz", end)
        pred = stationary_amplitudes(case, mu, co)
        # Use terminal projections, not the late-time averages in planforms.csv.
        active = np.abs(trace[-1, 1:])[pred > 0]
        cubic = pred[0]
        mode_error = 100 * np.max(np.abs(active / cubic - 1))
        stationary.append(
            [
                case,
                f"{mu:.2f}",
                f"{cubic:.5f}",
                f"{active.mean():.5f}",
                f"{mode_error:.2f}",
                f"{corr:.5f}",
                f"{rms:.2f}",
            ]
        )

    omega_c = p["critical"]["omega_c"]
    for mu, end in CARRIER_END.items():
        trace, corr, rms = prepared_record(f"carrier_{mu:g}_96_0.03125.npz", end)
        _, omega = carrier_prediction(mu)
        observed = carrier_frequency(trace)
        # The total frequency and the shift have the same absolute discrepancy.
        delta = 100 * abs(observed - omega)
        if omega == 0 or omega == omega_c:
            raise ValueError("Relative frequency error requires nonzero frequency and shift.")
        traveling.append(
            [
                f"{mu:.2f}",
                end,
                f"{delta / abs(omega):.5f}",
                f"{delta / abs(omega - omega_c):.3f}",
                f"{corr:.6f}",
                f"{rms:.4f}",
            ]
        )

    write_csv(
        OUT / "TableS5.csv",
        "case,mu_s,R_cub,R_PDE,E_mode_percent,correlation,E_field_percent",
        stationary,
    )
    write_csv(
        OUT / "TableS9.csv",
        "mu_hat,t_end,E_omega_percent,E_delta_omega_percent,correlation,E_RMS_percent",
        traveling,
    )


def frequencies(radius, multiple=1):
    m = int(np.ceil(10 * radius * multiple))
    i, j = np.mgrid[-m : m + 1, -m : m + 1]
    r = np.hypot(i, np.sqrt(0.75) * j) / (8 * multiple)
    mask = r <= radius + 1e-10
    return i[mask], j[mask], (K * r[mask]) ** 1.5


def cosets(i, j, hexagon, multiple=1):
    # Generated by (8,0) and (-4,8) for hexagons, by (8,0) alone for stripes.
    step = 8 * multiple
    if hexagon:
        return ((i + (j // step) * (step // 2)) % step) + step * (j % step)
    return i % step + step * j


def fourier(z):
    return np.fft.fft2(z, norm="forward").real


def matrix(i, j, loss, ds, coeff):
    a, b, d = coeff
    ij = (i[:, None] - i, j[:, None] - j)
    return np.block([[a[ij] - np.diag(0.01 * loss), b[ij]], [d[ij], -np.diag(0.018 + ds * loss)]])


def groups(i, j, kind, b):
    return cosets(i, j, kind == "H", b)


def solve(kind, mu, r):
    i, j, k = frequencies(r)
    keep = groups(i, j, kind, 1) == 0
    i, j, k = i[keep], j[keep], k[keep]
    with np.load(OUT / f"{kind}08_96_0.5.npz") as data:
        guess = fourier(data["final"])
    scale = DS * (1 + mu)
    ok = (abs(i) < 48) & (abs(j) < 48)
    m = np.zeros((2, len(i)))
    m[:, ok] = guess[:, i[ok], j[ok]]
    basis = np.eye(len(i))
    e = (basis + basis[::-1])[:, : len(i) // 2 + 1]
    e /= np.linalg.norm(e, axis=0)
    P = np.kron(np.eye(2), e)
    for _ in range(24):
        modes = np.zeros((2, 256, 256))
        modes[:, i, j] = m
        v, s = np.fft.ifft2(modes, norm="forward").real
        rhs = np.stack(reaction_terms(v, s, rx))
        g = fourier(rhs)[:, i, j] - m * k * np.array([0.01, scale])[:, None]
        jac = fourier(
            np.array(
                [
                    0.06 * (1 - v / 50) - 0.24 * s / (24 + v) ** 2,
                    -0.01 * v / (24 + v),
                    0.16 * (1 - v / 100),
                ]
            )
        )
        if abs(g).max() < 1e-12:
            break
        M = matrix(i, j, k, scale, jac)
        m -= (P @ np.linalg.solve(P.T @ M @ P, P.T @ g.ravel())).reshape(2, -1)
    else:
        raise RuntimeError((kind, mu, r))
    amp = abs(modes[0, 8, 0])
    assert amp > 0.1, (kind, mu, r, amp)
    return modes, jac, scale, amp, abs(g).max()


def stability_test(kind, mu, r, b):
    _modes, jac, scale, amp, res = solve(kind, mu, r)
    name = f"{kind}{mu:.4f}_r{r}_b{b}"
    i, j, k = frequencies(r, b)
    gs = groups(i, j, kind, b)
    records = []
    for g in np.unique(gs):
        mask = gs == g
        ii = i[mask]
        jj = j[mask]
        ix = (ii - ii[0]) // b
        iy = (jj - jj[0]) // b
        assert np.all(groups(ix, iy, kind, 1) == 0)
        M = matrix(ix, iy, k[mask], scale, jac)
        w = eigvals(M, check_finite=False)
        nt = (1 if kind == "S" else 2) if g == 0 else 0
        w = w[np.argsort(abs(w))]
        neutral = max(abs(w[:nt]), default=0)
        assert neutral < 1e-8
        values = w[nt:]
        top = values[values.real.argmax()]
        records.append(
            dict(
                branch=kind,
                mu=mu,
                radius=r,
                box=b,
                block=g,
                dimension=len(w),
                neutral=neutral,
                growth=top.real,
                imag=top.imag,
                unstable=int((values.real > 1e-10).sum()),
                amplitude=amp,
                residual=res,
            )
        )
    frame = pd.DataFrame(records)
    assert frame.dimension.sum() == 2 * len(i)
    print(
        f"{name}: amplitude={amp}, residual={res}, maximum growth={frame.growth.max()}, "
        f"unstable modes={frame.unstable.sum()}",
        flush=True,
    )
    return frame


def challenge(job):
    mu, n, dt, rk, eps = job
    coeff, _jac, ds, _amp, _res = solve("H", mu, 7)
    nx, ny = n // 4, n // 8
    i = np.rint(np.fft.fftfreq(nx) * nx).astype(int) * 4
    j = np.rint(np.fft.fftfreq(ny) * ny).astype(int) * 8
    modes = coeff[:, i[:, None], j]
    base = np.fft.ifft2(modes, norm="forward").real
    k = K * np.hypot(i[:, None], np.sqrt(0.75) * j[: ny // 2 + 1]) / 8
    sym = -np.array([0.01, ds])[:, None, None] * k**1.5
    # Relative Fourier perturbation (+eps,-eps/2,-eps/2) of the three carriers.
    mask = np.zeros((nx, ny))
    mask[2, 0] = mask[-2, 0] = 1
    for a in [-1, 1]:
        for b in [-1, 1]:
            mask[a, b] = -0.5
    pert = np.fft.ifft2(modes * mask, norm="forward").real
    a, b = base + eps * pert, base - eps * pert
    rows = []
    for t in range(0, 30001, 1000):
        if t:
            a = steps(a, sym, dt, round(1000 / dt), rk)
            b = steps(b, sym, dt, round(1000 / dt), rk)
        delta = (a - b) / (2 * eps)
        z = np.fft.fft2(delta, norm="forward")
        rows.append(
            dict(
                mu=mu,
                n=n,
                dt=dt,
                scheme="Strang" if rk else "IMEX",
                eps=eps,
                time=t,
                projection=(pert * delta).sum() / (pert * pert).sum(),
                axial=z[0, 2, 0].real,
                minV=a[0].min(),
                maxV=a[0].max(),
            )
        )
    df = pd.DataFrame(rows)
    tail = df.query("time>=5000")
    assert tail.projection.min() > 0
    df["rate"] = np.polyfit(tail.time, np.log(tail.projection), 1)[0]
    print(
        f"Perturbation: mu={mu}, n={n}, dt={dt}, rk={rk}, eps={eps}, "
        f"rate={df.rate.iloc[0]}, terminal projection={df.projection.iloc[-1]}",
        flush=True,
    )
    return df


def spectrum(job):
    data = stability_test(*job)
    first = data.iloc[0]
    return dict(
        branch=first.branch,
        mu=first.mu,
        radius=first.radius,
        box=first.box,
        rate=data.growth.max(),
        unstable=data.unstable.sum(),
        translation_error=data.neutral.max(),
        residual=data.residual.max(),
    )


def test_stability(workers):
    jobs = [
        (m, v, r, b)
        for m, values in [("H", [0.08, 0.11, 0.115, 0.15]), ("S", [0.08, 0.15])]
        for v in values
        for r, b in [(6, 1), (7, 1), (6, 2)]
    ]
    checks = [(mu, 128, h, r, 0.001) for mu in (0.08, 0.15) for h in (0.5, 0.25) for r in (0, 1)]
    with process_pool(workers) as pool:
        pd.DataFrame(pool.map(spectrum, jobs)).to_csv(OUT / "spectrum.csv", index=False)
        pd.concat(pool.map(challenge, checks)).to_csv(OUT / "perturbation.csv", index=False)


# Wave packets and convergence


def packet_test(job):
    nx, ny, h, amp = job
    carrier = 24
    lx = 2 * np.pi * carrier / kc
    ly = 320.0
    x = (np.arange(nx) - nx // 2) * lx / nx
    y = (np.arange(ny) - ny // 2) * ly / ny
    q = 2 * np.pi * np.fft.fftfreq(nx, lx / nx)[:, None]
    r = 2 * np.pi * np.fft.fftfreq(ny, ly / ny)[None, :]

    phase = np.exp(1j * kc * x[:, None])
    A = amp * np.exp(-0.5 * ((x[:, None] / 24) ** 2 + (y[None, :] / 24) ** 2))
    mask = abs(q - kc) < kc / 2
    F = np.fft.fft2(A * phase) * mask
    eig = dispersion_eigenvalues_two_process(q, r, rx, tp, pc)
    lam = np.take_along_axis(eig, eig.real.argmax(axis=2, keepdims=True), axis=2)[:, :, 0]
    loss = np.stack(transport_losses(q, r, tp.with_sand_mobility(pc)))
    ratio = (lam - J[0, 0] + loss[0]) / J[0, 1]
    u = eq[:, None, None] + 2 * np.fft.ifft2(np.stack([F, F * ratio])).real
    sym = -loss[:, :, : ny // 2 + 1].copy()
    sym[:, nx // 2] = sym[:, nx // 2].real
    d = np.array([cx(v) for v in p["cgl"]["diffusion"]]).reshape(2, 2)
    v = p["cgl"]["group_velocity"]
    H = (
        -1j * (v[0] * q + v[1] * r)
        - d[0, 0] * q * q
        - (d[1, 0] + d[0, 1]) * q * r
        - d[1, 1] * r * r
    )
    rows = []
    snap = {}

    def norm(z):
        return np.sqrt((abs(z) ** 2).sum())

    def moments(z):
        w = abs(z) ** 2
        w /= w.sum()
        mx = (w * x[:, None]).sum()
        my = (w * y).sum()
        return [
            mx,
            my,
            np.sqrt((w * (x[:, None] - mx) ** 2).sum()),
            np.sqrt((w * (y - my) ** 2).sum()),
        ]

    for t in range(0, 4001, 1000):
        if t:
            u = steps(u, sym, h, round(1000 / h))
        f = u[0]
        env = (
            np.fft.ifft2(np.fft.fft2(f) * mask)
            * phase.conjugate()
            * np.exp(-cx(p["critical"]["lambda_c"]) * t)
        )
        pred = np.fft.ifft2(np.fft.fft2(A) * np.exp(H * t))
        out = dict(nx=nx, ny=ny, dt=h, amp=amp, t=t, err=norm(env - pred) / norm(pred))
        for names, z in [
            (["x", "y", "wx", "wy"], env),
            (["x_theory", "y_theory", "wx_theory", "wy_theory"], pred),
        ]:
            out.update(zip(names, moments(z)))
        rows.append(out)
        if t in (0, 4000):
            snap["env" + str(t)] = env
            snap["pred" + str(t)] = pred
    name = f"packet_{nx}_{ny}_{h}_{amp}.npz"
    np.savez_compressed(OUT / name, x=x, y=y, **snap)
    print(
        f"Wave packet: nx={nx}, ny={ny}, dt={h}, amplitude={amp}, relative error={out['err']}",
        flush=True,
    )
    return rows


def packet_convergence(workers):
    jobs = [(192, 128, h, 0.01) for h in (0.5, 0.25, 0.125)] + [(384, 256, 0.25, 0.01)]

    with process_pool(min(2, workers)) as pool:
        pd.DataFrame([a for rows in pool.map(packet_test, jobs) for a in rows]).to_csv(
            OUT / "packet.csv", index=False
        )

    def env(n, m, h):
        return np.load(OUT / f"packet_{n}_{m}_{h}_0.01.npz")["env4000"]

    v = [env(192, 128, h) for h in (0.5, 0.25, 0.125)]

    def rel(a, b):
        return np.linalg.norm(a - b) / np.linalg.norm(b)

    d1, d2 = rel(v[0], v[1]), rel(v[1], v[2])
    conv = dict(
        coarse=d1, fine=d2, order=np.log2(d1 / d2), spatial=rel(v[1], env(384, 256, 0.25)[::2, ::2])
    )
    pd.DataFrame([conv]).to_csv(OUT / "packet_convergence.csv", index=False)
    print(
        f"Wave packet convergence: coarse={conv['coarse']}, fine={conv['fine']}, "
        f"temporal order={conv['order']}, spatial error={conv['spatial']}"
    )


# Mode selection and crest displacement


def shares(v):
    """Spatial axes are x, y. Each fraction includes conjugate modes."""
    w = np.abs(np.fft.fft2(v, axes=(-2, -1), norm="forward")) ** 2
    w[:, 0, 0] = 0.0
    w /= w.sum(axis=(1, 2), keepdims=True)
    a = w[:, 8, 0] + w[:, -8, 0]
    plus = w[:, 8, 1] + w[:, -8, -1]
    minus = w[:, 8, -1] + w[:, -8, 1]
    return np.column_stack([a, plus, minus, 1 - a - plus - minus])


def selections(w):
    a, plus, minus, other = w.T
    oblique = plus + minus
    ii = {
        "initial": 0,
        "combined": int(np.flatnonzero(a + oblique > other)[0]),
        "oblique": int(np.argmax(oblique)),
        "axial": int(np.flatnonzero(a > np.maximum(oblique, other))[0]),
    }
    names = sorted(ii, key=ii.get)
    return np.array(names), np.array([ii[key] for key in names])


def motion(mean, k):
    phase = np.unwrap(np.angle(np.fft.fft(mean, axis=1)[:, 8]))
    i = np.argmin(abs(phase[-1] - phase - np.pi / 2))
    shift = -(phase - phase[i]) / k
    wavelength = 2 * np.pi / k
    x = -phase[i] / k
    x += wavelength * round((4 * wavelength - x - shift[-1] / 2) / wavelength)
    return int(i), phase, x + shift


def write_csv(file, header, rows):
    with file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def wave_diagnostics():
    """Select events by their Fourier power and estimate crest motion from phase."""
    folder = OUT / "waves"
    times = np.arange(0, 200001, 1000)
    late_times = np.arange(192000, 200001, 25)
    events, shifts = [], []
    for run, seed in enumerate(seeds, 1):
        with np.load(folder / f"wave_{seed}.npz", allow_pickle=False) as data:
            assert int(data["seed"]) == seed
            fields, late = data["fields"], data["late"]
            k = float(data["kc"])
        assert fields.shape == (201, 96, 96) and late.shape == (321, 96, 96)
        np.testing.assert_array_equal(late[::40], fields[-9:])
        power = shares(fields)
        np.testing.assert_allclose(power.sum(axis=1), 1, atol=1e-12, rtol=0)
        kinds, ids = selections(power)
        for name, i in zip(kinds, ids):
            axial, plus, minus, other = power[i]
            events.append(
                [
                    run,
                    name,
                    times[i],
                    100 * axial,
                    100 * (plus + minus),
                    100 * other,
                    np.max(abs(fields[i])),
                ]
            )
        j, phase, x = motion(late.mean(axis=2), k)
        shifts.append(
            [run, seed, late_times[j], late_times[-1], phase[-1] - phase[j], x[-1] - x[j]]
        )
        write_csv(
            folder / f"run{run}_power.csv",
            "time,axial,tilt_plus,tilt_minus,other",
            zip(times, *power.T),
        )
        write_csv(folder / f"run{run}_phase.csv", "time,phase,crest_x", zip(late_times, phase, x))
    write_csv(
        folder / "events.csv",
        "start,event,time,axial_pct,oblique_pct,other_pct,peak_absolute_anomaly",
        events,
    )
    write_csv(
        folder / "crest_motion.csv", "run,seed,early,late,phase_change,crest_displacement", shifts
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/patterns"),
        help="Output directory (default: %(default)s)",
    )
    parser.add_argument("--workers", type=int, default=1, help="Concurrent jobs (default: 1)")
    parser.add_argument(
        "--stage",
        choices=("theory", "onset", "prepared", "random", "tables", "all"),
        default="theory",
        help="Select computations (default: theory)",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to enable numerical checks.")
    if args.workers < 1:
        parser.error("Choose a positive worker count.")
    args.out.mkdir(exist_ok=True, parents=True)

    base = args.out.resolve()
    if args.stage == "tables":
        try:
            configure(base)
            prepared_tables()
        except FileNotFoundError as exc:
            parser.error(f"Missing {exc.filename}. Use the --out directory of a prepared run.")
        print("Tables S5 and S9:", OUT)
        return
    directional_coefficients(base / "directional")
    symmetric_coefficients(base / "directional", base / "symmetric")
    configure(base)
    stability_map()
    directional_controls()
    if args.stage in ("onset", "all"):
        check_onset()
    if args.stage in ("prepared", "all"):
        prepared_states(args.workers)
        test_stability(args.workers)
        packet_convergence(args.workers)
    if args.stage in ("random", "all"):
        random_patterns(args.workers)
        wave_diagnostics()
    print("Pattern calculations:", base)


if __name__ == "__main__":
    main()
