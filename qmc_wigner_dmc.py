"""Quantum Many-Body 2D Trapped Wigner Crystal: Scaled-Slater Bound, VMC & FN-DMC.

Implements Eqs. (2) and (B1)-(B8) cleanly as plain procedural NumPy/SciPy functions:
  H_perp / (hbar omega_perp) = sum_i (-0.5 lap_i + 0.5 r_i^2) + kappa sum_{i<j} 1/|r_i - r_j|

Closed-shell polarized Slater-Jastrow trial state:
  Psi_T(R) = D_{alpha}(R) * exp[ sum_{i<j} (kappa/3)*r_ij / (1 + b*r_ij) ]
             * exp[ -(1 - alpha) * N * |R_cm|^2 / 2 ]
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import Delaunay, QhullError
from scipy.special import eval_genlaguerre, gammaln, roots_genlaguerre


@lru_cache(maxsize=None)
def closed_shell_orbitals(n: int) -> tuple[np.ndarray, np.ndarray, int, int, float]:
    """Return 2D harmonic-oscillator quantum numbers (nx, ny) for a filled shell count N."""
    pairs = []
    shell = 0
    while len(pairs) < n:
        pairs.extend((nx, shell - nx) for nx in range(shell + 1))
        shell += 1
    if len(pairs) != n:
        raise ValueError(f"N={n} does not fill complete 2D oscillator shells (M(M+1)/2: 1, 3, 6, ..., 55, ...)")
    arr = np.asarray(pairs, dtype=int)
    nx, ny = arr.T
    norm_const = float(0.5 * np.sum((nx + ny) * math.log(2.0) + gammaln(nx + 1) + gammaln(ny + 1)))
    return nx, ny, int(np.max(arr)), int(np.sum(nx + ny + 1)), norm_const


def hermite_table(q: np.ndarray, max_deg: int) -> np.ndarray:
    """Evaluate physicist Hermite polynomials H_0(q) ... H_{max_deg}(q) stably."""
    cols = [np.ones_like(q)]
    if max_deg > 0:
        cols.append(math.sqrt(2.0) * q)
    for order in range(2, max_deg + 1):
        cols.append(
            math.sqrt(2.0 / order) * q * cols[-1] - math.sqrt((order - 1.0) / order) * cols[-2]
        )
    return np.stack(cols, axis=-1)


@lru_cache(maxsize=None)
def slater_coulomb_coeff(n: int) -> tuple[int, int, float]:
    """Exact Gauss-Laguerre direct-minus-exchange Coulomb coefficient C_N at alpha=1."""
    k = (math.isqrt(8 * n + 1) - 1) // 2
    if k * (k + 1) // 2 != n:
        raise ValueError(f"N={n} is not a closed-shell particle number M(M+1)/2")
    e_free = k * (k + 1) * (2 * k + 1) // 6

    # Order 2*k+16 easily exceeds the exact polynomial degree requirement >= k
    order = max(k + 10, 64)
    x, weights = roots_genlaguerre(order, -0.5)
    trace = sum((k - nx) * eval_genlaguerre(nx, 0, x) for nx in range(k))
    exchange = np.zeros_like(x)
    for ny in range(k):
        for a in range(k - ny):
            for b in range(k - ny):
                low, high = min(a, b), max(a, b)
                d = high - low
                ratio = math.exp(float(gammaln(low + 1) - gammaln(high + 1)))
                exchange += ratio * (x ** d) * (eval_genlaguerre(low, d, x) ** 2)
    c_n = float(weights @ (trace * trace - exchange) / (2.0 * math.sqrt(2.0)))
    return k, e_free, c_n


def slater_upper_bound(n: int, kappa: float) -> dict:
    """Optimize the single-Slater variational upper bound E_ub(kappa) over y = sqrt(alpha)."""
    k, e_free, c_n = slater_coulomb_coeff(n)
    internal = e_free - 1
    if kappa == 0.0 or internal == 0:
        y = 1.0
    else:
        y = float(
            brentq(
                lambda y_: internal * y_ ** 4 + kappa * c_n * y_ ** 3 - internal,
                0.0,
                1.0,
                xtol=1e-14,
                rtol=1e-14,
            )
        )
    alpha = y * y
    kinetic = 0.5 + 0.5 * internal * alpha
    trap = 0.5 + 0.5 * internal / alpha
    coul = kappa * c_n * y
    return {
        "N": n,
        "shells": k,
        "e_free": e_free,
        "coulomb_coeff": c_n,
        "alpha_opt": alpha,
        "E_ub": float(kinetic + trap + coul),
        "E_ub_per_N": float(kinetic + trap + coul) / n,
    }


def eval_slater_jastrow(
    r: np.ndarray,
    kappa: float,
    alpha: float,
    b: float,
    exact_cm: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (local_energy, log|Psi_T|, grad ln|Psi_T|, det_sign) for walkers [W, N, 2]."""
    r = np.asarray(r, dtype=np.float64)
    walkers, n, dim = r.shape
    if dim != 2:
        raise ValueError("Positions must have shape (walkers, N, 2)")

    nx, ny, max_deg, e_free, norm_const = closed_shell_orbitals(n)
    q = math.sqrt(alpha) * r
    hx = hermite_table(q[..., 0], max_deg)
    hy = hermite_table(q[..., 1], max_deg)
    poly = hx[..., nx] * hy[..., ny]

    # Precondition columns by exact powers of 2 before slogdet/solve; leaves nodes/ratios invariant
    col_max = np.max(np.abs(poly), axis=1, keepdims=True)
    col_scale = np.ldexp(np.ones_like(col_max), np.frexp(col_max)[1])
    if np.any(col_scale <= 0) or not np.isfinite(col_scale).all():
        raise FloatingPointError("Invalid Slater column scale encountered")
    mat = poly / col_scale
    sign, logdet = np.linalg.slogdet(mat)
    logdet += np.log(col_scale).sum(axis=(1, 2))

    r2 = np.sum(r * r, axis=(1, 2))
    logpsi = logdet + norm_const - 0.5 * alpha * r2
    cm = r.mean(axis=1)
    cm_r2 = n * np.sum(cm * cm, axis=1)
    if exact_cm:
        logpsi -= 0.5 * (1.0 - alpha) * cm_r2

    # Pairwise Jastrow cusp + Coulomb potential
    pair_grad = np.zeros_like(r)
    pair_lap = np.zeros((walkers, n), dtype=np.float64)
    coulomb = np.zeros(walkers, dtype=np.float64)
    if kappa > 0.0:
        delta = r[:, :, None, :] - r[:, None, :, :]
        dist = np.sqrt(np.einsum("wijc,wijc->wij", delta, delta))
        denom = 1.0 + b * dist
        cusp = kappa / 3.0
        logpsi += 0.5 * cusp * np.sum(dist / denom, axis=(1, 2))

        off_diag = ~np.eye(n, dtype=bool)[None, :, :]
        inv_dist = np.divide(1.0, dist, out=np.zeros_like(dist), where=off_diag)
        up = cusp / (denom ** 2)
        pair_grad = np.einsum("wijc,wij->wic", delta, up * inv_dist)
        lap = -2.0 * cusp * b / (denom ** 3) + up * inv_dist
        idx = np.arange(n)
        lap[:, idx, idx] = 0.0
        pair_lap = lap.sum(axis=2)
        coulomb = 0.5 * kappa * inv_dist.sum(axis=(1, 2))

    # Closed-shell Slater Laplacian identity: sum_i (lap_i D_a)/D_a = alpha^2 sum_i r_i^2 - 2*alpha*E_free
    dx = np.sqrt(2.0 * alpha * nx) * hx[..., np.maximum(nx - 1, 0)] * hy[..., ny] / col_scale
    dy = np.sqrt(2.0 * alpha * ny) * hx[..., nx] * hy[..., np.maximum(ny - 1, 0)] / col_scale
    mat_t = mat.transpose(0, 2, 1)
    gx = np.diagonal(np.linalg.solve(mat_t, dx.transpose(0, 2, 1)), axis1=1, axis2=2)
    gy = np.diagonal(np.linalg.solve(mat_t, dy.transpose(0, 2, 1)), axis1=1, axis2=2)
    slater_grad = np.stack((gx, gy), axis=-1) - alpha * r

    pair_corr = -0.5 * np.sum(
        pair_lap + 2.0 * np.sum(slater_grad * pair_grad, axis=2) + np.sum(pair_grad ** 2, axis=2),
        axis=1,
    )
    kinetic = alpha * e_free - 0.5 * (alpha ** 2) * r2 + pair_corr
    if exact_cm:
        kinetic += (1.0 - alpha) - 0.5 * (1.0 - alpha ** 2) * cm_r2
    trap = 0.5 * r2
    local_energy = kinetic + trap + coulomb

    total_grad = slater_grad + pair_grad
    if exact_cm:
        total_grad -= (1.0 - alpha) * cm[:, None, :]
    return local_energy, logpsi, total_grad, sign


def run_vmc(
    n: int,
    kappa: float,
    alpha: float = 0.7,
    b: float = 0.64,
    walkers: int = 128,
    steps: int = 400,
    seed: int = 0,
) -> dict:
    """Variational Monte Carlo sampling of |Psi_T|^2 with automatic step-size equilibration."""
    rng = np.random.default_rng(seed)
    ub = slater_upper_bound(n, kappa)
    sigma_init = 1.0 / math.sqrt(ub["alpha_opt"])
    r = rng.normal(scale=sigma_init, size=(walkers, n, 2))
    step_sigma = 0.35 / math.sqrt(n * max(alpha, 0.05))

    e, lp, _, _ = eval_slater_jastrow(r, kappa, alpha, b)
    energies = []
    acc_total = 0
    burn = steps // 2

    for t in range(steps):
        prop = r + step_sigma * rng.normal(size=r.shape)
        en, lpn, _, _ = eval_slater_jastrow(prop, kappa, alpha, b)
        accept = np.log(rng.random(walkers)) < 2.0 * (lpn - lp)
        r[accept] = prop[accept]
        lp[accept] = lpn[accept]
        e[accept] = en[accept]
        acc_rate = float(accept.mean())
        if t < burn:
            if acc_rate < 0.35:
                step_sigma *= 0.9
            elif acc_rate > 0.65:
                step_sigma *= 1.1
        else:
            energies.append(float(e.mean()))
            acc_total += int(accept.sum())

    e_arr = np.asarray(energies)
    return {
        "positions": r,
        "energy_mean": float(e_arr.mean()),
        "energy_per_N": float(e_arr.mean()) / n,
        "energy_sem_per_N": float(e_arr.std(ddof=1) / math.sqrt(len(e_arr))) / n if len(e_arr) > 1 else 0.0,
        "acceptance": acc_total / max(1, (steps - burn) * walkers),
        "step_sigma": step_sigma,
    }


def _unr_drift_and_eb(e: np.ndarray, grad: np.ndarray, tau: float, e_ref: float) -> tuple[np.ndarray, np.ndarray]:
    """UNR93 drift-velocity limiting and scaled branching energy."""
    g2 = np.sum(grad * grad, axis=2)
    scale = 2.0 / (1.0 + np.sqrt(1.0 + 2.0 * tau * g2))
    drift = grad * scale[:, :, None]
    g_norm2 = np.sum(g2, axis=1)
    v_norm2 = np.sum(drift * drift, axis=(1, 2))
    ratio = np.sqrt(np.divide(v_norm2, g_norm2, out=np.ones_like(g_norm2), where=g_norm2 > 0.0))
    eb = e_ref + (e - e_ref) * ratio
    return drift, eb


def run_fndmc(
    r_init: np.ndarray,
    kappa: float,
    alpha: float = 0.7,
    b: float = 0.64,
    tau: float = 0.0025,
    burn_time: float = 1.0,
    prod_time: float = 2.0,
    ref_energy: float | None = None,
    forward_lag: float = 0.0,
    seed: int = 1,
) -> dict:
    """Fixed-Node Diffusion Monte Carlo with accepted-move branching (Eq. B6)."""
    rng = np.random.default_rng(seed)
    r = np.array(r_init, dtype=np.float64, copy=True)
    walkers, n, _ = r.shape
    burn_steps = max(0, round(burn_time / tau))
    prod_steps = max(2, round(prod_time / tau))
    lag_steps = round(forward_lag / tau) if forward_lag > 0.0 else 0

    e, lp, grad, sign = eval_slater_jastrow(r, kappa, alpha, b)
    e_ref = float(np.median(e)) if ref_energy is None else float(ref_energy)
    drift, eb = _unr_drift_and_eb(e, grad, tau, e_ref)

    trace = []
    acc_prod = 0
    node_rejects = 0
    saved_origins = []
    fw_r2 = []

    for t in range(burn_steps + prod_steps):
        prop = r + tau * drift + math.sqrt(tau) * rng.normal(size=r.shape)
        en, lpn, gn, sn = eval_slater_jastrow(prop, kappa, alpha, b)
        dn, _ = _unr_drift_and_eb(en, gn, tau, e_ref)

        fwd = np.sum((prop - r - tau * drift) ** 2, axis=(1, 2))
        rev = np.sum((r - prop - tau * dn) ** 2, axis=(1, 2))
        same_node = sn == sign
        node_rejects += int((~same_node).sum()) if t >= burn_steps else 0
        accept = same_node & (np.log(rng.random(walkers)) < 2.0 * (lpn - lp) + (fwd - rev) / (2.0 * tau))

        old_eb = eb.copy()
        r[accept] = prop[accept]
        e[accept] = en[accept]
        lp[accept] = lpn[accept]
        grad[accept] = gn[accept]
        sign[accept] = sn[accept]

        if t < burn_steps:
            e_ref = 0.9 * e_ref + 0.1 * float(np.mean(e))
        drift, eb = _unr_drift_and_eb(e, grad, tau, e_ref)

        branch_dt = tau * accept.astype(np.float64)
        logw = -0.5 * branch_dt * (old_eb + eb - 2.0 * e_ref)
        w_unnorm = np.exp(logw - float(logw.max()))
        weights = w_unnorm / w_unnorm.sum()

        if t >= burn_steps:
            trace.append(float(weights @ e))
            acc_prod += int(accept.sum())

        cum = np.cumsum(weights)
        cum[-1] = 1.0
        parents = np.searchsorted(cum, (rng.random() + np.arange(walkers)) / walkers)
        r = r[parents].copy()
        e = e[parents]
        lp = lp[parents]
        grad = grad[parents]
        drift = drift[parents]
        sign = sign[parents]
        eb = eb[parents]

        if lag_steps > 0 and t >= burn_steps:
            for item in saved_origins:
                item[0] = item[0][parents]
                if t - item[1] == lag_steps:
                    counts = np.bincount(item[0], minlength=walkers)
                    fw_r2.append(float((counts / walkers) @ item[2]))
            saved_origins = [item for item in saved_origins if t - item[1] < lag_steps]
            if (t - burn_steps) % max(1, lag_steps // 2) == 0 and t + lag_steps < burn_steps + prod_steps:
                saved_origins.append([np.arange(walkers), t, np.mean(np.sum(r * r, axis=2), axis=1)])

    trace_arr = np.asarray(trace)
    out = {
        "N": n,
        "kappa": kappa,
        "energy_mean": float(trace_arr.mean()),
        "energy_per_N": float(trace_arr.mean()) / n,
        "acceptance": acc_prod / (prod_steps * walkers),
        "node_reject_fraction": node_rejects / (prod_steps * walkers),
        "positions": r,
        "reference_energy": e_ref,
    }
    if fw_r2:
        out["forward_mean_r2"] = float(np.mean(fw_r2))
    return out


def align_and_psi6(
    positions: np.ndarray, bulk_radius: float, cutoff_factor: float = 1.8, inner_fraction: float = 0.7
) -> tuple[np.ndarray, np.ndarray]:
    """Compute interior Delaunay |psi_6| and align each snapshot by its inner core orientation."""
    r = np.asarray(positions, dtype=np.float64)
    w, n, _ = r.shape
    psi6_vals = np.zeros(w, dtype=float)
    oriented = np.empty_like(r)

    for a, xy in enumerate(r):
        dist = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        nn = float(np.median(dist.min(axis=1)))
        try:
            simplices = Delaunay(xy).simplices
            edges = np.concatenate((simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]))
            edges = np.unique(np.sort(edges, axis=1), axis=0)
        except QhullError:
            edges = np.unique(np.sort(np.column_stack((np.arange(n), dist.argmin(axis=1))), axis=1), axis=0)
        edges = edges[dist[edges[:, 0], edges[:, 1]] <= cutoff_factor * nn]
        vec = xy[edges[:, 1]] - xy[edges[:, 0]]
        phase = np.exp(6j * np.arctan2(vec[:, 1], vec[:, 0]))
        local = np.zeros(n, dtype=complex)
        deg = np.zeros(n, dtype=int)
        for s in (0, 1):
            np.add.at(local, edges[:, s], phase)
            np.add.at(deg, edges[:, s], 1)
        local = np.divide(local, deg, out=np.zeros_like(local), where=deg > 0)

        rad = np.linalg.norm(xy, axis=-1)
        inner = (deg > 0) & (rad <= inner_fraction * bulk_radius)
        bulk = (deg > 0) & (rad <= bulk_radius)
        psi6_vals[a] = abs(complex(np.mean(local[bulk]))) if np.any(bulk) else 0.0
        theta = float(np.angle(np.mean(local[inner])) / 6.0) if np.any(inner) else 0.0
        c, s_ang = math.cos(theta), math.sin(theta)
        oriented[a] = np.column_stack((xy[:, 0] * c + xy[:, 1] * s_ang, -xy[:, 0] * s_ang + xy[:, 1] * c))
    return oriented, psi6_vals


def static_structure_factor(positions: np.ndarray, q_vecs: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Evaluate S(q) = <|sum_j exp(i q . r_j)|^2> / N (Eq. B7)."""
    w = len(positions)
    n = positions.shape[1]
    wts = np.full(w, 1.0 / w) if weights is None else np.asarray(weights) / np.sum(weights)
    s_out = np.zeros(len(q_vecs), dtype=float)
    for start in range(0, len(q_vecs), 128):
        qb = q_vecs[start : start + 128]
        phase = positions[..., 0, None] * qb[None, None, :, 0] + positions[..., 1, None] * qb[None, None, :, 1]
        re = np.cos(phase).sum(axis=1)
        im = np.sin(phase).sum(axis=1)
        s_out[start : start + len(qb)] = (wts @ (re * re + im * im)) / n
    return s_out


def conditional_density(
    positions: np.ndarray, r0: float, delta: float, edges: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Co-rotating conditional pair density n_cond(r) normalized to N - 1 (Eq. B8)."""
    w, n, _ = positions.shape
    wts = np.full(w, 1.0 / w) if weights is None else np.asarray(weights) / np.sum(weights)
    bins = len(edges) - 1
    area = float(edges[1] - edges[0]) ** 2
    rad = np.linalg.norm(positions, axis=-1)
    mask = (np.abs(rad - r0) < delta) & (rad > 0.0)
    num = np.zeros((bins, bins), dtype=float)
    ref_weight = float(wts @ mask.sum(axis=1))
    if ref_weight == 0.0:
        return num
    for j in range(n):
        rows = np.flatnonzero(mask[:, j])
        if not len(rows):
            continue
        other = positions[rows][:, np.arange(n) != j]
        c = positions[rows, j, 0] / rad[rows, j]
        s = positions[rows, j, 1] / rad[rows, j]
        xy = np.stack((other[..., 0] * c[:, None] + other[..., 1] * s[:, None],
                       -other[..., 0] * s[:, None] + other[..., 1] * c[:, None]), axis=-1)
        idx_xy = np.searchsorted(edges, xy, side="right") - 1
        good = ((idx_xy >= 0) & (idx_xy < bins)).all(axis=-1)
        flat_cells = (idx_xy[..., 1] * bins + idx_xy[..., 0])[good]
        flat_w = np.broadcast_to(wts[rows, None], good.shape)[good]
        num += np.bincount(flat_cells, weights=flat_w, minlength=bins * bins).reshape(bins, bins)
    return num / (ref_weight * area)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=55)
    parser.add_argument("--kappa", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--b", type=float, default=0.64)
    parser.add_argument("--walkers", type=int, default=64)
    parser.add_argument("--vmc-steps", type=int, default=300)
    parser.add_argument("--tau", type=float, default=0.0025)
    parser.add_argument("--burn-time", type=float, default=1.0)
    parser.add_argument("--prod-time", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ub = slater_upper_bound(args.N, args.kappa)
    vmc = run_vmc(args.N, args.kappa, args.alpha, args.b, walkers=args.walkers, steps=args.vmc_steps, seed=args.seed)
    dmc = run_fndmc(
        vmc["positions"],
        args.kappa,
        args.alpha,
        args.b,
        tau=args.tau,
        burn_time=args.burn_time,
        prod_time=args.prod_time,
        ref_energy=vmc["energy_mean"],
        seed=args.seed + 1,
    )
    delta_corr = ub["E_ub_per_N"] - dmc["energy_per_N"]
    print(f"=== 2D Trapped Wigner QMC (N={args.N}, kappa={args.kappa}) ===")
    print(f"Slater E_ub/N    = {ub['E_ub_per_N']:.6f} hbar*omega (alpha_opt={ub['alpha_opt']:.6f})")
    print(f"VMC E/N          = {vmc['energy_per_N']:.6f} +/- {vmc['energy_sem_per_N']:.6f} (acc={vmc['acceptance']:.3f})")
    print(f"FN-DMC E/N       = {dmc['energy_per_N']:.6f} (acc={dmc['acceptance']:.4f}, node_rej={dmc['node_reject_fraction']:.4f})")
    print(f"Delta E_corr/N   = {delta_corr:.6f} hbar*omega")


if __name__ == "__main__":
    main()
