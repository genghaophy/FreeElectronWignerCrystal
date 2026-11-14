"""Classical zero-temperature 2D trapped Coulomb cluster relaxation (Eqs. B2, B5, Fig. 2c,d).

Evolves the dimensionless confinement-plus-repulsion potential
    U({r}) = sum_i 0.5 * |r_i|^2 + sum_{i<j} 1 / |r_i - r_j|
via annealed stochastic gradient descent and characterizes the relaxed interior
hexagonal motif with Delaunay bond-orientational order |psi_6|.
"""

from __future__ import annotations

import argparse
import numpy as np
from scipy.spatial import Delaunay


def potential_and_forces(r: np.ndarray) -> tuple[float, np.ndarray]:
    """Evaluate total classical potential Eq. (B2) and exact force -grad U({r})."""
    diff = r[:, None, :] - r[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)

    inv_dist = 1.0 / dist
    np.fill_diagonal(inv_dist, 0.0)
    U = 0.5 * float(np.sum(r * r)) + 0.5 * float(np.sum(inv_dist))

    inv_dist_cube = dist ** (-3)
    np.fill_diagonal(inv_dist_cube, 0.0)
    forces = np.sum(diff * inv_dist_cube[:, :, None], axis=1) - r
    return U, forces


def relax_cluster(
    N: int = 120,
    steps: int = 10000,
    dt: float = 0.01,
    T0: float = 0.5,
    anneal_fraction: float = 0.6,
    init_sigma: float = 2.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run stochastic gradient annealing Eq. (B5); matches Fig. 2c,d trajectory at seed=42."""
    rng = np.random.RandomState(seed)
    r = rng.randn(N, 2) * init_sigma
    r_initial = r.copy()

    for step in range(steps):
        diff = r[:, None, :] - r[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        inv_dist_cube = dist ** (-3)
        np.fill_diagonal(inv_dist_cube, 0.0)
        coul_force = np.sum(diff * inv_dist_cube[:, :, None], axis=1)
        trap_force = -r
        T = T0 * max(0.0, 1.0 - step / (anneal_fraction * steps))
        noise = rng.randn(N, 2) * T
        r += dt * (coul_force + trap_force + noise)

    return r_initial, r.copy()


def delaunay_sixfold_order(
    r: np.ndarray, bulk_fraction: float = 0.75, cutoff_factor: float = 1.8
) -> dict:
    """Compute Delaunay coordination numbers z_i and interior bond-orientational order |psi_6|."""
    N = len(r)
    dist = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    nn_median = float(np.median(dist.min(axis=1)))

    triangles = Delaunay(r).simplices
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[dist[edges[:, 0], edges[:, 1]] <= cutoff_factor * nn_median]

    vec = r[edges[:, 1]] - r[edges[:, 0]]
    phase = np.exp(6j * np.arctan2(vec[:, 1], vec[:, 0]))
    psi6_local = np.zeros(N, dtype=complex)
    coord = np.zeros(N, dtype=int)
    for side in (0, 1):
        np.add.at(psi6_local, edges[:, side], phase)
        np.add.at(coord, edges[:, side], 1)
    psi6_local = np.divide(psi6_local, coord, out=np.zeros_like(psi6_local), where=coord > 0)

    radii = np.linalg.norm(r, axis=-1)
    interior = (radii <= bulk_fraction * float(np.max(radii))) & (coord > 0)
    psi6_local_mean = float(np.mean(np.abs(psi6_local[interior])))
    psi6_global = abs(complex(np.mean(psi6_local[interior])))
    frac_z6 = float(np.mean(coord[interior] == 6))

    return {
        "psi6_local_mean": psi6_local_mean,
        "psi6_global_modulus": psi6_global,
        "interior_count": int(np.sum(interior)),
        "interior_z6_fraction": frac_z6,
        "median_nn_spacing": nn_median,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=120)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    r0, r_end = relax_cluster(N=args.N, steps=args.steps, seed=args.seed)
    U0, _ = potential_and_forces(r0)
    U1, f1 = potential_and_forces(r_end)
    order = delaunay_sixfold_order(r_end)

    print(f"=== Classical 2D Cluster Relaxation (N={args.N}, steps={args.steps}, seed={args.seed}) ===")
    print(f"Initial U/N = {U0 / args.N:.6f}, rms radius = {np.sqrt(np.mean(np.sum(r0**2, axis=1))):.4f}")
    print(f"Relaxed U/N = {U1 / args.N:.6f}, max residual |grad U| = {np.max(np.linalg.norm(f1, axis=1)):.3e}")
    print(
        f"Interior ({order['interior_count']} electrons): "
        f"mean|psi_6| = {order['psi6_local_mean']:.4f}, "
        f"|mean(psi_6)| = {order['psi6_global_modulus']:.4f}, "
        f"z=6 fraction = {order['interior_z6_fraction']:.1%}"
    )


if __name__ == "__main__":
    main()
