"""Out-of-the-box physics & mathematical self-consistency verification suite.

Run directly with:
    python verify_all.py
Executes in ~10-20 seconds on CPU with zero precomputed binary data files.
"""

from __future__ import annotations

import math
import time
import numpy as np

from beam_parameters_tables import (
    compute_table_I,
    compute_table_II,
    load_parameters,
    relativistic_beam_kinematics,
)
from classical_wigner_relax import delaunay_sixfold_order, potential_and_forces, relax_cluster
from pinem_attobunching import compute_pinem_bunching, compute_pinem_wigner
from qmc_wigner_dmc import (
    align_and_psi6,
    eval_slater_jastrow,
    run_fndmc,
    run_vmc,
    slater_upper_bound,
    static_structure_factor,
)


def check_beam_and_tables(params: dict) -> None:
    print("[Check 1] Relativistic beam kinematics, Table I & Table II ...")
    kin = relativistic_beam_kinematics(params)
    assert math.isclose(kin["gamma"], 1.391390236, rel_tol=1e-6)
    assert math.isclose(kin["beta"], 0.695314471, rel_tol=1e-6)
    assert math.isclose(kin["kappa_0"], 685.640951339, rel_tol=1e-8)

    t1 = compute_table_I(params)
    assert math.isclose(t1["E_pk_V_per_nm"], 0.123984, rel_tol=1e-3)
    assert math.isclose(t1["I_eq_GW_per_cm2"], 2.04, rel_tol=1e-2)

    t2 = compute_table_II(params)
    expected_sigma_um = {0.1: 3.194, 0.3: 1.529, 0.5: 1.086}
    expected_ec_meV = {0.1: 1.201, 0.3: 2.510, 0.5: 3.534}
    for row in t2:
        B = row["B_T"]
        assert math.isclose(B * (row["kappa"] ** 2), kin["kappa_0"] ** 2, rel_tol=1e-12)
        assert math.isclose(row["sigma_x_um"], expected_sigma_um[B], rel_tol=1e-3)
        assert math.isclose(row["E_C_meV"], expected_ec_meV[B], rel_tol=1e-3)
    print(f"          OK: kappa_0 = {kin['kappa_0']:.2f}, B=0.1-0.5 T scales & Table I/II verified.")


def check_pinem(params: dict) -> None:
    print("[Check 2] PINEM phase modulation & temporal Talbot attobunching ...")
    grid = params["beam_and_pinem"]["fig2_pinem_grid"]
    wig = compute_pinem_wigner(
        g=grid["g"],
        sigma=grid["sigma_db"],
        t_star=grid["t_star_wigner"],
        N=grid["N_wigner"],
        L=grid["L_db"],
        x_win=grid["x_window_wigner"],
    )
    # Gaussian envelope truncated at +/-L (L=16, sigma=3 -> erfc tail ~ 9.6e-8)
    assert math.isclose(wig["wavefunction_norm"], 1.0, abs_tol=1e-6)
    assert wig["marginal_x_max_error"] < 1e-10

    prop = compute_pinem_bunching(
        g=grid["g"],
        sigma=grid["sigma_db"],
        t_star_max=grid["t_star_max"],
        N_t=grid["N_t_star"],
        N=grid["N_prop"],
        L=grid["L_db"],
        x_win=grid["x_window_prop"],
    )
    assert math.isclose(prop["caustic_t_star"], 1.0 / (20.0 * (2 * math.pi) ** 2), rel_tol=1e-12)
    assert prop["wave_global_peak_density"] > 2.7
    print(
        f"          OK: Wigner norm={wig['wavefunction_norm']:.12f}, "
        f"marginal_err={wig['marginal_x_max_error']:.2e}, "
        f"caustic t_*={prop['caustic_t_star']:.5f}, wave peak={prop['wave_global_peak_t_star']:.5f}."
    )


def check_classical(params: dict) -> None:
    print("[Check 3] Classical 2D trap annealing relaxation (N=120, seed=42) ...")
    cfg = params["classical_relaxation"]
    r0, r_end = relax_cluster(
        N=cfg["N"],
        steps=cfg["steps"],
        dt=cfg["dt"],
        T0=cfg["noise_T0"],
        anneal_fraction=cfg["anneal_fraction"],
        init_sigma=cfg["init_sigma"],
        seed=cfg["seed"],
    )
    U0, _ = potential_and_forces(r0)
    U1, f1 = potential_and_forces(r_end)
    order = delaunay_sixfold_order(r_end, cutoff_factor=cfg["delaunay_cutoff_factor"])
    assert U1 < U0
    assert np.max(np.linalg.norm(f1, axis=1)) < 1e-2
    assert order["interior_z6_fraction"] > 0.90
    assert order["psi6_local_mean"] > 0.75
    print(
        f"          OK: U/N {U0/cfg['N']:.2f} -> {U1/cfg['N']:.4f}, "
        f"interior mean|psi_6| = {order['psi6_local_mean']:.4f} (z=6 fraction {order['interior_z6_fraction']:.1%})."
    )


def check_qmc_algebra_and_bounds(params: dict) -> None:
    print("[Check 4] Closed-shell QMC analytical identities, finite-diff & Slater E_ub ...")
    qmc = params["qmc_2d_trap"]
    N = qmc["N"]

    # 4a. Noninteracting limit kappa=0, alpha=1 must give E_L(R) == 385.0 identically for ANY R
    rng = np.random.default_rng(123)
    r_test = rng.normal(scale=1.5, size=(3, N, 2))
    e0, _, _, _ = eval_slater_jastrow(r_test, kappa=0.0, alpha=1.0, b=0.64)
    max_free_err = float(np.max(np.abs(e0 - qmc["exact_free_energy"])))
    assert max_free_err < 1e-10, f"Free-fermion eigenvalue check failed: err={max_free_err}"

    # 4b. Finite-difference audit of grad ln|Psi_T| and local kinetic energy at 1 T (kappa=685.64)
    kappa_1T = qmc["protocols"]["primary_1T"]["kappa"]
    alpha = qmc["trial_wavefunction"]["alpha_orb"]
    b = qmc["trial_wavefunction"]["b_jastrow"]
    r_fd = r_test[:1].copy() * 12.0  # typical 1 T cluster spread ~ O(kappa^{1/3})
    eps = 1e-4  # balances O(eps^2) truncation against IEEE roundoff in large log|Psi_T|

    e_ana, lp0, g_ana, _ = eval_slater_jastrow(r_fd, kappa_1T, alpha, b)
    r2_0 = 0.5 * float(np.sum(r_fd * r_fd))
    delta = r_fd[0, :, None, :] - r_fd[0, None, :, :]
    dist = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(dist, np.inf)
    v_coul = 0.5 * kappa_1T * float(np.sum(1.0 / dist))
    kin_ana = float(e_ana[0]) - r2_0 - v_coul

    g_fd = np.zeros_like(g_ana)
    lap_lp_fd = 0.0
    for i in range(N):
        for c in range(2):
            rp = r_fd.copy()
            rm = r_fd.copy()
            rp[0, i, c] += eps
            rm[0, i, c] -= eps
            _, lpp, gp, _ = eval_slater_jastrow(rp, kappa_1T, alpha, b)
            _, lpm, gm, _ = eval_slater_jastrow(rm, kappa_1T, alpha, b)
            g_fd[0, i, c] = (float(lpp[0]) - float(lpm[0])) / (2.0 * eps)
            lap_lp_fd += (float(gp[0, i, c]) - float(gm[0, i, c])) / (2.0 * eps)
    kin_fd = -0.5 * (lap_lp_fd + float(np.sum(g_ana * g_ana)))

    grad_rel_err = float(np.linalg.norm(g_ana - g_fd) / np.linalg.norm(g_fd))
    kin_rel_err = abs(kin_ana - kin_fd) / abs(kin_fd)
    assert grad_rel_err < 1e-7, f"Gradient FD mismatch: {grad_rel_err}"
    assert kin_rel_err < 1e-7, f"Kinetic FD mismatch: {kin_rel_err}"

    # 4c. Gauss-Laguerre scaled-Slater upper bound across all 10 published couplings
    max_ub_err = 0.0
    for row in qmc["published_benchmarks"]["energy_vs_kappa"]:
        ub = slater_upper_bound(N, row["kappa"])
        rel = abs(ub["E_ub_per_N"] - row["E_ub_per_N"]) / row["E_ub_per_N"]
        max_ub_err = max(max_ub_err, rel)
    assert max_ub_err < 1e-11
    print(
        f"          OK: free E0 err={max_free_err:.2e}, grad FD err={grad_rel_err:.2e}, "
        f"kin FD err={kin_rel_err:.2e}, all 10 E_ub(kappa) err={max_ub_err:.2e}."
    )


def check_live_vmc_dmc(params: dict) -> None:
    print("[Check 5] Live out-of-the-box VMC + FN-DMC + S(q)/|psi_6| run (N=55, kappa=10) ...")
    qmc = params["qmc_2d_trap"]
    N = qmc["N"]
    alpha = qmc["trial_wavefunction"]["alpha_orb"]
    b = qmc["trial_wavefunction"]["b_jastrow"]
    kappa = 10.0

    ub = slater_upper_bound(N, kappa)
    vmc = run_vmc(N, kappa, alpha=alpha, b=b, walkers=64, steps=450, seed=7)
    dmc = run_fndmc(
        vmc["positions"],
        kappa,
        alpha=alpha,
        b=b,
        tau=0.0025,
        burn_time=2.0,
        prod_time=2.0,
        ref_energy=vmc["energy_mean"],
        forward_lag=0.25,
        seed=8,
    )
    oriented, psi6 = align_and_psi6(dmc["positions"], bulk_radius=5.0)
    s0 = static_structure_factor(oriented, np.array([[0.0, 0.0]]))[0]

    assert math.isclose(s0, float(N), rel_tol=1e-12)
    assert dmc["energy_per_N"] < ub["E_ub_per_N"], (
        f"DMC energy {dmc['energy_per_N']} did not lower Slater upper bound {ub['E_ub_per_N']}"
    )
    # Published 256-walker kappa=10 benchmark is 64.887 hbar*omega; 64-walker live check agrees within <0.5%
    assert abs(dmc["energy_per_N"] - 64.8873) / 64.8873 < 5e-3
    assert dmc["acceptance"] > 0.90
    print(
        f"          OK: E_ub/N={ub['E_ub_per_N']:.3f}, VMC={vmc['energy_per_N']:.3f}, "
        f"FN-DMC={dmc['energy_per_N']:.3f} hbar*omega, S(0)={s0:.1f}, mean |psi_6|={psi6.mean():.3f}."
    )


def main() -> None:
    t0 = time.perf_counter()
    params = load_parameters()
    check_beam_and_tables(params)
    check_pinem(params)
    check_classical(params)
    check_qmc_algebra_and_bounds(params)
    check_live_vmc_dmc(params)
    dt = time.perf_counter() - t0
    print(f"\n[PASS] All out-of-the-box physics verification checks succeeded in {dt:.1f} s.")


if __name__ == "__main__":
    main()
