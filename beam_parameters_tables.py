"""Relativistic beam kinematics, optical field estimates (Table I), and sub-Tesla
parameter conversions (Table II).

Implements manuscript Eqs. (1)-(2) and Appendix A/B scaling relations directly from
``parameters.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

PARAM_PATH = Path(__file__).resolve().with_name("parameters.json")


def load_parameters(path: Path = PARAM_PATH) -> dict:
    """Load the shared repository parameter configuration."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def relativistic_beam_kinematics(params: dict) -> dict:
    """Compute relativistic electron-beam scales and Eq. (2) coupling constant kappa_0."""
    pc = params["physical_constants"]
    bp = params["beam_and_pinem"]

    c = pc["c_m_s"]
    e = pc["e_C"]
    hbar = pc["h_J_s"] / (2.0 * math.pi)
    k_B = pc["k_B_J_K"]
    m_e = pc["m_e_kg"]
    eps_0 = pc["eps_0_F_m"]

    E_k_J = bp["kinetic_energy_keV"] * 1e3 * e
    gamma = 1.0 + E_k_J / (m_e * c * c)
    beta = math.sqrt(1.0 - gamma ** -2)
    v0 = beta * c

    K_coul = e * e / (4.0 * math.pi * eps_0)
    a0 = hbar * hbar / (m_e * K_coul)  # standard Bohr radius
    m_trans = gamma * m_e
    m_long = (gamma ** 3) * m_e
    C_eff = K_coul / gamma  # coplanar Coulomb coefficient Eq. (1), Appendix B

    B_ref = bp["B_ref_T"]
    lq_1T = math.sqrt(2.0 * hbar / (e * B_ref))
    kappa_0 = math.sqrt(2.0 * hbar / (e * B_ref * a0 * a0))

    return {
        "c": c,
        "e": e,
        "hbar": hbar,
        "k_B": k_B,
        "m_e": m_e,
        "eps_0": eps_0,
        "gamma": gamma,
        "beta": beta,
        "v0": v0,
        "m_trans": m_trans,
        "m_long": m_long,
        "C_eff": C_eff,
        "a0": a0,
        "lq_1T": lq_1T,
        "kappa_0": kappa_0,
    }


def compute_table_I(params: dict) -> dict:
    """Compute illustrative PINEM optical field and sheet-spacing estimates (Table I)."""
    kin = relativistic_beam_kinematics(params)
    bp = params["beam_and_pinem"]

    lambda_L = bp["wavelength_nm"] * 1e-9
    omega_L = 2.0 * math.pi * kin["c"] / lambda_L
    L_phase = bp["effective_phase_path_um"] * 1e-6
    g_nom = bp["illustrative_g"]

    E_pk = g_nom * kin["hbar"] * omega_L / (kin["e"] * L_phase)
    I_eq = 0.5 * kin["eps_0"] * kin["c"] * E_pk * E_pk
    D_prime = kin["gamma"] * kin["v0"] * (lambda_L / kin["c"])

    g_min, g_max = bp["phase_amplitude_g_range"]
    mod_min_eV = g_min * kin["hbar"] * omega_L / kin["e"]
    mod_max_eV = g_max * kin["hbar"] * omega_L / kin["e"]

    return {
        "kinetic_energy_keV": bp["kinetic_energy_keV"],
        "gamma": kin["gamma"],
        "beta": kin["beta"],
        "wavelength_nm": bp["wavelength_nm"],
        "g_illustrative": g_nom,
        "g_range": [g_min, g_max],
        "modulation_eV_range": [mod_min_eV, mod_max_eV],
        "L_phase_um": bp["effective_phase_path_um"],
        "E_pk_V_per_nm": E_pk * 1e-9,
        "I_eq_GW_per_cm2": I_eq / 1e13,
        "inter_sheet_rest_spacing_um": D_prime * 1e6,
    }


def compute_table_II(params: dict) -> list[dict]:
    """Convert FN-DMC dimensionless radial factors f(B) into Table II physical scales."""
    kin = relativistic_beam_kinematics(params)
    bp = params["beam_and_pinem"]
    N = bp["representative_N"]
    Gamma_target = bp["thermal_coupling_target_Gamma"]
    aspect_ratio = bp["thin_sheet_aspect_ratio"]

    spatial = {
        row["B_T"]: row
        for row in params["qmc_2d_trap"]["published_benchmarks"]["subtesla_spatial_L0p5"]
    }
    energy_by_kappa = {
        round(row["kappa"], 3): row
        for row in params["qmc_2d_trap"]["published_benchmarks"]["energy_vs_kappa"]
    }

    rows = []
    for B in bp["B_subtesla_T"]:
        sp = spatial[B]
        omega_perp = kin["e"] * B / (2.0 * kin["m_trans"])
        lq = math.sqrt(2.0 * kin["hbar"] / (kin["e"] * B))
        kappa = lq / kin["a0"]
        f_B = sp["f_dimensionless"]

        sigma_x = f_B * lq
        a_eq = 2.0 * sigma_x / math.sqrt(N)
        n_bar = 1.0 / (math.pi * a_eq * a_eq)
        E_C = kin["C_eff"] / a_eq
        T_perp = E_C / (Gamma_target * kin["k_B"])
        eps_n = sigma_x * math.sqrt(kin["gamma"] * kin["k_B"] * T_perp / (kin["m_e"] * kin["c"] ** 2))
        tau_b = aspect_ratio * a_eq / (kin["gamma"] * kin["v0"])
        tau_C = math.sqrt(kin["m_trans"] * (a_eq ** 3) / kin["C_eff"])

        en = energy_by_kappa[round(kappa, 3)]
        rows.append(
            {
                "B_T": B,
                "kappa": kappa,
                "omega_perp_1e10_rad_s": omega_perp * 1e-10,
                "lq_nm": lq * 1e9,
                "hbar_omega_over_kB_K": kin["hbar"] * omega_perp / kin["k_B"],
                "f_dimensionless": f_B,
                "f_over_kappa_1_3": f_B / (kappa ** (1.0 / 3.0)),
                "sigma_x_um": sigma_x * 1e6,
                "a_eq_nm": a_eq * 1e9,
                "n_bar_um_m2": n_bar * 1e-12,
                "E_C_meV": E_C / kin["e"] * 1e3,
                "T_perp_K": T_perp,
                "eps_n_pm_rad": eps_n * 1e12,
                "tau_b_as": tau_b * 1e18,
                "tau_C_ps": tau_C * 1e12,
                "E_dmc_per_N": en["E_dmc_per_N"],
                "E_dmc_sem_per_N": en["E_dmc_sem_per_N"],
                "psi6_mean": sp["psi6_mean"],
                "psi6_sem": sp["psi6_sem"],
            }
        )
    return rows


def main() -> None:
    params = load_parameters()
    kin = relativistic_beam_kinematics(params)
    t1 = compute_table_I(params)
    t2 = compute_table_II(params)

    print("=== Relativistic Beam Kinematics (200 keV) ===")
    print(
        f"gamma = {kin['gamma']:.6f}, beta = {kin['beta']:.6f}, "
        f"kappa_0(1 T) = {kin['kappa_0']:.2f}, l_q(1 T) = {kin['lq_1T']*1e9:.2f} nm"
    )

    print("\n=== Table I: PINEM Optical Estimates ===")
    print(
        f"lambda_L = {t1['wavelength_nm']:.0f} nm, g = {t1['g_range'][0]:.0f}-{t1['g_range'][1]:.0f} "
        f"({t1['modulation_eV_range'][0]:.1f}-{t1['modulation_eV_range'][1]:.1f} eV)"
    )
    print(
        f"g = {t1['g_illustrative']:.0f}, L_phase = {t1['L_phase_um']:.1f} um -> "
        f"E_pk = {t1['E_pk_V_per_nm']:.3f} V/nm, I_eq = {t1['I_eq_GW_per_cm2']:.2f} GW/cm^2, "
        f"D' = {t1['inter_sheet_rest_spacing_um']:.2f} um"
    )

    print("\n=== Table II: Sub-Tesla Larmor Reference (N = 55, L = 0.5) ===")
    header = (
        f"{'B (T)':>6} {'kappa':>8} {'w_perp(1e10)':>12} {'lq(nm)':>8} {'sig_x(um)':>10} "
        f"{'a_eq(nm)':>9} {'EC(meV)':>8} {'T_p(K)':>7} {'eps_n(pm)':>10} "
        f"{'tau_b(as)':>10} {'tau_C(ps)':>10} {'f/k^(1/3)':>10}"
    )
    print(header)
    for r in t2:
        print(
            f"{r['B_T']:6.1f} {r['kappa']:8.1f} {r['omega_perp_1e10_rad_s']:12.3f} "
            f"{r['lq_nm']:8.1f} {r['sigma_x_um']:10.2f} {r['a_eq_nm']:9.0f} "
            f"{r['E_C_meV']:8.2f} {r['T_perp_K']:7.3f} {r['eps_n_pm_rad']:10.1f} "
            f"{r['tau_b_as']:10.0f} {r['tau_C_ps']:10.1f} {r['f_over_kappa_1_3']:10.3f}"
        )


if __name__ == "__main__":
    main()
