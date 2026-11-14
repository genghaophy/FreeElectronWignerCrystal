"""PINEM quantum phase modulation and temporal Talbot attobunching (Appendix A, Fig. 2a,b).

Dimensionless longitudinal units follow plotting/calculation conventions:
- Spatial coordinate xi = z_tilde / d_b (normalized by optical period d_b = 2*pi/q, so q = 2*pi).
- Dimensionless drift time t_* = hbar * t_d / (gamma^3 * m * d_b^2), related to
  Manuscript Eq. (A5) sideband dispersion parameter theta by theta = 2 * pi^2 * t_*.
"""

from __future__ import annotations

import math
import numpy as np


def compute_pinem_wigner(
    g: float = 20.0,
    sigma: float = 3.0,
    t_star: float = 0.0003,
    N: int = 4096,
    L: float = 16.0,
    x_win: float = 2.5,
) -> dict:
    """Compute the PINEM-modulated longitudinal Wigner function and momentum marginal."""
    x = np.linspace(-L, L, N, endpoint=False)
    dx = float(x[1] - x[0])
    q = 2.0 * math.pi

    psi_0 = np.exp(-(x ** 2) / (4.0 * sigma ** 2)) / ((2.0 * math.pi * sigma ** 2) ** 0.25)
    psi_mod = psi_0 * np.exp(1j * g * np.sin(q * x))

    # Exact quadratic free-space propagator exp(-i * (t_* / 2) * k^2)
    k = np.fft.fftfreq(N, d=dx) * (2.0 * math.pi)
    psi_t = np.fft.ifft(np.fft.fft(psi_mod) * np.exp(-1j * (t_star / 2.0) * (k ** 2)))
    wf_norm = float(np.sum(np.abs(psi_t) ** 2) * dx)

    x_mask_idx = np.where((x >= -x_win) & (x <= x_win))[0]
    W = np.zeros((N, len(x_mask_idx)), dtype=float)
    y_shifts = np.arange(-N // 2, N // 2)
    for col, idx in enumerate(x_mask_idx):
        corr = np.conj(psi_t[(idx + y_shifts) % N]) * psi_t[(idx - y_shifts) % N]
        W[:, col] = np.real(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(corr))) * dx)

    p_grid = np.fft.fftshift(np.fft.fftfreq(N, d=dx)) * (2.0 * math.pi)
    p_actual = p_grid / 2.0
    dp_actual = float(p_actual[1] - p_actual[0])
    W_standard = W / math.pi

    # Wigner marginal check over p: integral W_standard(x, p) dp == |psi_t(x)|^2
    marginal_x = np.sum(W_standard, axis=0) * dp_actual
    marginal_x_err = float(np.max(np.abs(marginal_x - np.abs(psi_t[x_mask_idx]) ** 2)))

    psi_p = np.fft.fftshift(np.fft.fft(psi_t)) * dx / math.sqrt(2.0 * math.pi)
    rho_p = np.abs(psi_p) ** 2

    return {
        "x": x,
        "x_mask_idx": x_mask_idx,
        "W_pi_hbar": W,
        "W_standard": W_standard,
        "p_physical": -p_actual,
        "p_freq": p_grid,
        "rho_p": rho_p,
        "q": q,
        "t_star": t_star,
        "theta_eqA5": 2.0 * (math.pi ** 2) * t_star,
        "wavefunction_norm": wf_norm,
        "marginal_x_max_error": marginal_x_err,
    }


def compute_pinem_bunching(
    g: float = 20.0,
    sigma: float = 3.0,
    t_star_max: float = 0.0015,
    N_t: int = 600,
    N: int = 65536,
    L: float = 16.0,
    x_win: float = 1.5,
) -> dict:
    """Compute longitudinal spatiotemporal compression map rho(xi, t_*) and focal caustics."""
    x = np.linspace(-L, L, N, endpoint=False)
    dx = float(x[1] - x[0])
    k = np.fft.fftfreq(N, d=dx) * (2.0 * math.pi)
    q = 2.0 * math.pi

    psi_0 = np.exp(-(x ** 2) / (4.0 * sigma ** 2)) / ((2.0 * math.pi * sigma ** 2) ** 0.25)
    psi_mod = psi_0 * np.exp(1j * g * np.sin(q * x))
    psi_k = np.fft.fft(psi_mod)

    t_stars = np.linspace(0.0, t_star_max, N_t)
    x_mask_idx = np.where((x >= -x_win) & (x <= x_win))[0]
    heatmap = np.zeros((N_t, len(x_mask_idx)), dtype=float)

    t_caustic = 1.0 / (g * (q ** 2))
    best_idx = 0
    best_peak = 0.0
    for idx, ts in enumerate(t_stars):
        rho = np.abs(np.fft.ifft(psi_k * np.exp(-1j * (ts / 2.0) * (k ** 2)))) ** 2
        heatmap[idx, :] = rho[x_mask_idx]
        if abs(ts - t_caustic) < 0.0002:
            pk = float(np.max(rho))
            if pk > best_peak:
                best_peak = pk
                best_idx = idx

    # Extended wave-optics search to pinpoint global interference focus slightly past ray caustic
    t_ext = np.linspace(0.0012, 0.0018, 241)
    wave_peaks = [
        float(np.max(np.abs(np.fft.ifft(psi_k * np.exp(-1j * (th / 2.0) * (k ** 2)))) ** 2))
        for th in t_ext
    ]
    wave_idx = int(np.argmax(wave_peaks))

    return {
        "x": x,
        "x_mask_idx": x_mask_idx,
        "t_stars": t_stars,
        "thetas_eqA5": 2.0 * (math.pi ** 2) * t_stars,
        "heatmap": heatmap,
        "caustic_t_star": t_caustic,
        "caustic_theta_eqA5": 2.0 * (math.pi ** 2) * t_caustic,
        "window_peak_t_star": float(t_stars[best_idx]),
        "window_peak_density": best_peak,
        "wave_global_peak_t_star": float(t_ext[wave_idx]),
        "wave_global_peak_density": wave_peaks[wave_idx],
    }


def main() -> None:
    wig = compute_pinem_wigner()
    prop = compute_pinem_bunching()
    print("=== Fig. 2(a): PINEM Wigner Distribution (g=20, sigma=3*d_b, t_*=3e-4) ===")
    print(f"theta (Eq. A5) = {wig['theta_eqA5']:.6f}")
    print(f"wavefunction norm = {wig['wavefunction_norm']:.12f}")
    print(f"Wigner p-marginal max error = {wig['marginal_x_max_error']:.3e}")
    print(f"max momentum marginal rho_p = {float(np.max(wig['rho_p'])):.6f}")

    print("\n=== Fig. 2(b): Talbot Compression Dynamics ===")
    print(f"ray-optics caustic t_*,c = {prop['caustic_t_star']:.6e} (theta_c = {prop['caustic_theta_eqA5']:.6f})")
    print(f"display-window peak t_* = {prop['window_peak_t_star']:.6f}, peak rho = {prop['window_peak_density']:.4f}")
    print(f"global wave-optical peak t_*,max = {prop['wave_global_peak_t_star']:.6f}, peak rho = {prop['wave_global_peak_density']:.4f}")


if __name__ == "__main__":
    main()
