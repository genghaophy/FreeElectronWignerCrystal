# FreeElectronWignerCrystal — Out-of-the-Box Physics Verification Code

Minimalist, self-contained scientific Python implementation and parameter set for **transient attobunched free-electron Wigner crystallization** (*Toward light-controlled Wigner ordering in attosecond electron beams*).

Designed specifically for **out-of-the-box verification**: no large `.npz` archives, no framework boilerplate—every equation can be tested and re-run from scratch on any machine with `numpy`, `scipy`, and `matplotlib`.

## Repository Contents

| File | Physical Scope | Manuscript Reference |
| :--- | :--- | :--- |
| `parameters.json` | Exact SI constants, beam/laser settings, QMC protocols & published benchmark tables | Eqs. (1)–(2), Tables I–II, Figs. 2–3 |
| `beam_parameters_tables.py` | Relativistic kinematics ($\gamma, \beta, m_\perp, m_\parallel$), PINEM field estimates & sub-Tesla Larmor scale conversions | Eqs. (1)–(2), Tables I–II |
| `pinem_attobunching.py` | Quantum PINEM phase modulation, Wigner phase-space distribution & temporal Talbot attobunching | Appendix A Eqs. (A3)–(A5), Fig. 2(a,b) |
| `classical_wigner_relax.py` | Classical zero-temperature 2D trap relaxation ($N=120$) & Delaunay sixfold order $\|\psi_6\|$ | Appendix B Eqs. (B2), (B5), Fig. 2(c,d) |
| `qmc_wigner_dmc.py` | Scaled-Slater variational upper bound $E_{\mathrm{ub}}$, VMC, Fixed-Node DMC, forward walking & spatial/reciprocal observables $S(\mathbf{q}), n_{\mathrm{cond}}(\mathbf{r})$ | Eqs. (2), (B1), (B3)–(B4), (B6)–(B8), Fig. 3 |
| `verify_all.py` | Single-command analytical, finite-difference, and live VMC/FN-DMC verification suite (~30 s) | Full End-to-End Check |

## Quickstart

```bash
pip install -r requirements.txt
python3 verify_all.py
```

`verify_all.py` verifies from first principles:
1. **Relativistic beam kinematics & Tables I–II**: reproduces $\kappa_0 \simeq 685.64$ at $1\;\mathrm{T}$, optical peak field $E_{\mathrm{pk}}$, and all sub-Tesla Larmor scales ($B = 0.1, 0.3, 0.5\;\mathrm{T}$).
2. **PINEM & Talbot attobunching**: verifies Wigner normalization $\int |\psi|^2\,dx = 1$, exact momentum-marginal consistency, ray caustic $t_{*,c}$, and wave-optical peak compression.
3. **Classical 2D cluster ordering**: reproduces the exact `N = 120, seed = 42` relaxation trajectory into concentric outer shells and a sixfold-coordinated triangular interior ($z=6$ fraction $> 90\%$, mean local $|\psi_6| > 0.8$).
4. **White-box QMC algebra checks**: verifies exact noninteracting eigenenergy $E_0/N = 7\,\hbar\omega_\perp$ ($N=55$), centered finite-difference checks of both $\nabla\ln|\Psi_T|$ and local kinetic energy $T_{\mathrm{loc}}$ against analytical Slater-Jastrow formulas to `< 1e-7`, and Gauss–Laguerre $E_{\mathrm{ub}}(\kappa)$ across all 10 published couplings to `< 1e-11`.
5. **Live VMC + FN-DMC run**: executes an out-of-the-box VMC warmup and Fixed-Node DMC projection at $N=55, \kappa=10$, confirming $E_{\mathrm{DMC}}/N < E_{\mathrm{ub}}/N$ and $S(0) = N$.

## Individual CLI Runs

```bash
# Reproduce Tables I & II from parameters.json
python3 beam_parameters_tables.py

# Run PINEM Wigner + Talbot propagation diagnostics
python3 pinem_attobunching.py

# Run classical 2D trap relaxation for any particle number N
python3 classical_wigner_relax.py --N 120 --steps 10000 --seed 42

# Run live VMC + FN-DMC for closed-shell N (e.g., 10, 21, 55, 120) and any coupling kappa
python3 qmc_wigner_dmc.py --N 55 --kappa 10.0 --walkers 128 --burn-time 2.0 --prod-time 4.0

# Full 1 T (kappa = 685.64) production-scale protocol from Appendix B
python3 qmc_wigner_dmc.py --N 55 --kappa 685.6409513393246 --walkers 512 --tau 0.00125 --burn-time 100.0 --prod-time 120.0
```
