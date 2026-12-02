# Carriers & Doping in Si and GaAs

From Fermi–Dirac statistics to capacitance–voltage profiling: a compact, fully reproducible
computational study of carrier statistics, donor freeze-out, hydrogenic donors, p–n junction electrostatics
and C–V doping profiling.


---

## Contents

- [Repository layout](#repository-layout) · [Quick start](#quick-start)
- [Part 1 – Fermi–Dirac statistics and intrinsic carriers](#1-fermidirac-statistics-and-intrinsic-carriers)
- [Part 2 – Si:P charge neutrality: freeze-out, exhaustion, intrinsic](#2-sip-charge-neutrality-freeze-out-exhaustion-intrinsic)
- [Part 3 – Hydrogenic donor and the Mott criterion](#3-hydrogenic-donor-and-the-mott-criterion)
- [Part 4 – Nonlinear Poisson solver for a p–n junction](#4-nonlinear-poisson-solver-for-a-pn-junction)
- [Part 5 – C–V profiling and Mott–Schottky analysis](#5-cv-profiling-and-mottschottky-analysis)
- [Part 6 – Assumptions and caveats](#6-assumptions-and-caveats)

---

## Repository layout

```
semiconductor-carriers-and-doping/
├── semicarriers/            # library code (one module per part)
│   ├── constants.py         #   physical constants, N_c/N_v prefactor
│   ├── intrinsic.py         #   Part 1: F_1/2, Boltzmann validity, Varshni, n_i(T), Arrhenius fit
│   ├── freezeout.py         #   Part 2: charge neutrality solver, freeze-out fits, regime boundaries
│   ├── donor.py             #   Part 3: hydrogenic donor, Mott criterion
│   ├── poisson.py           #   Part 4: damped-Newton nonlinear Poisson (equilibrium + reverse bias)
│   └── cv.py                #   Part 5: C = dQ/dV, Mott–Schottky, N_CV(W)
├── tests/test_physics.py    # analytic-limit sanity tests (pytest)
├── notebooks/               # the two original notebooks, unchanged
├── figures/                 # figures taken from the notebook outputs
└── requirements.txt · pyproject.toml · LICENSE · .github/workflows/tests.yml
```

| Original notebook | Contents | Now implemented in |
|---|---|---|
| `doping_and_carriers.ipynb` → `notebooks/01_intrinsic_carriers_and_freezeout.ipynb` | Parts 1–2 | `intrinsic.py`, `freezeout.py` |
| `carriers_and_doping02.ipynb` → `notebooks/02_donor_physics_pn_junction_cv.ipynb` | Parts 3–5 | `donor.py`, `poisson.py`, `cv.py` |

## Quick start

```bash
pip install -r requirements.txt     # NumPy >= 2.0 is required (np.trapezoid)
pytest -q                           # 8 analytic-limit tests
```

Units: lengths in cm, concentrations in cm⁻³, energies in eV (meV where stated), potentials in V.

---

## 1. Fermi–Dirac statistics and intrinsic carriers

### 1.1 Equations

**Electron density and the Fermi–Dirac integral.** For a parabolic conduction band,

$$
n = N_c\,F_{1/2}(\eta),\qquad
F_{1/2}(\eta)=\frac{2}{\sqrt{\pi}}\int_0^\infty \frac{\sqrt{x}}{1+e^{\,x-\eta}}\,dx,\qquad
\eta=\frac{E_F-E_c}{k_BT}.
$$

`fermi_dirac_half` evaluates this integral by adaptive quadrature (`scipy.integrate.quad`, tolerance $10^{-12}$).
For $\eta<0$ it uses the overflow-free form $e^{\eta}\sqrt{x}\,e^{-x}/(1+e^{\eta-x})$; for $\eta\ge0$ the integral
is split at the Fermi edge $x=\eta$.

**Effective density of states.**

### Effective density of states

$$
N_{c,v}(T) = 2\left(\frac{2\pi m^{\ast}_{e,h} k_B T}{h^{2}}\right)^{3/2}
$$

Writing the mass in units of the free-electron mass $m_0$:

$$
N_{c,v}(T) = C_{\mathrm{DOS}} \left(\frac{m^{\ast}}{m_0}\right)^{3/2} T^{3/2}
$$

where

$$
C_{\mathrm{DOS}} = 2\left(\frac{2\pi m_0 k_B}{h^{2}}\right)^{3/2}
$$

| Symbol | Meaning |
|---|---|
| $N_c$, $N_v$ | effective density of states of the conduction / valence band |
| $m_e^{\ast}$, $m_h^{\ast}$ | electron / hole density-of-states effective mass |
| $m_0$ | free-electron rest mass |
| $k_B$ | Boltzmann constant |
| $h$ | Planck constant |
| $T$ | absolute temperature |
**Boltzmann approximation and its failure point.** For $\eta\ll0$, $F_{1/2}\to e^{\eta}$, so $n\approx N_ce^{\eta}$.
The relative error is

$$
\varepsilon(\eta)=\frac{e^{\eta}-F_{1/2}(\eta)}{F_{1/2}(\eta)},
\qquad F_{1/2}(\eta)=e^{\eta}-\frac{e^{2\eta}}{2^{3/2}}+\dots
\;\Rightarrow\;\varepsilon\approx \frac{e^{\eta}}{2^{3/2}} .
$$

The 1 % threshold $\varepsilon(\eta^*)=0.01$ is found with Brent's method (`brentq`) on $\eta\in[-10,0]$.

**Intrinsic carrier concentration** (non-degenerate, $np=n_i^2$):

$$
n_{i}(T) = \sqrt{N_{c}N_{v}}\ \exp\left(-\frac{E_{g}(T)}{2k_{B}T}\right)
$$

Substituting $N_c$ and $N_v$ from the density-of-states expression:

$$
n_{i}(T) = C_{\mathrm{DOS}}\left(m_{e}^{\ast}m_{h}^{\ast}\right)^{3/4} T^{3/2}\ \exp\left(-\frac{E_{g}(T)}{2k_{B}T}\right)
$$

**Temperature-dependent gap (Varshni):**

$$
E_g(T)=E_g(0)-\frac{\alpha T^2}{T+\beta}.
$$

| | $m_e^*/m_0$ | $m_h^*/m_0$ | $E_g(0)$ (eV) | $\alpha$ (eV/K) | $\beta$ (K) |
|---|---|---|---|---|---|
| Si | 1.08 | 0.81 | 1.170 | $4.73\times10^{-4}$ | 636 |
| GaAs | 0.067 | 0.50 | 1.520 | $5.405\times10^{-4}$ | 204 |

**Arrhenius extraction.** Taking the logarithm,

$$
\ln\frac{n_i}{T^{3/2}}=\text{const}-\frac{E_g}{2k_B}\cdot\frac1T .
$$

The code fits against $x=1000/T$, so the extracted energy is $E_a=-2k_B\cdot1000\cdot\text{slope}$.

**What the fit really measures.** Because $E_g$ itself depends on $T$, the straight-line slope is the *local activation energy*

$$
E_a(T)=\frac{d\,(E_g/T)}{d\,(1/T)}=E_g(0)+\frac{\alpha\beta}{(1+\beta/T)^2},
$$

which is **not** $E_g(T)$: it tends to $E_g(0)$ as $T\to0$ and to $E_g(0)+\alpha\beta$ at high $T$.
The fitted values therefore sit well above $E_g(300\,\mathrm{K})$ – expected, not an error.

### 1.2 Results (from `notebooks/01_…`)

![Arrhenius plot of n_i](figures/nb1_arrhenius_ni.png)

| Material | $n_i(300\,\mathrm{K})$ (cm⁻³) | Fitted slope | Extracted $E_g$ (eV) |
|---|---|---|---|
| Si | $8.137\times10^{9}$ | −7.0354 | **1.2125** |
| GaAs | $2.171\times10^{6}$ | −9.0889 | **1.5664** |

---

## 2. Si:P charge neutrality: freeze-out, exhaustion, intrinsic

### 2.1 Equations

**Charge neutrality** (all acceptors ionised, $N_A^-=N_A$):

$$
n+N_A^-=p+N_D^+,\qquad p=\frac{n_i^2}{n},\qquad
n_i^2=N_cN_v\,e^{-E_g/k_BT}.
$$

**Ionised-donor fraction.** For a donor level $\Delta E_d=E_c-E_d$ below the band edge with ground-state degeneracy $g_d=2$,
using $n=N_ce^{(E_F-E_c)/k_BT}$:

$$
N_D^+=\frac{N_D}{1+g_d\,e^{(E_F-E_d)/k_BT}}
=\frac{N_D}{1+g_d\,\dfrac{n}{N_c}\,e^{\Delta E_d/k_BT}} .
$$

Parameters: $N_D=10^{16}$ cm⁻³, $\Delta E_d=45$ meV, $g_d=2$, Si DOS masses and Varshni gap from Part 1;
uncompensated ($N_A=0$) and compensated ($N_A=2\times10^{15}$ cm⁻³) cases, $T=25$–$800$ K.

**Solver.** The residual $f(n)=n+N_A-n_i^2/n-N_D^+(n)$ is strictly increasing in $n$, so it has a unique root.
`solve_electron_density` brackets it in $\ln n$ and uses `brentq` – no initial guess needed, no convergence failures.

**Three regimes**

| Regime | Condition | Result |
|---|---|---|
| Freeze-out, uncompensated | $n\approx N_D^+\ll N_D$ | $\displaystyle n\approx\sqrt{\frac{N_cN_D}{g_d}}\;e^{-\Delta E_d/2k_BT}$ → slope $-\Delta E_d/2k_B$ |
| Freeze-out, compensated | $n\ll N_A<N_D$, so $N_D^+\approx N_A$ | $\displaystyle n\approx\frac{N_c}{g_d}\,\frac{N_D-N_A}{N_A}\,e^{-\Delta E_d/k_BT}$ → slope $-\Delta E_d/k_B$ |
| Exhaustion | all donors ionised, $n_i\ll N_D-N_A$ | $n\approx N_D-N_A$ (flat) |
| Intrinsic | $n_i\gtrsim N_D$ | $n\to n_i$ (steep rise) |

The "slope doubling" of the title: the uncompensated freeze-out slope is **half** the compensated one.

**Extraction formulas** (fit window 35–65 K, $x=1000/T$):

$$
\Delta E_d^{\rm uncomp}=-2k_B\cdot1000\cdot\text{slope},\qquad
\Delta E_d^{\rm comp}=-k_B\cdot1000\cdot\text{slope}.
$$

**Prefactor bias.** In the analytic forms above $n\propto T^{3/4}$ (uncompensated) or $T^{3/2}$ (compensated) from $N_c(T)$,
so a raw Arrhenius fit overestimates $\Delta E_d$ by roughly $\tfrac32k_B\bar T\approx6$ meV at $\bar T\approx50$ K.
`fit_freezeout_energy(..., prefactor_power=p)` divides $T^{p}$ out first.

### 2.2 Results (from `notebooks/01_…`)

![Freeze-out](figures/nb1_freezeout_n_vs_T.png)

| Case | Extracted $\Delta E_d$ (meV) | Expected (meV) |
|---|---|---|
| Uncompensated ($N_A=0$) | **49.9** | ~45 |
| Compensated ($N_A=2\times10^{15}$ cm⁻³) | **48.1** | ~45 |

---

## 3. Hydrogenic donor and the Mott criterion

### 3.1 Equations

A shallow donor is a hydrogen atom embedded in a dielectric with an effective mass. Rescaling the Bohr model gives the effective Bohr radius

$$
a_{B}^{\ast} = a_{0}\,\frac{\varepsilon_{r}}{m^{\ast}/m_{0}}
$$

and the donor binding energy

$$
E_{d} = \mathrm{Ry}\,\frac{m^{\ast}/m_{0}}{\varepsilon_{r}^{2}}
$$

**Inputs:** $\varepsilon_{r} = 11.4$, $m^{\ast}/m_{0} = 0.322$ (conductivity/variational mass), $a_{0} = 0.529$ Å, $\mathrm{Ry} = 13.6$ eV.

**Central-cell correction.** The gap between the measured and hydrogenic binding energies is

$$
\delta_{cc} = E_{d}^{\mathrm{exp}} - E_{d}^{\mathrm{hydro}}
$$

with $E_{d}^{\mathrm{exp}} = 45.6$ meV for P in Si. It arises from the short-range core potential and valley–orbit splitting, which the screened-Coulomb model omits.

**Mott criterion.** Donor wavefunctions overlap and the system turns metallic when

$$
n_{c}^{1/3}\, a_{B}^{\ast} \approx 0.25
$$

so the critical density is

$$
n_{c} = \left(\frac{0.25}{a_{B}^{\ast}}\right)^{3}
$$

At 4.2 K a sample is classified as metallic if $N_{D} \geq n_{c}^{\mathrm{exp}} = 3.74\times10^{18}\ \mathrm{cm^{-3}}$ (Si:P experiment), and as insulating (carrier freeze-out) otherwise.


Inputs: $\varepsilon_r=11.4$, $m^*/m_0=0.322$ (conductivity/variational mass), $a_0=0.529$ Å, Ry = 13.6 eV.
The **central-cell correction** is the gap between measurement and the hydrogenic estimate,
$\delta_{cc}=E_d^{\rm exp}-E_d^{\rm hydro}$ with $E_d^{\rm exp}=45.6$ meV for P in Si.
It arises from the short-range core potential and valley–orbit splitting, which the screened-Coulomb model omits.

**Mott criterion** – donor wavefunctions overlap and the system turns metallic when

$$
n_{c}^{1/3}\ a_{B}^{\ast} \approx 0.25
$$

$$
n_{c} = \left(\frac{0.25}{a_{B}^{\ast}}\right)^{3}
$$

At 4.2 K a sample is classified metallic if $N_D\ge n_c^{\rm exp}=3.74\times10^{18}$ cm⁻³ (Si:P experiment), otherwise
insulating (carrier freeze-out).

### 3.2 Results (from `notebooks/02_…`)

| Quantity | Value |
|---|---|
| Effective Bohr radius $a_B^*$ | 1.87 nm (18.7 Å) |
| Hydrogenic $E_d$ | 33.70 meV |
| Experimental $E_d$ | 45.60 meV |
| Central-cell shift | +11.90 meV |
| $n_c$ (Mott criterion) | $2.38\times10^{18}$ cm⁻³ |
| $n_c$ (experimental) | $3.74\times10^{18}$ cm⁻³ |

Classification at 4.2 K: $10^{15}$–$10^{18}$ cm⁻³ insulating (freeze-out); $10^{19}$ cm⁻³ metallic.

---

## 4. Nonlinear Poisson solver for a p–n junction

### 4.1 Equations

**Poisson equation** for the electrostatic potential $\psi(x)$ (referenced to the intrinsic Fermi level):

$$
\frac{d^2\psi}{dx^2}=-\frac{q}{\varepsilon_s}\,\bigl(p-n+N_{\rm net}\bigr),
\qquad N_{\rm net}=N_D^+-N_A^- ,\quad E=-\frac{d\psi}{dx}.
$$

**Boltzmann carriers with quasi-Fermi potentials** $\varphi_p=0$ (p contact) and $\varphi_n=V_R$ (n contact):

$$
n=n_i\,e^{(\psi-V_R)/V_T},\qquad p=n_i\,e^{-\psi/V_T},\qquad V_T=\frac{k_BT}{q}=25.85\ \mathrm{mV}.
$$

The equilibrium case is $V_R=0$.

**Boundary conditions** (Dirichlet) come from local charge neutrality $p-n+N_{\rm net}=0$ in the contacts:

$$
\psi=\varphi\pm V_T\,\sinh^{-1}\!\frac{|N_{\rm net}|}{2n_i}
\quad(+\text{ for n-type},\ -\text{ for p-type}).
$$

**Discretisation.** Second-order central differences on a uniform grid ($\Delta x=x_{i+1}-x_i$):

$$
F_i=\frac{\psi_{i+1}-2\psi_i+\psi_{i-1}}{\Delta x^2}+\frac{q}{\varepsilon_s}\,(p_i-n_i+N_{{\rm net},i})=0 .
$$

**Damped Newton iteration.** The Jacobian is tridiagonal,

$$
J_{ii}=-\frac{2}{\Delta x^2}-\frac{q}{\varepsilon_sV_T}\,(n_i+p_i),\qquad
J_{i,i\pm1}=\frac{1}{\Delta x^2},
$$

and $J\,\delta\psi=-F$ is solved with `scipy.linalg.solve_banded`. Each update is rescaled so that
$\max|\delta\psi|\le2V_T$ (Bank–Rose-style damping); iteration stops at $\max|\delta\psi|<10^{-12}$ V.

**Depletion-approximation reference** (full depletion, abrupt junction):

$$
V_{bi}=V_T\ln\frac{N_AN_D}{n_i^2},\quad
x_p=\sqrt{\frac{2\varepsilon_sV_{bi}}{q}\frac{N_D}{N_A(N_A+N_D)}},\quad
x_n=\sqrt{\frac{2\varepsilon_sV_{bi}}{q}\frac{N_A}{N_D(N_A+N_D)}},
$$

$$
W=x_p+x_n,\qquad |E_{\max}|=\frac{qN_Ax_p}{\varepsilon_s}.
$$

**Diagnostics.** Two numerical widths are reported: $W_{50\%}$ = extent where $|\rho|\ge0.5\,q|N_{\rm net}|$, and
$W_Q=Q_+/(qN_{\rm eff})$ with $N_{\rm eff}^{-1}=N_A^{-1}+N_D^{-1}$ and $Q_+=\int\max(\rho,0)\,dx$.
Charge neutrality is checked via $|Q_{\rm net}|/Q_+$ with $Q_{\rm net}=\int\rho\,dx$.

### 4.2 Results (from `notebooks/02_…`)

![p–n equilibrium](figures/nb2_pn_junction_equilibrium.png)

Newton converged in 16 iterations (max $|\delta\psi|=1.72\times10^{-15}$ V).

| Metric | Depletion approx. | Nonlinear solver |
|---|---|---|
| $V_{bi}$ (V) | 0.755924 | 0.756025 |
| Peak field (V/cm) | 44141.94 | 42542.85 |
| Depletion width $W$ (µm) | 0.3425 | 0.3206 (50 % ρ) |
| Effective charge width (µm) | 0.3425 | 0.3309 ($Q/qN_{\rm eff}$) |

Integrated charge: $Q_+=4.418\times10^{-8}$, $Q_-=-4.416\times10^{-8}$, net $2.56\times10^{-11}$ C/cm²
(relative neutrality error $5.80\times10^{-4}$).

---

## 5. C–V profiling and Mott–Schottky analysis

### 5.1 Equations

**Differential capacitance** from the numerical charge on the lightly doped (n-side) plate:

$$
C(V_R)=\frac{dQ_n}{dV_R}\approx\frac{Q_n(V_R+\delta V)-Q_n(V_R-\delta V)}{2\,\delta V},\qquad\delta V=1\ \mathrm{mV},
\qquad Q_n=q\int_{x\ge0}\bigl(N_D-n\bigr)\,dx .
$$

A Poisson solve is done at $V_R\pm\delta V$ for every bias (warm-started from the previous solution).
$Q_n$ is the *uncompensated ionised-donor charge*; see [§ 6](#6-bug-found-in-the-original-cv-code-and-how-it-was-fixed) for why it is not simply $\int\rho\,dx$.

**Depletion-approximation reference** for a one-sided junction:

$$
C=\frac{\varepsilon_s}{W}=\sqrt{\frac{q\varepsilon_sN_{\rm eff}}{2\,(V_{bi}+V_R)}}
\;\Longleftrightarrow\;
\frac{1}{C^2}=\frac{2\,(V_{bi}+V_R)}{q\varepsilon_sN_{\rm eff}} .
$$

**Mott–Schottky analysis.** $1/C^2$ is linear in $V_R$ for uniform doping:

$$
N=\frac{2}{q\varepsilon_s\,s},\quad s=\frac{d(1/C^2)}{dV_R},\qquad
V_{bi}^{\rm extrap}=\frac{b}{s}\quad(\text{intercept }b\text{ of the fit }1/C^2=sV_R+b).
$$

**Profile reconstruction.** For non-uniform doping the apparent depth and doping at each bias are

$$
W=\frac{\varepsilon_s}{C},\qquad
N_{CV}(W)=\frac{2}{q\varepsilon_s\,\dfrac{d(1/C^2)}{dV_R}} ,
$$

so each bias point probes the doping at the depletion edge. The spatial resolution is limited by the
Debye length $L_D=\sqrt{\varepsilon_sk_BT/(q^2N)}\approx41$ nm at $10^{16}$ cm⁻³.

### 5.2 Results (from `notebooks/02_…`)

![C–V profiling](figures/nb2_cv_profiling_v1.png)

Case A (uniform $N_D=2\times10^{16}$ cm⁻³), printed output:

```
Reduced Effective Doping N_eff   : 1.9960e+16 cm^-3
Extracted Doping from 1/C^2 Slope: 3.2169e+16 cm^-3 (Error vs N_eff: 61.17%)
Analytical V_bi                  : 0.9108 V
Extrapolated V_bi (1/C^2 = 0)    : -16.4935 V
```

> **Note:** these C–V outputs do not agree with the depletion approximation (the plotted C(V) is nearly flat
> and the Case B reconstruction is not visible), which points to an issue in the C–V cells of the notebook
> (the plate-charge definition and the sign of the extrapolated $V_{bi}$). It has not been fixed in this version.

---

## 6. Assumptions and caveats

- **Boltzmann statistics** are used for carriers in Parts 2, 4, 5. Part 1 shows this is valid to 1 % only for $\eta<-3.56$
  ($n\lesssim8\times10^{17}$ cm⁻³ in Si at 300 K), so the $p^+$ side at $10^{19}$ cm⁻³ is outside strict validity.
  The $p^+$ side only serves as a plate here, but degeneracy is neglected.
- **Parameters are not mutually identical across parts.** Part 1 *computes* $n_i(300\,\mathrm{K})=8.14\times10^{9}$ cm⁻³ from DOS masses;
  Parts 4–5 *assume* the textbook $10^{10}$ cm⁻³. Part 3 uses $\varepsilon_r=11.4$ (hydrogenic model), Parts 4–5 use 11.7.
  Each choice follows the original notebooks; changing them is one-line edits (`Device(eps_r=..., n_i=...)`).
- **Freeze-out model:** constant $\Delta E_d=45$ meV, no excited donor states, no impurity-band conduction, no band-gap
  narrowing – so it cannot describe the metallic side of the Mott transition (Part 3).
- **Acceptors** are assumed fully ionised in Part 2.
- Numerical widths and peak fields in Part 4 depend on how "width" is defined (§ 4.2); the 3.6 % field difference is
  physical (finite Debye length), not an error.


