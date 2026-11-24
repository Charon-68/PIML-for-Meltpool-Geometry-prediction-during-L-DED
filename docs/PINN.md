# Thermal PINN (v1): formulation and how it is used

- **Code:** `src/pinn_ded/pinn/thermal.py`
- **Training:** `scripts/train_pinn.py` with `configs/pinn_v1.json`
- **Tables:** `scripts/build_pinn_table.py`
- **Calibrated model:** `pinn_ded.baselines.PinnBaseline`

## 1. Problem

A Gaussian laser moves at speed v over a semi-infinite substrate. In the laser frame (ξ = x − vt) the melt pool is quasi-steady, so time drops out of the problem.

| Quantity | Scaling |
|---|---|
| lengths | x\* = x / σ, where σ is the beam's Gaussian std (1/e² radius = 2σ) |
| temperature | T\* = (T − T₀) / Θ, with Θ = ηP / (k₀σ) |
| Péclet number | Pe = vσ / α₀ |
| power number | Q = Θ / (T_liq − T₀). The melt pool is {T\* ≥ 1/Q} |

k₀, ρ₀, cp₀ and α₀ are the SS316L values at T_ref = 1010.65 K, which is also where the constant-property Eagar–Tsai baseline evaluates them.

**Interior:**

```
div*( kappa(T) grad* T* ) + Pe * C(T) dT*/dxi* = 0
kappa = k(T)/k0,   C = rho(T) cp_app(T) / (rho0 cp0)
```

**Surface (z\* = 0):**

```
kappa dT*/dz* = exp(-r*^2/2)/(2 pi) - sigma/(k0 Theta) [h (T - T0) + eps sigma_SB (T^4 - T0^4)]
```

**Far field:** T\* → 0.

**Material model (SS316L):**
- **Solid properties:** k, cp and ρ are Mills (2002) polynomial fits, held constant above their 1573 K validity limit.
- **Latent heat:** 260 kJ/kg, added to cp as a Gaussian apparent heat capacity with std 60 K.
- **Liquid conductivity:** k_liq = f · k(1573 K). The factor f ∈ [1, 4] stands in for Marangoni convection.
- **Surface losses:** h = 20 W/m²K and ε = 0.4. Both are negligible at DED intensities (about 0.1% of the laser flux).

## 2. Hard physics backbone + bounded correction

With constant properties and no surface losses, the exact solution is the dimensionless Eagar–Tsai field G(x\*; Pe). It satisfies ∇²G + Pe ∂G/∂ξ = 0 and ∂G/∂z = q\* on the surface. The network learns a bounded multiplicative correction:

```
T* = G(x*; Pe) * exp(B),     B = 2 tanh( NN( asinh(xi/2), asinh(y^2/4), asinh(z/2), log Pe, log Q, log f ) )
```

- **Exact limit:** B = 0 reproduces Eagar–Tsai exactly. The last layer is zero-initialised, so training starts there.
- **Far field:** handled by construction, because G decays.
- **Symmetry in y:** exact, because the network sees y².
- **Bounded correction:** the factor is limited to [e⁻², e²]. The data-efficiency experiments showed unbounded learned corrections blowing up off-distribution.

Residuals are relative: each is divided by the local scale of G and ∇G, so near-source and far-field points get comparable weight. The G-terms of the divergence are expanded analytically, using ∇²G = −Pe ∂G/∂ξ. G and ∇G are precomputed once per collocation pool (256-node log-time quadrature).

**Verified by tests in `tests/test_pinn_thermal.py`:**
- G matches the closed-form solver.
- G solves the linear PDE to 1e-4 and the flux BC.
- With constant properties, a zero correction gives zero residual.

## 3. Training (run `runs/20261124-182055_pinn_v1`, commit `b6b37c6`)

- **No labels:** physics residuals only.
- **Parameter ranges:** Pe ∈ [0.005, 20], Q ∈ [0.5, 120], f ∈ [1, 4], which cover Akhavan, Feenstra and the expected Meltio range.
- **Collocation:**
  - 60k interior points, log-uniform in radius between 0.03 and 60 σ;
  - 20k surface points;
  - separate validation pools.
- **Network and optimiser:** 5×64 tanh MLP; Adam with cosine schedule from 1e-3 to 1e-5; 20k steps; about 10 min on a laptop CPU.
- **Result:** validation relative residual MSE of 6.9e-3 (PDE) and 8.7e-4 (BC), i.e. about 8% and 3% RMS.
- **Weakest region:** the mushy zone (1640–1700 K), at about 30% RMS. A 25 K mushy smoothing could not be learned (residual MSE 0.155 at 1,500 steps, against 0.043 at 60 K), so 60 K is a documented approximation.

## 4. Using it for geometry

The trained field is tabulated once: w\*(Pe, Q, f) and d\*(Pe, Q, f) on a 28 × 28 × 5 grid, found by an isotherm search taking about 5 s. A physical prediction is then:

```
w = sigma * w*(v sigma/alpha0, eta P/(k0 sigma dT_liq), f),   d likewise
```

Calibration matches the Eagar–Tsai baseline:
- η, plus σ when the spot size is unknown, plus optionally f, fitted per machine/source by least squares in log space;
- height from the mass balance with a fitted catchment.

This makes "Eagar–Tsai vs PINN" a direct comparison of the physics alone.

## 5. Known limitations (v1)

- **Bare substrate.** No added material enters the thermal problem, which is why height comes from a separate mass balance.
- **No fluid flow.** Its only stand-in is the isotropic liquid-conductivity factor f.
- **No evaporation or keyholing.** Source temperatures can exceed boiling.
- **Single material (316L).** Multi-material conditioning (FiLM on property vectors) is the planned v2.
- **No defect head yet.**
