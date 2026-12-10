# MeanFieldDerivatives

Julia code accompanying *On the calculation of higher-order pressure derivatives in thermal field theories* (H. Gholami).

A model is any function `Φ(x, χ)` that returns the effective potential for external
variables `x` (for example `[T, μ]` or `[T, μ, eB]`) and internal variables `χ`
(condensates, gaps, vector fields, or a discretized self-energy). The pressure is
`P(x) = -Φ(x, χ̄(x))`, where `∂Φ/∂χ = 0` at `χ̄`.

```julia
include("src/MeanFieldDerivatives.jl"); using .MeanFieldDerivatives, ForwardDiff
include("src/models.jl")

Φ  = njl_potential()                       # 2SC, minimal RG-consistent scheme
x  = [40.0, 400.0]                         # T, μ in MeV
χ̄  = stationary_point(Φ, x, [15.0, 250.0]) # M, Δ

# hard way: closed formulas (envelope theorem, Schur complement, tangent contraction)
P0, ∇P, ∇²P, ∇³P = pressure_derivatives(Φ, x, χ̄)
sound_speed2(x, ∇P, ∇²P), heat_capacity_V(x, ∇²P)
tangent_plane_derivatives(Φ, x, χ̄)        # same, from P(x+δ) = -Φ(x+δ, χ̄+Sδ) + O(δ⁴); cost independent of N
pressure_coefficient(Φ, x, χ̄, (2, 2))      # ∂_T²∂_μ²P via the constrained-derivative operator

# easy way: the gap solver knows the implicit-function theorem
P(y) = pressure(Φ, y, χ̄)
ForwardDiff.hessian(P, x)                  # identical to ∇²P
```

## Contents

| file | content |
|---|---|
| `src/MeanFieldDerivatives.jl` | Newton solver, implicit-function-aware `gap_solution`, closed formulas, tangent-plane expansion, 𝒟 operator, response functions, finite differences, arbitrary-precision Gauss–Legendre quadrature |
| `src/models.jl` | vector-interaction quark gas (exact), RG-consistent NJL and 2SC (minimal / Δ / MΔ schemes), magnetized NJL (MFIR), minimal CMF, three-flavor NJL with χ = (φ_u, φ_d, φ_s, μ_V, μ_Q) for neutral matter in β-equilibrium, Hartree–Fock functional |
| `src/eostable.jl` | tabulated EoS for comparison: bicubic (natural) splines and central finite differences on a (T, μ) grid |
| `test/runtests.jl` | exactness against the closed-form model, hard way vs easy way for every model (to third order in β-equilibrium and next to the CMF critical endpoint), tangent-plane route, 2n+1 rule, finite-difference stencil, limits, explicit formulas, process derivatives |
| `scripts/generate.jl` | produces `data/*.csv` for all figures and tables |
| `scripts/make_figures.jl` | produces `../figures/*.pdf` and `../tables/*.tex` |
| `scripts/checks.jl` | numbers quoted only in the text: hard way vs easy way at test points and next to the CMF critical endpoint, cost of the fourth and fifth derivatives in the CMF model, 256-bit checks, comparison with the C++ library [mfderiv](https://github.com/PsiPhiDelta/mfderiv); writes `data/checks.txt` |
| `scripts/cmf_peak.jl` | CMF model near the critical endpoint: maxima of the baryon susceptibility by Newton's method, their width and scaling, the location of the endpoint, errors of each route against 256-bit references, and finite differences versus step at the maximum; writes `data/cmf_peak.txt` |

## Reproducing the paper

```sh
julia --project=code -e 'using Pkg; Pkg.instantiate()'
julia --project=code code/test/runtests.jl
julia --project=code -t 8 code/scripts/generate.jl   # or name sections: njl twosc fdscan mag cmf hf beta cost ...
julia --project=code code/scripts/make_figures.jl
julia --project=code code/scripts/checks.jl
julia --project=code code/scripts/cmf_peak.jl
```

Timings (Table II, section `cost` of `generate.jl`, and `checks.jl`) are for one core of an
Apple M4 Pro, with the first call (compilation) excluded and the minimum over repeated runs
for calls shorter than a second.

All models are generic in the number type: pass `R = BigFloat` to a model constructor
to get the same discretized potential in arbitrary precision.
