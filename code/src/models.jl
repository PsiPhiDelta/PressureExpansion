# Effective potentials Φ(x, χ) used in the examples. All energies in MeV.
# Every model is generic in its number type: pass `R = BigFloat` to build an
# arbitrary-precision version of exactly the same discretized potential.

using LinearAlgebra
using ForwardDiff
using .MeanFieldDerivatives: gauss_legendre, graded_breaks, integrate

# Branch conditions must compare primal values only: for dual numbers with equal
# values but different partials, ForwardDiff ≥ 1.0 evaluates `a > b` as true.
primal(x::ForwardDiff.Dual) = primal(ForwardDiff.value(x))
primal(x) = x
gt(a, b) = primal(a) > primal(b)

# smooth |x| at temperature T:  |x| + 2T ln(1 + e^{-|x|/T}) = 2T ln(2 cosh(x/2T))
sabs(x, T) = iszero(T) ? abs(x) : abs(x) + 2T * log1p(exp(-abs(x) / T))
# thermal part for an energy ε ≥ 0:  2T ln(1 + e^{-ε/T})
therm(ε, T) = iszero(T) ? zero(ε) : 2T * log1p(exp(-ε / T))
# sabs(x, T) - x, evaluated without cancellation for large x
sabs_minus(x, T) = (gt(x, 0) ? zero(x) : -2x) + therm(abs(x), T)
# T ln(1 + e^{-x/T}) for any sign of x (Fermi–Dirac grand potential per mode)
fermi(x, T) = sabs_minus(x, T) / 2

# ---------------------------------------------------------------------------
# 1. Massless quarks with a repulsive vector interaction (exactly solvable)
# ---------------------------------------------------------------------------
# Ω_eff(T, μ; μ̃) = -P_free(T, μ̃) - (μ - μ̃)²/(4 G_V); the stationary point is a
# maximum in μ̃ (vector mean field), μ̃ = μ - 2 G_V n.

free_quark_pressure(T, m; g = 12) =
    g * (7 * (π * T)^2 * T^2 / 360 + m^2 * T^2 / 12 + m^4 / 24 / π / π)

function vector_quark_gas(; g = 12, GV = 5.0e-6)
    return (x, χ) -> -free_quark_pressure(x[1], χ[1]; g) - (x[2] - χ[1])^2 / (4GV)
end

"""Closed-form pressure of the vector quark gas (hyperbolic root of the cubic gap equation)."""
function vector_quark_gas_exact(; g = 12, GV = 5.0e-6)
    function μ̃(T, μ)
        c = 3 * (π * one(T))^2 / (g * (GV * one(T)))  # constants in the precision of T
        p = (π * T)^2 + c                               # μ̃³ + p μ̃ + q = 0
        q = -c * μ
        -2 * sqrt(p / 3) * sinh(asinh(3q / (2p) * sqrt(3 / p)) / 3)
    end
    return x -> (m = μ̃(x[1], x[2]);
                 free_quark_pressure(x[1], m; g) + (x[2] - m)^2 / (4GV))
end

# ---------------------------------------------------------------------------
# 2. Two-flavor RG-consistent NJL model with 2SC pairing (λ → ∞)
# The medium divergence ∝ μ²Δ² ln λ is removed by the counterterm
# 2N_f μ²Δ² ∫_{p>Λ} 𝓑(p): minimal scheme 𝓑 = 1/p³ (default), Δ scheme
# 𝓑 = (p² + Δ²)^{-3/2}, MΔ scheme 𝓑 = (p² + M² + Δ²)^{-3/2}.
# ---------------------------------------------------------------------------

Base.@kwdef struct NJLParams
    Λ::Float64 = 587.9
    Gs::Float64 = 2.44 / 587.9^2
    Gd::Float64 = 2.44 / 587.9^2
    m0::Float64 = 5.6
    Nf::Int = 2
    scheme::Symbol = :min          # :min, :Δ or :MΔ
end

"""
    njl_potential(par; diquarks = true, T = nothing, R = Float64, nodes = 16, levels = 14)

Effective potential Φ(x, χ) of the two-flavor RG-consistent NJL model.
`x = [T, μ]`, or `x = [μ]` when a fixed temperature `T` is given (use `T = 0`
for zero temperature). `χ = [M, Δ]` with diquarks, `χ = [M]` without.
"""
function njl_potential(par::NJLParams = NJLParams(); diquarks = true, T = nothing,
                       R = Float64, nodes = 16, levels = 14)
    rule, tail = gauss_legendre(R, nodes), gauss_legendre(R, 2nodes)
    Λ, Gs, Gd, m0 = R(par.Λ), R(par.Gs), R(par.Gd), R(par.m0)
    Nf, scheme = par.Nf, par.scheme
    scheme in (:min, :Δ, :MΔ) || error("unknown scheme $scheme")

    function Ω(T, μ, M, Δ)
        E(p) = sqrt(p^2 + M^2)
        ε(x) = iszero(Δ) ? abs(x) : sqrt(x^2 + Δ^2)
        pF = gt(μ^2, M^2) ? sqrt(μ^2 - M^2) : zero(μ * M)
        # p < Λ: vacuum + medium, quasiparticles ε∓ (red/green) and |E ∓ μ| (blue)
        function inner(p)
            e = E(p)
            p^2 * (sabs(ε(e - μ), T) + sabs(ε(e + μ), T) +
                   (sabs(e - μ, T) + sabs(e + μ, T)) / 2)
        end
        # p > Λ: convergent medium part after the vacuum and μ²Δ² subtractions
        function outer(p)
            e = E(p)
            W2 = e^2 + Δ^2
            W = sqrt(W2)
            εm, εp = ε(e - μ), ε(e + μ)
            # inv() keeps nested dual numbers finite where the denominators reach ~1e20 in the tail
            A = gt(W2, 2μ^2) ? 8μ^2 * Δ^2 * inv(εp * εm + W2 - μ^2) * inv(εp + εm + 2W) :
                            εm + εp - 2W                       # = ε₋ + ε₊ - 2W
            𝓑 = scheme === :min ? inv(p)^3 : scheme === :Δ ? inv(sqrt(p^2 + Δ^2))^3 : inv(W)^3
            p^2 * (A - μ^2 * Δ^2 * 𝓑 + therm(εm, T) + therm(εp, T) +
                   (sabs_minus(e - μ, T) + sabs_minus(e + μ, T)) / 2)
        end
        ps = 3Λ + 2abs(μ) + 60T
        I = integrate(inner, graded_breaks(zero(pF), gt(pF, Λ) ? Λ : pF, Λ; levels), rule) +
            integrate(outer, graded_breaks(Λ, gt(pF, Λ) ? pF : Λ, ps; levels), rule) +
            integrate(u -> outer(ps / u) * ps / u^2, [zero(ps), one(ps)], tail)
        return -Nf * I / π / π + (M - m0)^2 / (4Gs) + Δ^2 / (4Gd)
    end

    z = zero(R)
    if T === nothing
        return diquarks ? ((x, χ) -> Ω(x[1], x[2], χ[1], χ[2])) :
                          ((x, χ) -> Ω(x[1], x[2], χ[1], z))
    else
        Tf = R(T)
        return diquarks ? ((x, χ) -> Ω(Tf, x[1], χ[1], χ[2])) :
                          ((x, χ) -> Ω(Tf, x[1], χ[1], z))
    end
end

# ---------------------------------------------------------------------------
# 3. Minimal chiral mean-field (CMF) model: nucleons + σ, ζ, ω
# ---------------------------------------------------------------------------
# Symmetric nuclear matter, scalar fields σ, ζ (chiral potential with χ frozen
# at χ₀) and the repulsive vector field ω (C4 parameters of the CMF++ code).
# The stationary point is a minimum in (σ, ζ) and a maximum in ω.

Base.@kwdef struct CMFParams
    k0::Float64 = 2.37321880
    k1::Float64 = 1.39999998
    k2::Float64 = -5.54911336
    k3::Float64 = -2.65241888
    χ0::Float64 = 401.933763
    ϵ::Float64 = 2 / 33
    σ0::Float64 = -93.3
    ζ0::Float64 = -106.56
    fπ::Float64 = 93.3
    fK::Float64 = 122.0
    mπ::Float64 = 139.0
    mK::Float64 = 498.0
    gNσ::Float64 = -9.83
    gNζ::Float64 = 1.22
    gNω::Float64 = 11.90
    g4::Float64 = 38.90
    mω::Float64 = 780.562988
    m0::Float64 = 150.0
    γ::Int = 4                     # spin × isospin degeneracy
end

"""
    cmf_potential(par; T = nothing, R = Float64, nodes = 16, levels = 14)

Φ(x, χ) with `x = [T, μ_B]` (or `[μ_B]` at fixed `T`) and `χ = [σ, ζ, ω]`.
"""
function cmf_potential(par::CMFParams = CMFParams(); T = nothing, R = Float64,
                       nodes = 16, levels = 14)
    rule = gauss_legendre(R, nodes)
    k0, k1, k2, k3, χ0, ϵ = R(par.k0), R(par.k1), R(par.k2), R(par.k3), R(par.χ0), R(par.ϵ)
    σ0, ζ0, fπ, fK, mπ, mK = R(par.σ0), R(par.ζ0), R(par.fπ), R(par.fK), R(par.mπ), R(par.mK)
    gNσ, gNζ, gNω, g4, mω, m0 = R(par.gNσ), R(par.gNζ), R(par.gNω), R(par.g4), R(par.mω), R(par.m0)
    γ = par.γ
    s2 = sqrt(R(2))

    # U = -(L_scal + L_esb), up to constants
    U(σ, ζ) = k0 * χ0^2 * (σ^2 + ζ^2) / 2 - k1 * (σ^2 + ζ^2)^2 - k2 * (σ^4 / 2 + ζ^4) -
              k3 * χ0 * σ^2 * ζ - ϵ / 3 * χ0^4 * log(σ^2 * ζ / (σ0^2 * ζ0)) +
              mπ^2 * fπ * σ + (s2 * mK^2 * fK - mπ^2 * fπ / s2) * ζ
    # true vacuum (the rounded published parameters leave (σ0, ζ0) off-stationary at 1e-4)
    χvac = MeanFieldDerivatives.stationary_point((_, c) -> U(c[1], c[2]), [zero(R)], [σ0, ζ0])
    Uvac = U(χvac...)

    function Ω(T, μ, σ, ζ, ω)
        m = m0 + gNσ * σ + gNζ * ζ                       # nucleon effective mass
        μs = μ - gNω * ω                                 # effective chemical potential
        pF = gt(μs^2, m^2) ? sqrt(μs^2 - m^2) : zero(μs * m)
        phi = iszero(T) ? pF : pF + sqrt(120 * abs(m) * T + 3600 * T^2)
        nucl(p) = (e = sqrt(p^2 + m^2); p^2 * (fermi(e - μs, T) + fermi(e + μs, T)))
        ΩN = -γ * integrate(nucl, graded_breaks(zero(pF), pF, phi; levels), rule) / 2 / π / π
        return U(σ, ζ) - Uvac - mω^2 * ω^2 / 2 - g4 * ω^4 + ΩN
    end

    if T === nothing
        return (x, χ) -> Ω(x[1], x[2], χ[1], χ[2], χ[3])
    else
        Tf = R(T)
        return (x, χ) -> Ω(Tf, x[1], χ[1], χ[2], χ[3])
    end
end

# ---------------------------------------------------------------------------
# 4. Two-flavor NJL model in a magnetic field (MFIR, medium unregularized)
# ---------------------------------------------------------------------------
# Ω = (M - m)²/(4G) + Ω_vac(M) + Ω_mag(M, B) + Ω_med(T, μ, B; M)       [MFIR]
#   Ω_vac = -N_c N_f/(8π²) [Λ ε_Λ (2Λ² + M²) - M⁴ ln((Λ + ε_Λ)/M)]
#   Ω_mag = -N_c Σ_f β_f²/(2π²) [ζ'(-1, x_f) - (x_f² - x_f) ln(x_f)/2 + x_f²/4]
#   Ω_med = -N_c Σ_f β_f/(2π²) Σ_n g_n ∫_0^∞ dp [f(E_n - μ) + f(E_n + μ)]
# with β_f = |q_f| eB, x_f = M²/(2β_f), E_n² = p² + M² + 2nβ_f, g_n = 2 - δ_n0,
# f(x) = T ln(1 + e^{-x/T}). Setting B → 0 recovers the RG-consistent model above.

const _BERN = (-1 // 30, 1 // 42, -1 // 30, 5 // 66, -691 // 2730, 7 // 6, -3617 // 510, 43867 // 798)

"""
    zeta_prime_m1(x) = ∂ζ(s, x)/∂s at s = -1   (Hurwitz zeta, x > 0)

Upward recurrence ζ'(-1, x) = ζ'(-1, x+1) - x ln x to x ≥ 10, then the
asymptotic series. Elementary functions only, hence AD-transparent.
"""
function zeta_prime_m1(x)
    s = zero(x)
    while primal(x) < 10
        s -= x * log(x)
        x += 1
    end
    a = (x^2 / 2 - x / 2 + one(x) / 12) * log(x) - x^2 / 4 + one(x) / 12
    for (k, B) in enumerate(_BERN)
        a -= B / (2k * (2k + 1) * (2k + 2)) * x^(-2k)
    end
    return a + s
end

Base.@kwdef struct MagNJLParams
    Λ::Float64 = 587.9
    G::Float64 = 2.44 / 587.9^2
    m0::Float64 = 5.6
    Nc::Int = 3
    charges::NTuple{2,Rational{Int}} = (2 // 3, -1 // 3)
end

"""
    magnetized_njl_potential(par; R = Float64, nodes = 12, levels = 8, cut = 40)

Φ(x, χ) with `x = [T, μ, eB]` (eB in MeV²) and `χ = [M]`.
"""
function magnetized_njl_potential(par::MagNJLParams = MagNJLParams(); R = Float64,
                                  nodes = 12, levels = 8, cut = 40)
    rule = gauss_legendre(R, nodes)
    Λ, G, m0 = R(par.Λ), R(par.G), R(par.m0)
    Nc = par.Nc
    qs = map(q -> R(abs(q)), par.charges)

    function Ω(T, μ, eB, M)
        εΛ = sqrt(Λ^2 + M^2)
        Ωvac = -Nc * length(qs) / (8 * π * π) * (Λ * εΛ * (2Λ^2 + M^2) - M^4 * log((Λ + εΛ) / abs(M)))
        Ωmag = zero(Ωvac)
        Ωmed = zero(Ωvac)
        for q in qs
            β = q * eB
            xf = M^2 / (2β)
            Ωmag -= Nc * β^2 / (2 * π * π) *
                    (zeta_prime_m1(xf) - (xf^2 - xf) * log(xf) / 2 + xf^2 / 4)
            # Landau levels with non-negligible thermal/Fermi-sea weight
            nmax = floor(Int, (primal(abs(μ) + cut * T)^2 - primal(M)^2) / (2 * primal(β)))
            for n in 0:max(nmax, -1)
                mn = sqrt(M^2 + 2n * β)
                pF = gt(μ^2, mn^2) ? sqrt(μ^2 - mn^2) : zero(μ * mn)
                f(e) = fermi(e - μ, T) + fermi(e + μ, T)
                # p < 3m_n: p = m_n sinh t removes the branch point at p = ±i m_n;
                # p > 3m_n: plain momenta (exponential thermal tail), graded to p_F
                tc = asinh(3 * one(mn))
                tA = gt(pF, 3mn) ? tc : asinh(pF / mn)
                IA = integrate(t -> (e = mn * cosh(t); e * f(e)), graded_breaks(zero(tA), tA, tc; levels), rule)
                pB = gt(pF, 3mn) ? pF : 3mn
                phi = iszero(T) ? pB : pB + sqrt(3cut * mn * T + (cut * T)^2)
                IB = integrate(p -> f(sqrt(p^2 + mn^2)), graded_breaks(3mn, pB, phi; levels), rule)
                Ωmed -= (n == 0 ? 1 : 2) * Nc * β / (2 * π * π) * (IA + IB)   # dp = m_n cosh t dt is in the integrand
            end
        end
        return (M - m0)^2 / (4G) + Ωvac + Ωmag + Ωmed
    end
    return (x, χ) -> Ω(x[1], x[2], x[3], χ[1])
end

# ---------------------------------------------------------------------------
# 5. A functional example: Φ-derivable Hartree–Fock Fermi gas
# ---------------------------------------------------------------------------
# The internal variable is the whole occupation function n(p) (discretized on N
# Gauss–Legendre momenta), i.e. an N-dimensional χ. With a finite-range force
# the Fock self-energy depends on momentum:
#   Ω[n] = γ ∫_p [(ε_p - μ) n_p + T s(n_p)] + (γ/2) ∫_p ∫_q n_p K(p, q) n_q,
#   s(n) = n ln n + (1 - n) ln(1 - n),  K = γ V(0) - V̄(p, q)   (Hartree - Fock),
# stationary at n_p = 1/(e^{(ε_p + Σ_p - μ)/T} + 1), Σ_p = ∫_q K(p, q) n_q.
# V(k) = V₀ exp(-k²/L²); V̄ is its angular average.

"""
    hf_functional(; N = 64, pmax = 600.0, m = 939.0, γ = 4, V0 = 7.0e-5, L = 400.0)

Returns `(Φ, p, solve, blocks)`: Φ(x, n) with x = [T, μ] (μ without rest mass), the
momentum grid, and `solve(x)` giving the self-consistent n̄ (fixed-point
iteration followed by Newton polishing). `solve(x; n0, polish = false)` starts the
fixed-point iteration from `n0` and skips the Newton polishing, which needs H.
`blocks(x, n)` returns H = Φ_nn and Φ_nx assembled from the structure of Φ, a
diagonal entropy term plus the weighted kernel, instead of by AD.
"""
function hf_functional(; N = 64, pmax = 600.0, m = 939.0, γ = 4, V0 = 7.0e-5, L = 400.0)
    ξ, w = gauss_legendre(Float64, N)
    p = pmax / 2 .* (ξ .+ 1)
    W = pmax / 2 .* w .* p .^ 2 ./ (2π^2)                   # ∫ d³p/(2π)³ ≈ Σ W_i
    ε = p .^ 2 ./ (2m)
    Vbar(a, b) = (u = 4a * b / L^2; V0 * exp(-(a - b)^2 / L^2) * (u < 1e-8 ? 1 - u / 2 : -expm1(-u) / u))
    K = [γ * V0 - Vbar(p[i], p[j]) for i in 1:N, j in 1:N]
    s(n) = n * log(n) + (1 - n) * log1p(-n)
    Φ(x, n) = γ * sum(W .* ((ε .- x[2]) .* n .+ x[1] .* s.(n))) +
              γ / 2 * dot(W .* n, K * (W .* n))
    function solve(x; tol = 1e-15, n0 = nothing, polish = true)
        T, μ = x
        n = n0 === nothing ? @.(1 / (exp((ε - μ) / T) + 1)) : copy(n0)
        for _ in 1:5000
            Σ = K * (W .* n)
            nnew = @. 1 / (exp((ε + Σ - μ) / T) + 1)
            δ = maximum(abs.(nnew .- n))
            n = 0.5 .* n .+ 0.5 .* nnew
            δ < tol && break
        end
        return polish ? MeanFieldDerivatives.stationary_point(Φ, x, n) : n
    end
    function blocks(x, n)
        H = γ .* (W .* K .* W')
        for i in eachindex(n)
            H[i, i] += γ * W[i] * x[1] / (n[i] * (1 - n[i]))
        end
        return H, γ .* hcat(W .* (log.(n) .- log1p.(-n)), -W)     # Φ_nT, Φ_nμ
    end
    return Φ, p, solve, blocks
end

# ---------------------------------------------------------------------------
# 6. Three-flavor NJL model at T = 0: neutral quark matter in β-equilibrium
# ---------------------------------------------------------------------------
# Parameters of Rehberg, Klevansky and Hüfner with the 't Hooft determinant and a
# flavor-singlet vector interaction G_V = η_V G. In the RG-consistent scheme
# without diquarks, only the Dirac sea is cut off at Λ, and at T = 0 both the sea
# and the Fermi sea are elementary functions. x = [μ] is the quark chemical
# potential and the internal variables are
#   χ[1:3] = (φ_u, φ_d, φ_s)/Λ²   condensates (minimum),
#   χ[4]   = μ_V = μ - 2 G_V n     vector mean field (maximum),
#   χ[5]   = μ_Q                   charge chemical potential (maximum, neutral matter only),
# with μ_f = μ_V + Q_f μ_Q and electrons and muons at μ_ℓ = -μ_Q. The stationarity
# condition in μ_Q is charge neutrality, and μ_ℓ = -μ_Q is β-equilibrium.
# Without `neutral`, μ_Q = 0 and there are no leptons (symmetric quark matter).

Base.@kwdef struct NJL3Params
    Λ::Float64 = 602.3
    GΛ2::Float64 = 1.835
    KΛ5::Float64 = 12.36
    ηV::Float64 = 0.7
    m::NTuple{3,Float64} = (5.5, 5.5, 140.7)
    mℓ::NTuple{2,Float64} = (0.511, 105.66)
end

# T = 0 pressure of a free Fermi gas with two spin states, zero below threshold
fermi_gas(μ, m) = gt(μ, m) ? (k = sqrt(μ^2 - m^2);
    (μ * k * (2μ^2 - 5m^2) + 3m^4 * log((μ + k) / m)) / (24 * π * π)) : zero(μ * m)
# Dirac sea of one flavor and three colors with a sharp cutoff
dirac_sea(M, Λ) = (e = sqrt(Λ^2 + M^2);
    -3 / (8 * π * π) * (Λ * e * (2Λ^2 + M^2) - M^4 * log((Λ + e) / abs(M))))

"""
    njl3_potential(par; neutral = true)

Φ(x, χ) with `x = [μ]` and `χ = [φ_u/Λ², φ_d/Λ², φ_s/Λ², μ_V, μ_Q]` (without `μ_Q` for
`neutral = false`), relative to the vacuum. Also returns the quark masses as a function of χ.
"""
function njl3_potential(par::NJL3Params = NJL3Params(); neutral = true)
    Λ = par.Λ
    G, K = par.GΛ2 / Λ^2, par.KΛ5 / Λ^5
    GV = par.ηV * G
    Q = (2 / 3, -1 / 3, -1 / 3)
    function masses(χ)
        φu, φd, φs = Λ^2 * χ[1], Λ^2 * χ[2], Λ^2 * χ[3]
        return (par.m[1] - 4G * φu + 2K * φd * φs, par.m[2] - 4G * φd + 2K * φu * φs,
                par.m[3] - 4G * φs + 2K * φu * φd)
    end
    function sea(χ)
        φu, φd, φs = Λ^2 * χ[1], Λ^2 * χ[2], Λ^2 * χ[3]
        return 2G * (φu^2 + φd^2 + φs^2) - 4K * φu * φd * φs + sum(M -> dirac_sea(M, Λ), masses(χ))
    end
    χvac = MeanFieldDerivatives.stationary_point((_, c) -> sea(c), [0.0], [-39.0, -39.0, -47.0])
    Ωvac = sea(χvac)
    function Φ(x, χ)
        μ, μV = x[1], χ[4]
        μQ = neutral ? χ[5] : zero(μV)
        Ω = sea(χ) - (μ - μV)^2 / (4GV)
        for (Mf, Qf) in zip(masses(χ), Q)
            Ω -= 3fermi_gas(μV + Qf * μQ, Mf)
        end
        if neutral
            for mℓ in par.mℓ
                Ω -= fermi_gas(-μQ, mℓ)
            end
        end
        return Ω - Ωvac
    end
    return Φ, masses
end
