"""
    MeanFieldDerivatives

Constrained (on-shell) derivatives of the pressure in mean-field theories.

A model is any Julia function `Φ(x, χ)` returning the effective potential
Ω_eff for external variables `x` (e.g. `[T, μ]`) and mean fields `χ`.
The physical pressure is P(x) = -Φ(x, χ̄(x)) with ∂_χ Φ(x, χ̄) = 0.

Two routes to the derivatives of P are provided:

* "hard way": closed formulas evaluated at χ̄ — envelope theorem (first
  order), Schur complement (second order), tangent-vector contraction
  (third order), and the constrained-derivative operator 𝒟 for any order.
  Only partial derivatives of Φ are needed; they are taken with ForwardDiff.
* "easy way": `gap_solution` is made aware of the implicit-function theorem,
  so `P(x) = -Φ(x, gap_solution(Φ, x, χ0))` can be differentiated with plain
  (nested) ForwardDiff to any order.
"""
module MeanFieldDerivatives

using ForwardDiff
using LinearAlgebra

export stationary_point, gap_solution, pressure,
       pressure_derivatives, tangent_plane_derivatives, pressure_surface, constrained_derivative, pressure_coefficient,
       naive_derivatives, sound_speed2, heat_capacity_V, process_derivative,
       isentropic_direction,
       fd_derivatives, gauss_legendre, graded_breaks, integrate

# ---------------------------------------------------------------------------
# Primal solver
# ---------------------------------------------------------------------------

"""
    stationary_point(Φ, x, χ0; rtol, maxiter) -> χ̄

Damped Newton iteration for ∂_χ Φ(x, χ) = 0 started at `χ0`. The element type
of `x` sets the working precision (Float64, BigFloat, ...). Stationary points
of any signature are found (minima, maxima and saddles alike); selecting the
physical branch is left to the caller.
"""
function stationary_point(Φ, x::AbstractVector{<:AbstractFloat}, χ0::AbstractVector;
                          rtol = nothing, maxiter = 200)
    R = eltype(x)
    rtol = rtol === nothing ? 16 * eps(R) : R(rtol)
    χ = R.(χ0)
    f(c) = Φ(x, c)
    # trial points outside the domain of Φ (e.g. log of a negative) count as infinitely bad
    resid(c) = try norm(ForwardDiff.gradient(f, c)) catch e; e isa DomainError ? R(Inf) : rethrow() end
    best, rbest, polish = χ, R(Inf), 0
    for _ in 1:maxiter
        g = ForwardDiff.gradient(f, χ)
        r = norm(g)
        r < rbest && ((best, rbest) = (χ, r))
        δ = ForwardDiff.hessian(f, χ) \ g
        norm(δ) <= rtol * (1 + norm(χ)) && return χ - δ
        # near the round-off floor: a few polishing steps, then keep the best iterate
        if norm(δ) <= sqrt(eps(R)) * (1 + norm(χ))
            (polish += 1) > 3 && return best
            χ -= δ
            continue
        end
        λ = one(R)
        while !(resid(χ - λ * δ) <= r) && λ > 1 / 1024   # backtrack (also rejects NaN)
            λ /= 2
        end
        resid(χ - λ * δ) <= r || break                    # no acceptable step
        χ -= λ * δ
    end
    error("stationary_point: no convergence at x = $x, χ = $χ")
end

"""
    gap_solution(Φ, x, χ0; kw...) -> χ̄(x)

Solve the gap equations. For dual-number input the result carries the exact
derivatives dχ̄/dx (implicit-function theorem): the primal solution is found
first, then one Newton step in dual arithmetic supplies the tangents. Nested
duals (higher derivatives) are handled recursively, one layer per step.
"""
gap_solution(Φ, x::AbstractVector{<:AbstractFloat}, χ0; kw...) =
    stationary_point(Φ, x, χ0; kw...)

function gap_solution(Φ, x::AbstractVector{D}, χ0; kw...) where {D<:ForwardDiff.Dual}
    χ = convert.(D, gap_solution(Φ, ForwardDiff.value.(x), χ0; kw...))
    f(c) = Φ(x, c)
    return χ - ForwardDiff.hessian(f, χ) \ ForwardDiff.gradient(f, χ)
end

"""
    pressure(Φ, x, χ0) = -Φ(x, χ̄(x))

Physical pressure as an ordinary, differentiable function of `x`.
"""
pressure(Φ, x, χ0; kw...) = -Φ(x, gap_solution(Φ, x, χ0; kw...))

# ---------------------------------------------------------------------------
# "Hard way": closed formulas at the stationary point
# ---------------------------------------------------------------------------

_split(Φ, nx) = z -> Φ(view(z, 1:nx), view(z, nx+1:length(z)))

"""
    pressure_derivatives(Φ, x, χ̄; order = 3) -> (P, ∇P, ∇²P, ∇³P)

Derivatives of P(x) = -Φ(x, χ̄(x)) at a stationary point χ̄ (all orders up to
`order` ≤ 3):

    ∇P   = -Φ_x                                   (envelope theorem)
    ∇²P  = -(Φ_xx - Φ_xχ H⁻¹ Φ_χx),  H = Φ_χχ      (Schur complement)
    ∇³P  = -Φ⁽³⁾[t, t, t],  t = (I, -H⁻¹ Φ_χx)     (tangent contraction)
"""
function pressure_derivatives(Φ, x, χ̄; order::Int = 3)
    nx, nχ = length(x), length(χ̄)
    φ = _split(Φ, nx)
    z = vcat(x, χ̄)
    X, Y = 1:nx, nx+1:nx+nχ
    Hz = ForwardDiff.hessian(φ, z)
    S = -(Hz[Y, Y] \ Hz[Y, X])                    # dχ̄/dx
    P0 = -φ(z)
    P1 = -ForwardDiff.gradient(φ, z)[X]
    P2 = -(Hz[X, X] + Hz[X, Y] * S)
    P2 = (P2 + P2') / 2
    order <= 2 && return (P0, P1, P2)
    nz = nx + nχ
    T3 = reshape(ForwardDiff.jacobian(w -> ForwardDiff.hessian(φ, w), z), nz, nz, nz)
    t = vcat(Matrix{eltype(S)}(I, nx, nx), S)     # tangent vectors of the solution manifold
    P3 = zeros(eltype(T3), nx, nx, nx)
    @inbounds for a in 1:nx, b in 1:nx, c in 1:nx, i in 1:nz, j in 1:nz, k in 1:nz
        P3[a, b, c] -= T3[i, j, k] * t[i, a] * t[j, b] * t[k, c]
    end
    return (P0, P1, P2, P3)
end

"""
    tangent_plane_derivatives(Φ, x, χ̄) -> (P, ∇P, ∇²P, ∇³P)

Same result as `pressure_derivatives`, from the tangent-plane expansion
P(x + δ) = -Φ(x + δ, χ̄ + S δ) + O(δ⁴) with S = -H⁻¹Φ_χx. After one linear solve
for S, only an explicit function of the d external variables is differentiated,
so the cost of ∇³P does not grow with the number of internal variables.
"""
function tangent_plane_derivatives(Φ, x, χ̄)
    nx = length(x)
    H = ForwardDiff.hessian(c -> Φ(x, c), χ̄)
    Hχx = ForwardDiff.jacobian(y -> ForwardDiff.gradient(c -> Φ(y, c), χ̄), x)
    S = -(H \ Hχx)
    ψ(δ) = -Φ(x + δ, χ̄ + S * δ)                   # pressure on the tangent plane
    δ0 = zero(x)
    P2 = ForwardDiff.hessian(ψ, δ0)
    P3 = reshape(ForwardDiff.jacobian(δ -> ForwardDiff.hessian(ψ, δ), δ0), nx, nx, nx)
    return (ψ(δ0), ForwardDiff.gradient(ψ, δ0), (P2 + P2') / 2, P3)
end

"""
    pressure_surface(Φ, x, χ̄; degree = 2) -> ψ

Explicit function ψ(δ) = -Φ(x + δ, χ̄ₙ(δ)) of the d external variables, where χ̄ₙ
is the Taylor polynomial of degree n = `degree` of the solution χ̄(x + δ). By the
2n+1 rule, ψ(δ) = P(x + δ) + O(δ^(2n+2)), so the derivatives of ψ at δ = 0 are the
pressure derivatives up to order 2n+1. The degree-k coefficient costs one linear
solve with H: ∂ᵏχ̄ = -H⁻¹ ∂ᵏ[∂_χΦ(x + δ, χ̄ₖ₋₁(δ))] at δ = 0. `degree = 1` is the
tangent plane (third order); `degree = 2` gives the fourth and fifth derivatives.
"""
function pressure_surface(Φ, x, χ̄; degree::Int = 2)
    nχ = length(χ̄)
    F = lu(ForwardDiff.hessian(c -> Φ(x, c), χ̄))
    D = Matrix{eltype(χ̄)}[]                       # D[k] = ∂ᵏχ̄ as an nχ × dᵏ matrix
    poly(δ) = foldl((c, k) -> c + D[k] * _kronpow(δ, k) / factorial(k), eachindex(D);
                    init = χ̄ .+ zero(eltype(δ)))
    for k in 1:degree
        G(δ) = ForwardDiff.gradient(c -> Φ(x + δ, c), poly(δ))   # ∂_χΦ along χ̄ₖ₋₁
        push!(D, -(F \ _dtensor(G, zero(x), k, nχ)))
    end
    return δ -> -Φ(x + δ, poly(δ))
end

_kronpow(δ, k) = k == 1 ? δ : kron(_kronpow(δ, k - 1), δ)

# k-th derivative tensor of f: ℝᵈ → ℝᵐ at y, as an m × dᵏ matrix
function _dtensor(f, y, k, m)
    k == 0 && return reshape(f(y), m, 1)
    return reshape(ForwardDiff.jacobian(w -> vec(_dtensor(f, w, k - 1, m)), y), m, :)
end

"""
    naive_derivatives(Φ, x, χ̄) -> (∇P, ∇²P, ∇³P)

Derivatives of -Φ with respect to x at fixed χ = χ̄ (implicit χ̄(x) ignored).
"""
function naive_derivatives(Φ, x, χ̄)
    p(y) = -Φ(y, χ̄)
    n = length(x)
    (ForwardDiff.gradient(p, x), ForwardDiff.hessian(p, x),
     reshape(ForwardDiff.jacobian(y -> ForwardDiff.hessian(p, y), x), n, n, n))
end

"""
    constrained_derivative(φ, F, a, nx) -> z ↦ (𝒟_a F)(z)

The constrained derivative 𝒟_a = ∂_a - Φ_aχ H⁻¹ ∂_χ acting on a function
F(z), z = [x; χ]. 𝒟_a differentiates along the surfaces ∂_χΦ = const; by
Cramer's rule it equals the Jacobian ratio
d(F, ∂_χΦ)/d(x_a, χ) ÷ d(∂_χΦ)/d(χ).
"""
function constrained_derivative(φ, F, a::Int, nx::Int)
    return function (z)
        Y = nx+1:length(z)
        gF = ForwardDiff.gradient(F, z)
        Hφ = ForwardDiff.hessian(φ, z)
        gF[a] - dot(gF[Y], Hφ[Y, Y] \ Hφ[Y, a])
    end
end

"""
    pressure_coefficient(Φ, x, χ̄, α) -> ∂^α P

Arbitrary mixed derivative of P, with multi-index `α` (e.g. `(2, 1)` for
∂_T²∂_μ P), as c_α = -[𝒟^α Φ] at χ̄.
"""
function pressure_coefficient(Φ, x, χ̄, α)
    nx = length(x)
    φ = _split(Φ, nx)
    F = z -> -φ(z)
    for (a, m) in enumerate(α), _ in 1:m
        F = constrained_derivative(φ, F, a, nx)
    end
    return F(vcat(x, χ̄))
end

# ---------------------------------------------------------------------------
# Response functions from (∇P, ∇²P)
# ---------------------------------------------------------------------------

"""
    sound_speed2(x, ∇P, ∇²P) = ∇Pᵀ (∇²P)⁻¹ ∇P / (x ⋅ ∇P)

Squared speed of sound at fixed entropy per conserved charge(s). With
x = [T, μ] this is c_s² at fixed s/n; with x = [μ] it is the T = 0 result.
"""
sound_speed2(x, P1, P2) = dot(P1, P2 \ P1) / dot(x, P1)

"""
    heat_capacity_V(x, ∇²P) = T / [(∇²P)⁻¹]_TT     (x[1] = T)

Heat capacity at fixed charge densities, c_V = T (∂s/∂T)_n.
"""
heat_capacity_V(x, P2) = x[1] / inv(P2)[1, 1]

"""
    process_derivative(∇A, ∇B, ∇C) = det[∇A ∇C] / det[∇B ∇C]

Derivative (∂A/∂B) along the thermodynamic process on which the d-1 functions
whose gradients are the columns of `∇C` stay fixed. Equivalently ∇A⋅v / ∇B⋅v
for the process tangent v with ∇Cᵀv = 0.
"""
process_derivative(gA, gB, gC::AbstractMatrix) = det(hcat(gA, gC)) / det(hcat(gB, gC))

"""
    isentropic_direction(∇P, ∇²P) = (∇²P)⁻¹ ∇P

Tangent of the process on which all ratios s/n_i are fixed. Along it the
densities scale uniformly, dσ = σ dλ, so that dn_i = n_i dλ and dε = w dλ.
"""
isentropic_direction(P1, P2) = P2 \ P1

# ---------------------------------------------------------------------------
# Finite differences (baseline)
# ---------------------------------------------------------------------------

"""
    fd_derivatives(P, x, h; sigdigits = nothing) -> (∇P, ∇²P, ∂³P/∂x_a³, ∂³P/∂x_a²∂x_b)

Central finite differences of a pressure function `P(x)` with step `h`. If
`sigdigits` is given, every pressure value is rounded to that many significant
digits before differencing (emulating tabulated data). The stencil has
1 + 4d + 2d(d-1) points (13 for d = 2). The matrix T[a, b] = ∂³P/∂x_a²∂x_b
(T[a, a] = ∂³P/∂x_a³) comes from the same points, so for d = 2 it contains every
third derivative.
"""
function fd_derivatives(P, x, h; sigdigits = nothing)
    n = length(x)
    e(a) = (v = zero(x); v[a] = h; v)
    p(y) = sigdigits === nothing ? P(y) : round(P(y); sigdigits)
    p0 = p(x)
    pp, pm = [p(x + e(a)) for a in 1:n], [p(x - e(a)) for a in 1:n]   # each stencil point once
    P1 = (pp - pm) / 2h
    P2 = zeros(n, n)
    P3 = zeros(n)
    T3 = zeros(n, n)
    for a in 1:n
        P2[a, a] = (pp[a] - 2p0 + pm[a]) / h^2
        P3[a] = T3[a, a] = (p(x + 2e(a)) - 2pp[a] + 2pm[a] - p(x - 2e(a))) / (2h^3)
        for b in a+1:n
            # corners x ± e_a ± e_b, shared by ∂_a∂_b P and the mixed third derivatives
            cpp, cpm = p(x + e(a) + e(b)), p(x + e(a) - e(b))
            cmp, cmm = p(x - e(a) + e(b)), p(x - e(a) - e(b))
            P2[a, b] = P2[b, a] = (cpp - cpm - cmp + cmm) / (4h^2)
            T3[a, b] = (cpp - 2pp[b] + cmp - cpm + 2pm[b] - cmm) / (2h^3)   # ∂_a²∂_b
            T3[b, a] = (cpp - 2pp[a] + cpm - cmp + 2pm[a] - cmm) / (2h^3)   # ∂_a∂_b²
        end
    end
    return (P1, P2, P3, T3)
end

# ---------------------------------------------------------------------------
# Quadrature (any precision, AD-transparent)
# ---------------------------------------------------------------------------

"""
    gauss_legendre(R, n) -> (ξ, w)

n-point Gauss–Legendre rule on [-1, 1] in number type `R` (Newton iteration
on the Legendre recurrence; works for BigFloat).
"""
function gauss_legendre(::Type{R}, n::Int) where {R<:AbstractFloat}
    ξ, w = zeros(R, n), zeros(R, n)
    for i in 1:cld(n, 2)
        z = R(cos(π * (i - 0.25) / (n + 0.5)))
        dp = zero(R)
        for it in 1:200
            p0, p1 = one(R), z
            for k in 2:n
                p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
            end
            dp = n * (z * p1 - p0) / (z^2 - 1)
            dz = p1 / dp
            z -= dz
            abs(dz) <= 2eps(R) && it > 2 && break
        end
        ξ[i], ξ[n+1-i] = -z, z
        w[i] = w[n+1-i] = 2 / ((1 - z^2) * dp^2)
    end
    return ξ, w
end

"""
    graded_breaks(a, f, b; levels = 14, q = 1/2)

Breakpoints on [a, b], refined geometrically toward an interior point `f`
(e.g. a Fermi momentum). All points depend smoothly on (a, f, b), so the rule
can be differentiated; zero-length pieces (f == a or f == b) contribute zero.
"""
function graded_breaks(a, f, b; levels::Int = 14, q = 0.5)
    left = [f - (f - a) * q^k for k in 0:levels]
    right = [f + (b - f) * q^k for k in levels:-1:0]
    return vcat(left, [f], right)
end

"""
    integrate(g, breaks, (ξ, w))

Composite Gauss–Legendre integral of `g` over consecutive breakpoints.
"""
function integrate(g, breaks, rule)
    ξ, w = rule
    s = zero(g((breaks[1] + breaks[2]) / 2)) * zero(eltype(breaks))
    for k in 1:length(breaks)-1
        u, v = breaks[k], breaks[k+1]
        h, m = (v - u) / 2, (u + v) / 2
        for i in eachindex(ξ)
            s += w[i] * h * g(m + h * ξ[i])
        end
    end
    return s
end

end # module
