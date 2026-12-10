# Minimal CMF model around the liquid–gas endpoint (Sec. VI D): the converged maximum of
# χ_B = ∂²P/∂μ_B² from Newton's method on ∂³P/∂μ_B³ = 0 with ∂⁴P/∂μ_B⁴, its width, the
# scaling with T - T_c and the endpoint, the accuracy of each derivative route against
# 256-bit references, and finite differences at the maximum.
#   julia --project=code code/scripts/cmf_peak.jl            (writes data/cmf_peak.txt)
include(joinpath(@__DIR__, "common.jl"))
setprecision(BigFloat, 256)

const ħc3 = 197.3269804^3                            # MeV³ fm³
const Φ = cmf_potential()
const Φb = cmf_potential(R = BigFloat)
# starting values and branch condition of the "cmf" section of generate.jl
gc(y, prev) = (prev..., [-93.3, -106.56, 0.0], [-60.0, -99.0, 20.0], [-75.0, -101.0, 10.0])
stable(T, μ, prev = Any[]) = solve_global(Φ, [T, μ], gc([T, μ], prev); admissible = saddle_ok)
relerr(a, b) = Float64(abs(a - b) / abs(b))
mineig(Φ, T, μ, χ̄) = minimum(abs.(eigvals(Symmetric(ForwardDiff.hessian(c -> Φ([T, μ], c), χ̄)))))

D(f) = t -> ForwardDiff.derivative(f, t)
"∂ᵏP/∂μ_Bᵏ for k = 2, 3, 4 from the quadratic surface χ̄₂ (Cor. 3), as in Fig. 5(b)."
function cmu(Φ, T, μ, χ̄)
    ψ = pressure_surface(Φ, [T, μ], χ̄; degree = 2)
    f2 = D(D(t -> ψ([zero(t), t])))
    f3 = D(f2)
    return f2(zero(μ)), f3(zero(μ)), D(f3)(zero(μ))
end

"Maximum of χ_B at fixed T: Newton on c₃ = 0 with c₄, steps limited to the local width √|c₂/c₄|."
function chib_max(T, μ, χ̄; tol = 1e-9)
    for _ in 1:200
        c2, c3, c4 = cmu(Φ, T, μ, χ̄)
        w = sqrt(abs(c2 / c4))
        δ = clamp(c4 < 0 ? -c3 / c4 : sign(c3) * w, -w, w)
        μ += δ
        χ̄ = stationary_point(Φ, [T, μ], χ̄)
        abs(δ) < tol && return μ, χ̄
    end
    error("chib_max: no convergence at T = $T")
end

"μ_B where χ_B = c/2 on the side s = ±1 of the maximum: outward bracketing, then Newton with c₃ inside the bracket."
function half_point(T, μp, χp, c, s; tol = 1e-10)
    a, χa, b, χb, step = μp, χp, μp, χp, 1e-4
    while true                                        # χ_B > c/2 at a, < c/2 at b
        b += s * step
        χb = stationary_point(Φ, [T, b], χb)
        cmu(Φ, T, b, χb)[1] < c / 2 && break
        a, χa, step = b, χb, 2step
    end
    μ, χ = a, χa
    for _ in 1:200
        c2, c3, _ = cmu(Φ, T, μ, χ)
        f = c2 - c / 2
        f > 0 ? ((a, χa) = (μ, χ)) : ((b, χb) = (μ, χ))
        μn = μ - f / c3
        (μn - a) * (μn - b) < 0 || (μn = (a + b) / 2)  # bisect if Newton leaves the bracket
        abs(μn - μ) < tol && return μn
        χ = stationary_point(Φ, [T, μn], f > 0 ? χa : χb)
        μ = μn
    end
    error("half_point: no convergence")
end

"Peak height, position, width, smallest |eigenvalue| of H, and naive χ_B at the maximum."
function peak(T, μ0, χ0)
    μp, χp = chib_max(T, μ0, χ0)
    χg = stable(T, μp, Any[χp])                        # the global solver selects the same branch
    norm(χg - χp) < 1e-8 * norm(χp) || error("peak at T = $T is not on the stable branch")
    c2, c3, c4 = cmu(Φ, T, μp, χp)
    lo, hi = half_point(T, μp, χp, c2, -1), half_point(T, μp, χp, c2, +1)
    naive = naive_derivatives(Φ, [T, μp], χp)[2][2, 2]
    return (; T, μ = μp, χ̄ = χp, chi = c2, c3, c4, lo, hi, fwhm = hi - lo,
            λ = mineig(Φ, T, μp, χp), naive)
end

# central differences with the global solver at every stencil point, as in generate.jl
Pglob(T, m, χc) = -Φ([T, m], stable(T, m, Any[χc]))
fd2(p, μ, h) = (p(μ + h) - 2p(μ) + p(μ - h)) / h^2
fd4(p, μ, h) = (p(μ + 2h) - 4p(μ + h) + 6p(μ) - 4p(μ - h) + p(μ - 2h)) / h^4
robust_best(v) = minimum(maximum(v[i-1:i+1]) for i in 2:length(v)-1 if all(isfinite, v[i-1:i+1]))

io = IOBuffer()
out(args...) = (println(io, args...); println(args...); flush(stdout))

# ---------------------------------------------------------------------------
# 1. Converged maximum at T = 16.5 MeV (start: grid maximum of cmf_T16p5.csv)
# ---------------------------------------------------------------------------
pk = peak(16.5, 908.16, stable(16.5, 908.16))
p8(m) = round(Pglob(16.5, m, pk.χ̄); sigdigits = 8)
fdpk = fd2(p8, pk.μ, 0.5)
out("# 1. Maximum of chi_B at T = 16.5 MeV (Newton on c3 = 0 with c4)")
out(@sprintf("muB_max = %.9f MeV   |c3/c4| at exit = %.1e MeV", pk.μ, abs(pk.c3 / pk.c4)))
out(@sprintf("chi_B   = %.6e MeV^2 = %.5f fm^-3 MeV^-1", pk.chi, pk.chi / ħc3))
out(@sprintf("FWHM    = %.6e MeV  (half maximum at %.9f and %.9f MeV)", pk.fwhm, pk.lo, pk.hi))
out(@sprintf("min |eig H| = %.4e MeV^2", pk.λ))
out(@sprintf("naive chi_B = %.6e MeV^2, constrained/naive = %.2f", pk.naive, pk.chi / pk.naive))
out(@sprintf("FD (8 digits, h = 0.5 MeV, global solver) = %.6e MeV^2 = %.4f of chi_B", fdpk, fdpk / pk.chi))
grid = readcsv_data("cmf_T16p5.csv"); ig = argmax(grid["chiB"])
out(@sprintf("grid maximum (csv): muB = %.2f, chi_B = %.6e MeV^2 = %.5f fm^-3 MeV^-1, naive ratio %.2f, FD fraction %.4f, min|eig| %.4e",
             grid["muB"][ig], grid["chiB"][ig], grid["chiB"][ig] / ħc3, grid["chiB"][ig] / grid["chiB_naive"][ig],
             grid["chiB_fd"][ig] / grid["chiB"][ig], grid["min_abs_eig_H"][ig]))

# T = 6 MeV: on the stable branch χ_B is largest at the first-order transition, where the
# gas and liquid branches have equal pressure (Newton on P_l - P_g with n_l - n_g)
let T = 6.0, μ = 919.2
    χg = stationary_point(Φ, [T, μ], [-93.3, -106.56, 0.0])
    χl = stationary_point(Φ, [T, μ], [-60.0, -99.0, 20.0])
    for _ in 1:60
        χg = stationary_point(Φ, [T, μ], χg); χl = stationary_point(Φ, [T, μ], χl)
        n(χ) = pressure_derivatives(Φ, [T, μ], χ; order = 2)[2][2]
        δ = (Φ([T, μ], χg) - Φ([T, μ], χl)) / (n(χl) - n(χg))
        μ -= δ
        abs(δ) < 1e-11 && break
    end
    ok = saddle_ok(ForwardDiff.hessian(c -> Φ([T, μ], c), χg)) && saddle_ok(ForwardDiff.hessian(c -> Φ([T, μ], c), χl))
    cg = pressure_derivatives(Φ, [T, μ], χg; order = 2)[3][2, 2]
    cl = pressure_derivatives(Φ, [T, μ], χl; order = 2)[3][2, 2]
    g6 = readcsv_data("cmf_T6p0.csv"); i6 = argmax(g6["chiB"])
    out("\n# T = 6 MeV maximum on the stable branch")
    out(@sprintf("transition muB = %.9f MeV (both branches admissible: %s); chi_B gas = %.6e, liquid = %.6e MeV^2",
                 μ, ok, cg, cl))
    out(@sprintf("grid maximum (csv): muB = %.2f, chi_B = %.6e MeV^2", g6["muB"][i6], g6["chiB"][i6]))
    out(@sprintf("ratio peak(16.5)/max(6): converged/exact = %.2f, grid/grid (text) = %.2f, converged/grid = %.2f",
                 pk.chi / max(cg, cl), grid["chiB"][ig] / g6["chiB"][i6], pk.chi / g6["chiB"][i6]))
end

# ---------------------------------------------------------------------------
# 2. Maxima above the endpoint by continuation from high to low T, the endpoint from
#    the linear vanishing of the smallest eigenvalue, and the scaling exponents
# ---------------------------------------------------------------------------
Ts = [24.4, 20.4, 18.4, 17.4, 16.9, 16.6, 16.5, 16.45]
pks = let μ = 897.0, χ = stable(24.4, 897.0), r = []
    for T in Ts
        p = peak(T, μ, stable(T, μ, Any[χ]))
        push!(r, p); μ, χ = p.μ, p.χ̄
    end
    r
end
lsq(x, y, deg) = hcat((x .^ k for k in 0:deg)...) \ y   # polynomial least squares, coefficients by power
Tv, λv, μv = [p.T for p in pks], [p.λ for p in pks], [p.μ for p in pks]
near, mid = Tv .<= 16.9 + 1e-9, Tv .<= 17.4 + 1e-9    # T - T_c ≲ 0.5 and ≲ 1 MeV
a = lsq(Tv[near] .- 16.4, λv[near], 1); Tc1 = 16.4 - a[1] / a[2]
q = lsq(Tv[mid] .- 16.4, λv[mid], 2)
Tc2 = 16.4 + (-q[2] + sqrt(q[2]^2 - 4q[3] * q[1])) / (2q[3])
abs(Tc2 - Tc1) < abs(16.4 + (-q[2] - sqrt(q[2]^2 - 4q[3] * q[1])) / (2q[3]) - Tc1) ||
    (Tc2 = 16.4 + (-q[2] - sqrt(q[2]^2 - 4q[3] * q[1])) / (2q[3]))   # root next to the linear estimate
m = lsq(Tv[mid] .- 16.4, μv[mid], 2)
μc = m[1] + m[2] * (Tc1 - 16.4) + m[3] * (Tc1 - 16.4)^2
out("\n# 2. Maxima above the endpoint (stable branch: global solver agrees with the continued solution at each maximum)")
out("T[MeV]  muB_max[MeV]      chi_B[MeV^2]   chi_B[fm^-3 MeV^-1]  FWHM[MeV]     min|eig H|[MeV^2]  constrained/naive")
for p in pks
    out(@sprintf("%5.2f  %.6f  %.5e  %.5f            %.4e   %.4e         %.1f", p.T, p.μ, p.chi, p.chi / ħc3, p.fwhm, p.λ, p.chi / p.naive))
end
out(@sprintf("endpoint: T_c = %.4f MeV (linear fit of min|eig| for T <= 16.9), %.4f MeV (quadratic fit for T <= 17.4); muB_c = %.3f MeV",
             Tc1, Tc2, μc))
t = Tv .- Tc1
for (lab, sel) in (("T - T_c <= 0.5 MeV", near), ("all", trues(length(Tv))))
    gχ = lsq(log.(t[sel]), log.([p.chi for p in pks][sel]), 1)[2]
    gw = lsq(log.(t[sel]), log.([p.fwhm for p in pks][sel]), 1)[2]
    gλ = lsq(log.(t[sel]), log.(λv[sel]), 1)[2]
    out(@sprintf("exponents (%s): chi_max ~ t^%.3f, FWHM ~ t^%.3f, min|eig| ~ t^%.3f  (mean field: -1, 3/2, 1)", lab, gχ, gw, gλ))
end

# ---------------------------------------------------------------------------
# 3. Accuracy of each route near the endpoint against 256-bit references, at the solution
#    returned by the solver (default) and at the 256-bit solution rounded to double
# ---------------------------------------------------------------------------
"""
c₂, c₃, c₄ in μ_B at an approximate solution χ by the closed formulas (hard: Schur complement,
tangent contraction, quadratic surface), by nested duals through the gap solver (easy), and by
the operator 𝒟^α applied off shell (off). By Theorem 1(iv), 𝒟^αΦ at (x, χ) is the derivative at
fixed ∂_χΦ = q, so it is obtained from the solution of ∂_χΦ = q, here with nested duals through
the solver for Φ - q⋅χ. The recursion `pressure_coefficient` gives the same at second order.
"""
function routes(Φ, T, μ, χ)
    x = [T, μ]
    _, _, P2, P3 = pressure_derivatives(Φ, x, χ)
    hard = (P2[2, 2], P3[2, 2, 2], cmu(Φ, T, μ, χ)[3])
    p(m) = pressure(Φ, [T, m], χ)
    easy = (D(D(p))(μ), D(D(D(p)))(μ), D(D(D(D(p))))(μ))
    q = ForwardDiff.gradient(c -> Φ(x, c), χ)
    Φq = (y, c) -> Φ(y, c) - dot(q, c)
    w(m) = -Φ([T, m], gap_solution(Φq, [T, m], χ))
    off = (D(D(w))(μ), D(D(D(w)))(μ), D(D(D(D(w))))(μ))
    return (; hard, easy, off, rec2 = pressure_coefficient(Φ, x, χ, (0, 2)))
end

out("\n# 3. Relative errors against 256-bit references (T = 16.5 MeV). c3 vanishes at the maximum, so there its")
out("#    error is given relative to chi_B/(FWHM/2), the size of c3 on the flanks.")
for (lab, μ) in (("maximum", pk.μ), ("flank (largest hard-vs-easy c04 deviation in csv)", 908.08))
    T = 16.5
    χd = stable(T, μ, Any[pk.χ̄])
    xb = BigFloat.([T, μ])
    χb = stationary_point(Φb, xb, BigFloat.(χd))
    χp = Float64.(χb)
    _, _, R2, R3 = pressure_derivatives(Φb, xb, χb)
    S2, S3, R4 = cmu(Φb, T, BigFloat(μ), χb)
    ref = (R2[2, 2], R3[2, 2, 2], R4)
    sc = (abs(ref[1]), lab == "maximum" ? abs(ref[1]) / (pk.fwhm / 2) : abs(ref[2]), abs(ref[3]))
    err(e, k) = Float64(abs(e[k] - ref[k]) / sc[k])
    H = ForwardDiff.hessian(c -> Φ([T, μ], c), χd)
    ev, V = eigen(Symmetric(H)); is = argmin(abs.(ev)); v = V[:, is]
    T3 = reshape(ForwardDiff.jacobian(c -> ForwardDiff.hessian(cc -> Φ([T, μ], cc), c), χd), 3, 3, 3)
    Φvvv = sum(T3[i, j, k] * v[i] * v[j] * v[k] for i in 1:3, j in 1:3, k in 1:3)
    res(χ) = Float64(norm(ForwardDiff.gradient(c -> Φb(xb, c), BigFloat.(χ))))
    out(@sprintf("\n%s: muB = %.9f MeV; references c2 = %.12e, c3 = %.12e, c4 = %.12e (surface vs tangent-plane formulas in 256 bit: %.1e, %.1e)",
                 lab, μ, Float64(ref[1]), Float64(ref[2]), Float64(ref[3]), relerr(S2, R2[2, 2]), relerr(S3, R3[2, 2, 2])))
    out(@sprintf("eigenvalues of H = %s MeV^2; Phi_vvv (soft mode) = %.4e MeV", string(round.(ev; sigdigits = 4)), Φvvv))
    for (sl, χ) in (("default", χd), ("polished", χp))
        out(@sprintf("  %-8s solution: residual |d_chi Phi| = %.2e MeV^3, |chi - chi_256| = %.2e MeV, soft component = %.2e MeV",
                     sl, res(χ), Float64(norm(BigFloat.(χ) - χb)), Float64(dot(v, BigFloat.(χ) - χb))))
        r = routes(Φ, T, μ, χ)
        for rt in (:hard, :easy, :off)
            e = getfield(r, rt)
            out(@sprintf("    %-5s  c2 %.2e   c3 %.2e   c4 %.2e", rt, err(e, 1), err(e, 2), err(e, 3)))
        end
        out(@sprintf("    recursion pressure_coefficient: c2 %.2e", err((r.rec2,), 1)))
    end
    # the same routes in 256-bit arithmetic at the double-precision solution isolate the effect of its error
    χdb = BigFloat.(χd)
    _, _, B2, B3 = pressure_derivatives(Φb, xb, χdb)
    hb = (B2[2, 2], B3[2, 2, 2], cmu(Φb, T, BigFloat(μ), χdb)[3])
    qb = ForwardDiff.gradient(c -> Φb(xb, c), χdb)
    wb(m) = -Φb([BigFloat(T), m], gap_solution((y, c) -> Φb(y, c) - dot(qb, c), [BigFloat(T), m], χdb))
    ob = (D(D(wb))(BigFloat(μ)), D(D(D(wb)))(BigFloat(μ)), D(D(D(D(wb))))(BigFloat(μ)))
    out(@sprintf("  256 bit at the default solution, hard: c2 %.2e   c3 %.2e   c4 %.2e", err(hb, 1), err(hb, 2), err(hb, 3)))
    out(@sprintf("  256 bit at the default solution, off:  c2 %.2e   c3 %.2e   c4 %.2e", err(ob, 1), err(ob, 2), err(ob, 3)))
    out(@sprintf("  estimate |Phi_vvv| |soft component| / min|eig| = %.2e", abs(Φvvv * dot(v, χd - Float64.(χb))) / minimum(abs.(ev))))
end

# ---------------------------------------------------------------------------
# 4. Finite differences at the maximum (T = 16.5 MeV) versus step, global solver at
#    every stencil point, pressure stored to eight digits and unrounded
# ---------------------------------------------------------------------------
let T = 16.5, μ = pk.μ
    xb = BigFloat.([T, μ]); χb = stationary_point(Φb, xb, BigFloat.(pk.χ̄))
    ref2 = pressure_derivatives(Φb, xb, χb; order = 2)[3][2, 2]
    ref4 = cmu(Φb, T, BigFloat(μ), χb)[3]
    hs = 10 .^ range(-4, 0, length = 33)              # eight steps per decade
    pd(m) = Pglob(T, m, pk.χ̄)
    safe(f) = try f() catch; NaN end
    out("\n# 4. Finite differences at the maximum: relative error versus h (robust best: smallest worst error over three neighbouring steps)")
    out(@sprintf("references: chi_B = %.10e MeV^2, c4 = %.10e", Float64(ref2), Float64(ref4)))
    out("h[MeV]      chi_B 8dig   chi_B dbl    c4 8dig      c4 dbl")
    cols = [Float64[] for _ in 1:4]
    for h in hs
        e = (safe(() -> relerr(fd2(p8, μ, h), ref2)), safe(() -> relerr(fd2(pd, μ, h), ref2)),
             safe(() -> relerr(fd4(p8, μ, h), ref4)), safe(() -> relerr(fd4(pd, μ, h), ref4)))
        foreach(i -> push!(cols[i], e[i]), 1:4)
        out(@sprintf("%.3e   %.3e    %.3e    %.3e    %.3e", h, e...))
    end
    out(@sprintf("robust best: chi_B 8 digits %.2e, double %.2e; c4 8 digits %.2e, double %.2e", robust_best.(cols)...))
    out(@sprintf("h = 0.5 MeV: chi_B 8 digits %.3e, double %.3e; c4 8 digits %.3e, double %.3e",
                 relerr(fd2(p8, μ, 0.5), ref2), relerr(fd2(pd, μ, 0.5), ref2), relerr(fd4(p8, μ, 0.5), ref4), relerr(fd4(pd, μ, 0.5), ref4)))
end

# ---------------------------------------------------------------------------
# 5. Pointwise errors of the double-precision routes on the csv grid around the maximum
# ---------------------------------------------------------------------------
let T = 16.5, rows = []
    for μ in 907.90:0.02:908.40
        χd = stable(T, μ, Any[pk.χ̄])
        xb = BigFloat.([T, μ]); χb = stationary_point(Φb, xb, BigFloat.(χd))
        _, _, R2, R3 = pressure_derivatives(Φb, xb, χb)
        _, _, P2, P3 = pressure_derivatives(Φ, [T, μ], χd)
        p(m) = pressure(Φ, [T, m], χd)
        push!(rows, (μ, (R2[2, 2], R3[2, 2, 2], cmu(Φb, T, BigFloat(μ), χb)[3]),
                     (P2[2, 2], P3[2, 2, 2], cmu(Φ, T, μ, χd)[3]),
                     (D(D(p))(μ), D(D(D(p)))(μ), D(D(D(D(p))))(μ))))
    end
    scale = [maximum(abs(Float64(r[2][k])) for r in rows) for k in 1:3]
    rel(e, ref, k) = Float64(abs(e[k] - ref[k]) / abs(ref[k]))
    scl(e, ref, k) = Float64(abs(e[k] - ref[k]) / scale[k])
    out("\n# 5. Pointwise errors at T = 16.5 MeV against 256-bit references: relative, and relative to the largest |c_k| for muB in [907.90, 908.40]")
    out("muB       hard rel c2 c3 c4          easy rel c2 c3 c4          hard/max c2 c3 c4          easy/max c2 c3 c4")
    for (μ, ref, h, e) in rows
        out(@sprintf("%.2f   %.1e %.1e %.1e   %.1e %.1e %.1e   %.1e %.1e %.1e   %.1e %.1e %.1e", μ,
                     (rel(h, ref, k) for k in 1:3)..., (rel(e, ref, k) for k in 1:3)...,
                     (scl(h, ref, k) for k in 1:3)..., (scl(e, ref, k) for k in 1:3)...))
    end
    for (lab, i) in (("hard", 3), ("easy", 4))
        out(@sprintf("max %s: relative c2 %.1e c3 %.1e c4 %.1e; relative to the largest magnitude c2 %.1e c3 %.1e c4 %.1e", lab,
                     (maximum(rel(r[i], r[2], k) for r in rows) for k in 1:3)...,
                     (maximum(scl(r[i], r[2], k) for r in rows) for k in 1:3)...))
    end
end

write(joinpath(DATA, "cmf_peak.txt"), String(take!(io)))
println("wrote cmf_peak.txt")
