# Generate all data for the figures and tables.
#   julia --project=code -t 8 code/scripts/generate.jl [toy njl twosc fdscan fdorder quad mag cmf hf hfstruct hfcost gaps beta cost]
include(joinpath(@__DIR__, "common.jl"))
using Statistics

const SECTIONS = isempty(ARGS) ? ["toy", "njl", "twosc", "fdscan", "mag", "cmf", "hf", "gaps", "beta", "cost", "hfcost", "hfstruct", "fdorder", "quad"] : ARGS
setprecision(BigFloat, 256)

relerr(a, b) = abs(a - b) / max(abs(b), floatmin())
# Timings: one core (BLAS pinned to one thread), first call excluded (compilation),
# minimum over repeated runs for calls shorter than a second.
function timeit(f)
    f()
    t = @elapsed f()
    return t < 1 ? minimum(@elapsed(f()) for _ in 1:5) : t
end

# ∂^α f(y) for a multi-index α, by nested forward-mode derivatives along the coordinate axes
function dmix(f, y, α)
    k = findfirst(>(0), α)
    k === nothing && return f(y)
    β = ntuple(i -> α[i] - (i == k), length(α))
    return ForwardDiff.derivative(t -> dmix(f, [i == k ? y[i] + t : y[i] + zero(t) for i in eachindex(y)], β), zero(eltype(y)))
end

# ---------------------------------------------------------------------------
# Exactly solvable vector-interaction quark gas: accuracy of every route
# ---------------------------------------------------------------------------
if "toy" in SECTIONS let
    Φ = vector_quark_gas()
    Pex = vector_quark_gas_exact()
    errs = Dict{String,Vector{Float64}}()
    push_err!(k, v) = push!(get!(errs, k, Float64[]), v)
    for T in (5.0, 20.0, 60.0, 120.0), μ in (50.0, 150.0, 300.0, 450.0, 600.0)
        x = [T, μ]
        xb = BigFloat.(x)
        χ̄ = stationary_point(Φ, x, [μ / 2])
        r1 = ForwardDiff.gradient(Pex, xb)
        r2 = ForwardDiff.hessian(Pex, xb)
        r3 = reshape(ForwardDiff.jacobian(y -> ForwardDiff.hessian(Pex, y), xb), 2, 2, 2)
        _, P1, P2, P3 = pressure_derivatives(Φ, x, χ̄)
        P(y) = pressure(Φ, y, χ̄)
        E1, E2 = ForwardDiff.gradient(P, x), ForwardDiff.hessian(P, x)
        E3 = reshape(ForwardDiff.jacobian(y -> ForwardDiff.hessian(P, y), x), 2, 2, 2)
        # normwise relative error of each derivative tensor
        for (k, a, b) in (("hard1", P1, r1), ("hard2", P2, r2), ("hard3", P3, r3),
                          ("easy1", E1, r1), ("easy2", E2, r2), ("easy3", E3, r3))
            push_err!(k, Float64(maximum(abs.(a .- b)) / maximum(abs.(b))))
        end
        # fourth and fifth order: nested duals through the gap solver (easy way), the 2n+1 rule with the
        # quadratic Taylor polynomial of χ̄ (pressure_surface), and at fourth order the 𝒟 recursion,
        # whose nested AD grows exponentially with the order
        ψ = pressure_surface(Φ, x, χ̄; degree = 2)
        for k in (4, 5)
            αs = [(k - j, j) for j in 0:k]
            ref = [dmix(Pex, xb, α) for α in αs]
            routes = [("easy", α -> dmix(P, x, α)), ("surf", α -> dmix(ψ, zero(x), α))]
            k == 4 && push!(routes, ("Dop", α -> pressure_coefficient(Φ, x, χ̄, α)))
            for (name, f) in routes
                c = [f(α) for α in αs]
                push_err!("$name$k", Float64(maximum(abs.(c .- ref)) / maximum(abs.(ref))))   # normwise over the k+1 components
            end
        end
    end
    keys_ = sort(collect(keys(errs)))
    writecsv("toy_accuracy.csv", ["method_order", "max", "median"], 1:length(keys_),
             [maximum(errs[k]) for k in keys_], [median(errs[k]) for k in keys_])
    open(joinpath(DATA, "toy_accuracy_keys.txt"), "w") do io
        foreach(k -> println(io, k), keys_)
    end
end end

# ---------------------------------------------------------------------------
# NJL model, χ = {M}: c02, c03 at T = 0.1 MeV and c20, c30 at μ = 0
# ---------------------------------------------------------------------------
if "njl" in SECTIONS let
    Φ = njl_potential(diquarks = false)
    guesses(y) = ([400.0], [150.0], [10.0])
    Pfun = pressure_fn(Φ, guesses; Pref = -Φ([0.1, 0.0], solve_global(Φ, [0.1, 0.0], guesses([0.1, 0.0]))))

    # μ slice at T = 0.1 MeV
    μs = collect(300.0:0.5:500.0)
    cols = [Float64[] for _ in 1:12]
    for μ in μs
        x = [0.1, μ]
        χ̄ = solve_global(Φ, x, guesses(x))
        H, T3 = tensors(Φ, x, χ̄)
        _, P1, P2, P3 = pressure_derivatives(Φ, x, χ̄)
        a, b, M = 2, 3, 3                   # indices: μ, (T unused), M in z = [T, μ, M]
        h = H[M, M]
        d1 = H[a, M]
        # truncations of c03 in inverse powers of ∂²_M Ω (paper Eq. for c̃_{0,3})
        t0 = -T3[a, a, a]
        t1 = t0 + 3d1 * T3[a, a, M] / h
        t2 = t1 - 3d1^2 * T3[a, M, M] / h^2
        fd1, fd2, fd3 = fd_derivatives(y -> Pfun([0.1, y[1]]), [μ], 1.0; sigdigits = 6)
        vals = (μ, χ̄[1], P1[2], P2[2, 2], P3[2, 2, 2], -H[a, a], t0, t1, t2, fd2[1, 1], fd3[1], fd1[1])
        foreach(i -> push!(cols[i], vals[i]), 1:12)
    end
    writecsv("njl_mu_T0.1.csv", ["mu", "M", "c01", "c02", "c03", "c02_naive", "c03_naive",
                                 "c03_trunc1", "c03_trunc2", "c02_fd", "c03_fd", "c01_fd"], cols...)

    # T slice at μ = 0
    Ts = collect(5.0:1.0:300.0)
    cols = [Float64[] for _ in 1:9]
    for T in Ts
        x = [T, 0.0]
        χ̄ = solve_global(Φ, x, guesses(x))
        H, T3 = tensors(Φ, x, χ̄)
        _, P1, P2, P3 = pressure_derivatives(Φ, x, χ̄)
        fd1, fd2, fd3 = fd_derivatives(y -> Pfun([y[1], 0.0]), [T], 1.0; sigdigits = 6)
        vals = (T, χ̄[1], P2[1, 1], P3[1, 1, 1], -H[1, 1], -T3[1, 1, 1], fd2[1, 1], fd3[1], P1[1])
        foreach(i -> push!(cols[i], vals[i]), 1:9)
    end
    writecsv("njl_T_mu0.csv", ["T", "M", "c20", "c30", "c20_naive", "c30_naive", "c20_fd", "c30_fd", "c10"], cols...)
end end

# ---------------------------------------------------------------------------
# 2SC (minimal scheme): c_s² at T = 0 and along μ = 400 MeV; c_V
# ---------------------------------------------------------------------------
if "twosc" in SECTIONS let
    Φ0 = njl_potential(T = 0)
    g0(y) = ([399.0, 0.0], [60.0, 200.0], [10.0, 230.0], [8.0, 0.0])
    Pvac = -Φ0([0.0], [399.4427765, 0.0])
    P0 = pressure_fn(Φ0, g0; Pref = Pvac)
    cols = [Float64[] for _ in 1:8]
    for μ in 326.0:1.0:600.0
        x = [μ]
        χ̄ = solve_global(Φ0, x, g0(x))
        _, P1, P2 = pressure_derivatives(Φ0, x, χ̄; order = 2)
        n1, n2, _ = naive_derivatives(Φ0, x, χ̄)
        f1, f2, _ = fd_derivatives(P0, x, 1.0; sigdigits = 17)
        vals = (μ, χ̄[1], χ̄[2], sound_speed2(x, P1, P2), sound_speed2(x, n1, n2),
                sound_speed2(x, f1, f2), P2[1, 1], P1[1])
        foreach(i -> push!(cols[i], vals[i]), 1:8)
    end
    writecsv("twosc_T0.csv", ["mu", "M", "Delta", "cs2", "cs2_naive", "cs2_fd", "c02", "n"], cols...)

    Φ = njl_potential()
    g(y) = ([399.0, 0.0], [15.0, 200.0], [10.0, 100.0], [10.0, 20.0], [8.0, 0.0])
    PT = pressure_fn(Φ, g; Pref = Pvac)
    cols = [Float64[] for _ in 1:10]
    for T in 2.0:1.0:140.0
        x = [T, 400.0]
        χ̄ = solve_global(Φ, x, g(x))
        _, P1, P2 = pressure_derivatives(Φ, x, χ̄; order = 2)
        n1, n2, _ = naive_derivatives(Φ, x, χ̄)
        f1, f2, _ = fd_derivatives(PT, x, 1.0; sigdigits = 17)
        vals = (T, χ̄[1], χ̄[2], sound_speed2(x, P1, P2), sound_speed2(x, n1, n2), sound_speed2(x, f1, f2),
                heat_capacity_V(x, P2), heat_capacity_V(x, n2), heat_capacity_V(x, f2), P1[1])
        foreach(i -> push!(cols[i], vals[i]), 1:10)
    end
    writecsv("twosc_mu400.csv", ["T", "M", "Delta", "cs2", "cs2_naive", "cs2_fd", "cV", "cV_naive", "cV_fd", "s"], cols...)
end end

# ---------------------------------------------------------------------------
# Finite-difference error versus step size, against Float64 and BigFloat references
# ---------------------------------------------------------------------------
if "fdscan" in SECTIONS let
    hs = 10 .^ range(-4, 1; length = 41)
    safe(f) = try f() catch; (fill(NaN, 1), fill(NaN, 1, 1), fill(NaN, 1)) end
    # (a) NJL χ = {M}: c03 at T = 0.1 MeV, μ = 420 MeV
    Φ = njl_potential(diquarks = false)
    x = [0.1, 420.0]
    χ̄ = stationary_point(Φ, x, [30.0])
    c03 = pressure_derivatives(Φ, x, χ̄)[4][2, 2, 2]
    c02 = pressure_derivatives(Φ, x, χ̄)[3][2, 2]
    Φb = njl_potential(diquarks = false; R = BigFloat)
    xb = BigFloat.(x)
    χb = stationary_point(Φb, xb, BigFloat.(χ̄))
    rb = pressure_derivatives(Φb, xb, χb)
    Pvac = -Φ([0.1, 0.0], stationary_point(Φ, [0.1, 0.0], [400.0]))
    Pμ(y) = pressure(Φ, [0.1, y[1]], χ̄) - Pvac
    cols = [hs]
    hdr = ["h"]
    for d in (6, 10, nothing)
        e2, e3 = Float64[], Float64[]
        for h in hs
            _, f2, f3 = safe(() -> fd_derivatives(Pμ, [420.0], h; sigdigits = d))
            push!(e2, relerr(f2[1, 1], c02)); push!(e3, relerr(f3[1], c03))
        end
        push!(cols, e2, e3)
        push!(hdr, "c02_d$(something(d, 16))", "c03_d$(something(d, 16))")
    end
    writecsv("fdscan_njl.csv", hdr, cols...)
    open(joinpath(DATA, "fdscan_njl_reference.txt"), "w") do io
        println(io, "c02_float64 = ", c02, "\nc02_bigfloat = ", Float64(rb[3][2, 2]),
                "\nrel_c02 = ", relerr(c02, Float64(rb[3][2, 2])),
                "\nc03_float64 = ", c03, "\nc03_bigfloat = ", Float64(rb[4][2, 2, 2]),
                "\nrel_c03 = ", relerr(c03, Float64(rb[4][2, 2, 2])))
    end

    # (b) 2SC at T = 0, μ = 400 MeV: c_s²
    Φ0 = njl_potential(T = 0)
    x = [400.0]
    χ̄ = stationary_point(Φ0, x, [15.0, 216.0])
    _, P1, P2 = pressure_derivatives(Φ0, x, χ̄; order = 2)
    cs2 = sound_speed2(x, P1, P2)
    Φ0b = njl_potential(T = 0; R = BigFloat)
    χb = stationary_point(Φ0b, BigFloat.(x), BigFloat.(χ̄))
    _, B1, B2 = pressure_derivatives(Φ0b, BigFloat.(x), χb; order = 2)
    Pvac = -Φ0([0.0], [399.4427765, 0.0])
    Ps(y) = pressure(Φ0, y, χ̄) - Pvac
    cols = [hs]; hdr = ["h"]
    for d in (6, 10, nothing)
        e = Float64[]
        for h in hs
            f1, f2, _ = safe(() -> fd_derivatives(Ps, x, h; sigdigits = d))
            push!(e, relerr(try sound_speed2(x, f1, f2) catch; NaN end, cs2))
        end
        push!(cols, e); push!(hdr, "cs2_d$(something(d, 16))")
    end
    writecsv("fdscan_2sc.csv", hdr, cols...)
    open(joinpath(DATA, "fdscan_2sc_reference.txt"), "w") do io
        println(io, "cs2_float64 = ", cs2, "\ncs2_bigfloat = ", Float64(sound_speed2(BigFloat.(x), B1, B2)),
                "\nrel = ", relerr(cs2, Float64(sound_speed2(BigFloat.(x), B1, B2))))
    end
end end

# ---------------------------------------------------------------------------
# Higher-order stencils in the setting of fdscan (a, b): five-point second derivative,
# one Richardson step on the three-point stencil, and the six-point third derivative
# ---------------------------------------------------------------------------
if "fdorder" in SECTIONS let
    hs = 10 .^ range(-4, 1; length = 41)
    Φ = njl_potential(diquarks = false)
    x = [0.1, 420.0]
    χ̄ = stationary_point(Φ, x, [30.0])
    r = pressure_derivatives(Φ, x, χ̄)
    c02, c03 = r[3][2, 2], r[4][2, 2, 2]
    Pvac = -Φ([0.1, 0.0], stationary_point(Φ, [0.1, 0.0], [400.0]))
    safe(f) = try f() catch; NaN end
    cols = [hs]; hdr = ["h"]
    for d in (6, 10, nothing)
        P(m) = (v = pressure(Φ, [0.1, m], χ̄) - Pvac; d === nothing ? v : round(v; sigdigits = d))
        d2(h) = (P(420 + h) - 2P(420) + P(420 - h)) / h^2
        d2_5(h) = (-P(420 + 2h) + 16P(420 + h) - 30P(420) + 16P(420 - h) - P(420 - 2h)) / (12h^2)
        d2_R(h) = (4d2(h / 2) - d2(h)) / 3
        d3_6(h) = (-P(420 + 3h) + 8P(420 + 2h) - 13P(420 + h) + 13P(420 - h) - 8P(420 - 2h) + P(420 - 3h)) / (8h^3)
        for (f, c, name) in ((d2_5, c02, "c02_5pt"), (d2_R, c02, "c02_rich"), (d3_6, c03, "c03_6pt"))
            push!(cols, [relerr(safe(() -> f(h)), c) for h in hs]); push!(hdr, "$(name)_d$(something(d, 16))")
        end
    end
    writecsv("fdscan_njl_higher.csv", hdr, cols...)
end end

# ---------------------------------------------------------------------------
# Quadrature: doubling the nodes and the refinement levels, for the third and fourth
# derivatives (NJL at T = 0.1 MeV, μ = 420 MeV; CMF at the maximum of χ_B, T = 16.5 MeV)
# ---------------------------------------------------------------------------
if "quad" in SECTIONS let
    c04(Φ, x, χ̄) = dmix(pressure_surface(Φ, x, χ̄; degree = 2), zero(x), (0, 4))
    open(joinpath(DATA, "quadrature.txt"), "w") do io
        println(io, "model nodes levels c02 c03 c04")
        for (name, model, x, solve) in (
                ("NJL", (n, l) -> njl_potential(diquarks = false; nodes = n, levels = l), [0.1, 420.0],
                 (Φ, x) -> stationary_point(Φ, x, [30.0])),
                ("CMF", (n, l) -> cmf_potential(; nodes = n, levels = l), [16.5, 908.161737089],
                 (Φ, x) -> solve_global(Φ, x, ([-93.3, -106.56, 0.0], [-60.0, -99.0, 20.0], [-75.0, -101.0, 10.0]);
                                        admissible = saddle_ok)))
            for (n, l) in ((16, 14), (32, 14), (16, 28), (32, 28))
                Φ = model(n, l)
                χ̄ = solve(Φ, x)
                r = pressure_derivatives(Φ, x, χ̄)
                println(io, name, " ", n, " ", l, " ", r[3][2, 2], " ", r[4][2, 2, 2], " ", c04(Φ, x, χ̄))
            end
        end
    end
end end

# ---------------------------------------------------------------------------
# Mean fields of the NJL model with and without pairing on common ranges (appendix figure)
# ---------------------------------------------------------------------------
if "gaps" in SECTIONS let
    Φ1 = njl_potential(diquarks = false); Φ2 = njl_potential(); Φ20 = njl_potential(T = 0)
    g1(prev) = (prev, [400.0], [150.0], [10.0])
    g2(prev) = (prev, [399.0, 0.0], [15.0, 250.0], [40.0, 200.0], [15.0, 0.0])
    μs = collect(300.0:1.0:600.0)
    cols = [μs, Float64[], Float64[], Float64[]]
    p1 = nothing; p2 = nothing
    for μ in μs
        p1 = solve_global(Φ1, [0.1, μ], g1(p1)); p2 = solve_global(Φ20, [μ], g2(p2))
        push!(cols[2], p1[1]); push!(cols[3], p2[1]); push!(cols[4], abs(p2[2]))
    end
    writecsv("gaps_mu.csv", ["mu", "M_single", "M_2sc", "Delta_2sc"], cols...)
    Ts = collect(1.0:1.0:300.0)
    cols = [Ts, Float64[], Float64[], Float64[]]
    p1 = nothing; p2 = nothing
    for T in Ts
        p1 = solve_global(Φ1, [T, 0.0], g1(p1)); p2 = solve_global(Φ2, [T, 400.0], g2(p2))
        push!(cols[2], p1[1]); push!(cols[3], p2[1]); push!(cols[4], abs(p2[2]))
    end
    writecsv("gaps_T.csv", ["T", "M_single", "M_2sc", "Delta_2sc"], cols...)
end end

# ---------------------------------------------------------------------------
# Magnetized NJL: magnetization and magnetic susceptibility
# ---------------------------------------------------------------------------
if "mag" in SECTIONS let
    Φ = magnetized_njl_potential()
    for eB in (1.0e5, 3.0e5)                                   # 0.1 and 0.3 GeV²
        cols = [Float64[] for _ in 1:9]
        χ̄ = [400.0]
        for T in 40.0:2.0:240.0
            x = [T, 0.0, eB]
            χ̄ = stationary_point(Φ, x, χ̄)                     # crossover: continuation is safe
            _, P1, P2 = pressure_derivatives(Φ, x, χ̄; order = 2)
            n1, n2, _ = naive_derivatives(Φ, x, χ̄)
            f1, f2, _ = fd_derivatives(y -> pressure(Φ, [T, 0.0, y[1]], χ̄), [eB], 1000.0)
            vals = (T, χ̄[1], P1[3], P2[3, 3], n2[3, 3], f2[1, 1], P2[1, 3], n2[1, 3], f1[1])
            foreach(i -> push!(cols[i], vals[i]), 1:9)
        end
        writecsv("mag_mu0_eB$(round(Int, eB/1e3)).csv",
                 ["T", "M", "magnetization", "chiB", "chiB_naive", "chiB_fd", "dsdB", "dsdB_naive", "magnetization_fd"], cols...)
    end
    # de Haas–van Alphen regime: dense, cold matter versus eB
    cols = [Float64[] for _ in 1:7]
    gm(y) = ([400.0], [100.0], [20.0], [5.0])
    for eB in 2.0e4:250.0:2.0e5
        x = [5.0, 450.0, eB]
        χ̄ = solve_global(Φ, x, gm(x))
        _, P1, P2 = pressure_derivatives(Φ, x, χ̄; order = 2)
        n1, n2, _ = naive_derivatives(Φ, x, χ̄)
        f1, f2, _ = fd_derivatives(y -> pressure(Φ, [5.0, 450.0, y[1]], χ̄), [eB], 2000.0)
        _, g2, _ = fd_derivatives(y -> pressure(Φ, [5.0, 450.0, y[1]], χ̄), [eB], 200.0)
        vals = (eB, χ̄[1], P1[3], P2[3, 3], n2[3, 3], f2[1, 1], g2[1, 1])
        foreach(i -> push!(cols[i], vals[i]), 1:7)
    end
    writecsv("mag_dHvA.csv", ["eB", "M", "magnetization", "chiB", "chiB_naive", "chiB_fd", "chiB_fd_h200"], cols...)
end end

# ---------------------------------------------------------------------------
# Three-flavor NJL model at T = 0: neutral quark matter in β-equilibrium and
# symmetric quark matter. c_s² = n/(μ ∂n/∂μ) from constrained derivatives, from the
# naive derivative, and from central differences of the pressure stored to eight
# digits, with the global gap solver at every stencil point (step 1 MeV in μ)
# ---------------------------------------------------------------------------
if "beta" in SECTIONS let
    n0 = 0.16 * 197.3269804^3                                    # saturation density in MeV³
    onsets = Float64[]
    for neutral in (true, false)
        Φ, masses = njl3_potential(; neutral)
        adm = neutral ? neutral_ok : saddle_ok
        vac = neutral ? [-38.9, -38.9, -46.7, 372.0, -5.0] : [-38.9, -38.9, -46.7, 372.0]
        dense = neutral ? [-2.0, -1.5, -40.0, 380.0, -60.0] : [-2.0, -2.0, -40.0, 380.0]
        solve(μ, prev) = solve_global(Φ, [μ], (prev, vac, dense); admissible = adm)
        p8(μ, prev) = round(-Φ([μ], solve(μ, prev)); sigdigits = 8)
        μQ(χ) = neutral ? χ[5] : 0.0
        cols = [Float64[] for _ in 1:13]
        sols = Vector{Float64}[]
        prev = nothing
        for μ in 366.0:0.5:800.0
            x = [μ]
            χ̄ = solve(μ, prev)
            χ̄ === nothing && continue                           # vacuum: H is singular in μ_Q
            prev = χ̄
            _, P1, P2 = pressure_derivatives(Φ, x, χ̄; order = 2)
            _, n2, _ = naive_derivatives(Φ, x, χ̄)
            n = P1[1]
            n > 1e-6 * n0 || continue                            # vacuum below the onset
            h = 1.0
            cs2_fd = try
                pm, p0, pp = p8(μ - h, χ̄), p8(μ, χ̄), p8(μ + h, χ̄)
                (pp - pm) / 2h / (μ * (pp - 2p0 + pm) / h^2)
            catch
                NaN                                              # no admissible solution at a stencil point
            end
            H = ForwardDiff.hessian(c -> Φ(x, c), χ̄)
            ev = eigvals(Symmetric(H))
            vals = (μ, -Φ(x, χ̄), n / 3 / n0, n / (μ * P2[1, 1]), n / (μ * n2[1, 1]), cs2_fd,
                    masses(χ̄)..., χ̄[4], μQ(χ̄), count(<(0), ev), minimum(abs, ev))
            foreach(i -> push!(cols[i], vals[i]), 1:13)
            push!(sols, χ̄)
        end
        @printf("%s: H has %s negative eigenvalues\n", neutral ? "neutral" : "symmetric", string(unique(cols[12])))
        writecsv(neutral ? "beta_neutral.csv" : "beta_symmetric.csv", ["mu", "P", "nB_n0", "cs2", "cs2_naive", "cs2_fd",
                 "M_u", "M_d", "M_s", "mu_V", "mu_Q", "neg_eig_H", "min_abs_eig_H"], cols...)
        # strange-quark onset, μ_s = μ_V + Q_s μ_Q = M_s, by bisection between grid points
        gs(χ) = χ[4] - μQ(χ) / 3 - masses(χ)[3]
        i = findfirst(χ -> gs(χ) > 0, sols)
        a, b = cols[1][i-1], cols[1][i]
        for _ in 1:20                                            # to 5e-7 MeV; closer to the threshold, the Fermi momentum of s quarks underflows the derivatives
            c = (a + b) / 2
            gs(solve(c, sols[i-1])) < 0 ? (a = c) : (b = c)
        end
        χo = solve(b, sols[i-1])
        _, P1o = pressure_derivatives(Φ, [b], χo; order = 1)
        append!(onsets, (b, P1o[1] / 3 / n0))
    end
    writecsv("beta_onsets.csv", ["mu_neutral", "nB_n0_neutral", "mu_symmetric", "nB_n0_symmetric"], ([v] for v in onsets)...)
end end

# ---------------------------------------------------------------------------
# Minimal CMF model: baryon susceptibility around the liquid–gas endpoint
# ---------------------------------------------------------------------------
if "cmf" in SECTIONS let
    Φ = cmf_potential()
    gc(y, prev) = (prev..., [-93.3, -106.56, 0.0], [-60.0, -99.0, 20.0], [-75.0, -101.0, 10.0])
    for T in (6.0, 12.0, 16.5, 20.0, 24.0)                   # critical endpoint: T_c = 16.40, μ_B = 908.3 MeV
        cols = [Float64[] for _ in 1:15]
        prev = Any[]
        for μ in vcat(880.0:0.25:904.75, 905.0:0.02:911.0, 911.25:0.25:960.0)
            x = [T, μ]
            χ̄ = solve_global(Φ, x, gc(x, prev); admissible = saddle_ok)
            χ̄ === nothing && continue
            prev = Any[χ̄]
            _, P1, P2 = pressure_derivatives(Φ, x, χ̄; order = 2)
            _, n2, _ = naive_derivatives(Φ, x, χ̄)
            # fourth derivative from the 2n+1 rule: the pressure on the quadratic surface
            # χ̄ + S δ + ∂²χ̄[δ, δ]/2 (one more linear solve than the tangent plane) is exact to fifth order
            ψ = pressure_surface(Φ, x, χ̄; degree = 2)
            d4(f, t) = ForwardDiff.derivative(a -> ForwardDiff.derivative(b -> ForwardDiff.derivative(c ->
                       ForwardDiff.derivative(f, c), b), a), t)
            c04 = d4(t -> ψ([0.0, t]), 0.0)
            c04_easy = d4(m -> pressure(Φ, [T, m], χ̄), μ)       # cross-check: nested duals through the gap solver
            # central differences of the pressure stored to eight digits, with the global, branch-selecting
            # gap solver at every stencil point, as for a tabulated EoS (NaN if no admissible solution is found)
            p8(m) = round(-Φ([T, m], solve_global(Φ, [T, m], gc([T, m], Any[χ̄]); admissible = saddle_ok)); sigdigits = 8)
            fd(f) = try f() catch; NaN end
            f2 = fd(() -> (p8(μ + 0.5) - 2p8(μ) + p8(μ - 0.5)) / 0.5^2)
            f4(h) = fd(() -> (p8(μ + 2h) - 4p8(μ + h) + 6p8(μ) - 4p8(μ - h) + p8(μ - 2h)) / h^4)
            H = ForwardDiff.hessian(c -> Φ(x, c), χ̄)
            vals = (μ, χ̄[1], χ̄[2], χ̄[3], P1[2], P2[2, 2], n2[2, 2], f2,
                    sound_speed2(x, P1, P2), minimum(abs.(eigvals(Symmetric(H)))), c04, f4(0.5), f4(1.0), f4(2.0), c04_easy)
            foreach(i -> push!(cols[i], vals[i]), 1:15)
        end
        writecsv("cmf_T$(replace(string(T), "." => "p")).csv", ["muB", "sigma", "zeta", "omega", "nB", "chiB", "chiB_naive",
                                               "chiB_fd", "cs2", "min_abs_eig_H", "c04", "c04_fd_h05", "c04_fd_h1", "c04_fd_h2", "c04_easy"], cols...)
    end
end end

# ---------------------------------------------------------------------------
# Φ-derivable Hartree–Fock functional: N internal variables
# ---------------------------------------------------------------------------
if "hf" in SECTIONS let
    LinearAlgebra.BLAS.set_num_threads(1)
    x = [10.0, 40.0]
    rows = [Float64[] for _ in 1:11]
    for N in (8, 16, 32, 64, 128, 256)
        Φ, p, solve = hf_functional(; N)
        n̄ = solve(x)
        r = pressure_derivatives(Φ, x, n̄; order = 2)
        t = timeit(() -> pressure_derivatives(Φ, x, n̄; order = 2))
        # third order: full tensor Φ⁽³⁾ contracted with t (Prop. 3) versus the
        # tangent-plane function of the d external variables only (Cor. 2)
        r3p = tangent_plane_derivatives(Φ, x, n̄)
        t3p = timeit(() -> tangent_plane_derivatives(Φ, x, n̄))
        r3 = pressure_derivatives(Φ, x, n̄)
        t3 = timeit(() -> pressure_derivatives(Φ, x, n̄))
        e3 = maximum(abs.(r3[4] .- r3p[4])) / maximum(abs.(r3[4]))
        vals = (N, r[2][2], r[3][2, 2], r[3][1, 1], r[3][1, 2], naive_derivatives(Φ, x, n̄)[2][2, 2], t, t3, t3p, e3, r3p[4][2, 2, 2])
        foreach(i -> push!(rows[i], vals[i]), 1:11)
    end
    writecsv("hf_convergence.csv", ["N", "n", "c02", "c20", "c11", "c02_naive", "time_s",
                                    "time3_tensor_s", "time3_tangent_s", "relerr3_tangent", "c03"], rows...)
    Φ, p, solve = hf_functional(; N = 64)
    Φ0, _, solve0 = hf_functional(; N = 64, V0 = 0.0)
    ħc3 = 197.3269804^3
    cols = [Float64[] for _ in 1:6]
    μ0 = -20.0
    for μ in 0.0:1.0:80.0
        x = [10.0, μ]
        n̄ = solve(x)
        _, P1, P2 = pressure_derivatives(Φ, x, n̄; order = 2)
        Pf(y) = pressure(Φ, [10.0, y[1]], n̄)
        _, f2, _ = fd_derivatives(Pf, [μ], 0.5; sigdigits = 8)
        # free gas at the same density: Newton in its chemical potential
        Q2 = 0.0
        for _ in 1:50
            _, Q1, Q2m = pressure_derivatives(Φ0, [10.0, μ0], solve0([10.0, μ0]); order = 2)
            Q2 = Q2m[2, 2]
            δ = (Q1[2] - P1[2]) / Q2
            μ0 -= δ
            abs(δ) < 1e-12 && break
        end
        vals = (μ, P1[2] / ħc3, P2[2, 2], f2[1, 1], Q2, μ0)
        foreach(i -> push!(cols[i], vals[i]), 1:6)
    end
    writecsv("hf_mu.csv", ["mu", "n_fm3", "c02", "c02_fd", "c02_free_same_n", "mu_free"], cols...)
end end

# ---------------------------------------------------------------------------
# Cost per phase-space point (after compilation)
# ---------------------------------------------------------------------------
if "cost" in SECTIONS let
    LinearAlgebra.BLAS.set_num_threads(1)
    Φ = njl_potential()
    x = [40.0, 400.0]
    g(y) = ([399.0, 0.0], [15.0, 250.0])
    χ̄ = solve_global(Φ, x, g(x))
    P(y) = pressure(Φ, y, χ̄)
    Pg = pressure_fn(Φ, g)
    t_gap = timeit(() -> stationary_point(Φ, x, χ̄ .+ 1))   # Newton started 1 MeV away in each field
    t_glob = timeit(() -> solve_global(Φ, x, g(x)))         # both starting values, stable solution kept
    t_h2 = timeit(() -> pressure_derivatives(Φ, x, χ̄; order = 2))
    t_h3 = timeit(() -> pressure_derivatives(Φ, x, χ̄; order = 3))
    t_tp = timeit(() -> tangent_plane_derivatives(Φ, x, χ̄))
    t_e2 = timeit(() -> ForwardDiff.hessian(P, x))
    t_e3 = timeit(() -> ForwardDiff.jacobian(y -> ForwardDiff.hessian(P, y), x))
    t_fd = timeit(() -> fd_derivatives(Pg, x, 1.0))
    t_fdl = timeit(() -> fd_derivatives(P, x, 1.0))   # Newton at each stencil point starts from the central solution
    writecsv("cost.csv", ["gap_solve", "gap_global", "hard_order2", "hard_order3", "tangent_order3", "easy_order2", "easy_order3",
                          "fd_order2_global", "fd_local"],
             [t_gap], [t_glob], [t_h2], [t_h3], [t_tp], [t_e2], [t_e3], [t_fd], [t_fdl])
end end

# ---------------------------------------------------------------------------
# Cost of a finite-difference stencil versus N for the Hartree–Fock functional
# ---------------------------------------------------------------------------
if "hfcost" in SECTIONS let
    LinearAlgebra.BLAS.set_num_threads(1)
    x = [10.0, 40.0]
    cols = [Float64[] for _ in 1:5]
    for N in (8, 16, 32, 64, 128, 256)
        Φ, p, solve = hf_functional(; N)
        n̄ = solve(x)
        n1 = solve(x .+ [1.0, 0.0])                    # solution at a neighbouring stencil point
        # Newton's method, which forms H by AD at every step
        t_gap = timeit(() -> stationary_point(Φ, x, n1))
        t_fd = timeit(() -> fd_derivatives(y -> pressure(Φ, y, n̄), x, 1.0))   # 13 solutions started at n̄
        # the damped fixed-point iteration of the model, which needs no Hessian
        t_gfp = timeit(() -> solve(x; n0 = n1, polish = false))
        t_fdfp = timeit(() -> fd_derivatives(y -> -Φ(y, solve(y; n0 = n̄, polish = false)), x, 1.0))
        vals = (N, t_gap, t_fd, t_gfp, t_fdfp)
        foreach(i -> push!(cols[i], vals[i]), 1:5)
        println("N = $N: Newton ", t_gap, " s, stencil ", t_fd, " s; fixed point ", t_gfp, " s, stencil ", t_fdfp, " s")
    end
    writecsv("hf_cost.csv", ["N", "time_gap_s", "time_fd13_s", "time_gap_fixedpoint_s", "time_fd13_fixedpoint_s"], cols...)
    # truncation of the momentum range: c02 and c20 for two cutoffs and two grids
    open(joinpath(DATA, "hf_cutoff.txt"), "w") do io
        println(io, "pmax N c02 c20")
        for pmax in (600.0, 800.0), N in (64, 128)
            Φ, _, solve = hf_functional(; N, pmax)
            _, _, P2 = pressure_derivatives(Φ, x, solve(x); order = 2)
            println(io, pmax, " ", N, " ", P2[2, 2], " ", P2[1, 1])
        end
    end
end end

# ---------------------------------------------------------------------------
# Hartree–Fock: ∇²P = Φ_xn H⁻¹ Φ_nx (Φ is linear in x at fixed n) with H and Φ_nx
# assembled from the structure of the functional instead of by dense forward-mode AD
# ---------------------------------------------------------------------------
if "hfstruct" in SECTIONS let
    LinearAlgebra.BLAS.set_num_threads(1)
    x = [10.0, 40.0]
    cols = [Float64[] for _ in 1:3]
    for N in (8, 16, 32, 64, 128, 256)
        Φ, _, solve, blocks = hf_functional(; N)
        n̄ = solve(x)
        function χ(x, n)
            H, B = blocks(x, n)
            return B' * (Symmetric(H) \ B)
        end
        r = pressure_derivatives(Φ, x, n̄; order = 2)[3]
        vals = (N, timeit(() -> χ(x, n̄)), maximum(abs.(χ(x, n̄) .- r)) / maximum(abs.(r)))
        foreach(i -> push!(cols[i], vals[i]), 1:3)
        println("N = $N: structured ", vals[2], " s, deviation from AD ", vals[3])
    end
    writecsv("hf_structured.csv", ["N", "time_s", "relerr_vs_AD"], cols...)
end end
