# Numbers quoted in the text that no figure or table shows: agreement of the hard
# and easy ways at test points and near the CMF critical endpoint, the cost of the
# fourth and fifth derivatives in the CMF model, 256-bit checks at the grid points
# where the two fourth-order routes differ most, and the comparison with the C++
# library. Reads data/cmf_T*.csv and data/beta_neutral.csv (from generate.jl).
#   julia --project=code code/scripts/checks.jl [agree cep timing bigfloat cpp]
# Writes data/checks.txt with the sections that were run.
include(joinpath(@__DIR__, "common.jl"))

const SECTIONS = isempty(ARGS) ? ["agree", "cep", "timing", "bigfloat", "cpp"] : ARGS
setprecision(BigFloat, 256)

const LOG = IOBuffer()
say(s) = (println(s); println(LOG, s))

normdev(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
d3(P, x) = (n = length(x); reshape(ForwardDiff.jacobian(y -> ForwardDiff.hessian(P, y), x), n, n, n))
nd(f, k) = k == 0 ? f : t -> ForwardDiff.derivative(nd(f, k - 1), t)

"Normwise relative deviation of the easy way from the hard way at second and third order."
function hard_vs_easy(Φ, x, χ̄)
    _, _, H2, H3 = pressure_derivatives(Φ, x, χ̄)
    P(y) = pressure(Φ, y, χ̄)
    return normdev(ForwardDiff.hessian(P, x), H2), normdev(d3(P, x), H3)
end

# as in generate.jl: first call excluded (compilation), minimum over repeated runs below a second
function timeit(f)
    f()
    t = @elapsed f()
    return t < 1 ? minimum(@elapsed(f()) for _ in 1:5) : t
end

cmf_file(T) = "cmf_T$(replace(string(T), "." => "p")).csv"
"Solution at grid point `i` of a cmf_T*.csv file, polished by Newton's method."
cmf_solution(Φ, d, T, i) = stationary_point(Φ, [T, d["muB"][i]], [d["sigma"][i], d["zeta"][i], d["omega"][i]])

# ---------------------------------------------------------------------------
# Hard way vs easy way at test points in each model of the examples section,
# with the stable solution selected as in generate.jl
# ---------------------------------------------------------------------------
if "agree" in SECTIONS let
    say("# Hard way vs easy way at test points (normwise relative deviation at second and third order)")
    njl = njl_potential(diquarks = false)
    gnjl(y) = ([400.0], [150.0], [10.0])
    twosc, twosc0 = njl_potential(), njl_potential(T = 0)
    g2sc(y) = ([399.0, 0.0], [15.0, 200.0], [10.0, 100.0], [10.0, 20.0], [8.0, 0.0])
    g2sc0(y) = ([399.0, 0.0], [60.0, 200.0], [10.0, 230.0], [8.0, 0.0])
    mag = magnetized_njl_potential()
    gmag(y) = ([400.0], [100.0], [20.0], [5.0])
    cmf = cmf_potential()
    gcmf(y) = ([-93.3, -106.56, 0.0], [-60.0, -99.0, 20.0], [-75.0, -101.0, 10.0])
    β, _ = njl3_potential()
    βs, _ = njl3_potential(neutral = false)
    gβ(y) = ([-38.9, -38.9, -46.7, 372.0, -5.0], [-2.0, -1.5, -40.0, 380.0, -60.0])
    gβs(y) = ([-38.9, -38.9, -46.7, 372.0], [-2.0, -2.0, -40.0, 380.0])
    cases = [
        ("NJL, χ = {M}", njl, gnjl, posdef, [[0.1, 420.0], [150.0, 0.0]]),
        ("2SC", twosc, g2sc, posdef, [[40.0, 400.0], [10.0, 380.0]]),
        ("2SC, T = 0", twosc0, g2sc0, posdef, [[400.0]]),
        ("magnetized NJL", mag, gmag, posdef, [[150.0, 0.0, 1.0e5], [5.0, 450.0, 1.0e5]]),
        ("CMF", cmf, gcmf, saddle_ok, [[10.0, 930.0], [24.0, 940.0]]),
        ("three-flavor NJL, neutral", β, gβ, neutral_ok, [[500.0], [650.0]]),
        ("three-flavor NJL, symmetric", βs, gβs, saddle_ok, [[650.0]]),
    ]
    worst = [0.0, 0.0]
    for (name, Φ, g, adm, xs) in cases, x in xs
        χ̄ = solve_global(Φ, x, g(x); admissible = adm)
        e2, e3 = hard_vs_easy(Φ, x, χ̄)
        worst .= max.(worst, (e2, e3))
        say(@sprintf("%-28s x = %-22s second %.1e  third %.1e", name, string(x), e2, e3))
    end
    say(@sprintf("maximum over all test points: second %.1e  third %.1e", worst...))
end end

# ---------------------------------------------------------------------------
# CMF model near the critical endpoint (T_c = 16.40 MeV, μ_B = 908.3 MeV)
# ---------------------------------------------------------------------------
if "cep" in SECTIONS let
    Φ = cmf_potential()
    say("\n# CMF near the critical endpoint: hard vs easy, pointwise, on the grid 905 ≤ μ_B ≤ 911 MeV")
    for T in (16.5, 20.0, 24.0)
        d = readcsv_data(cmf_file(T))
        rows = [(d["muB"][i], hard_vs_easy(Φ, [T, d["muB"][i]], cmf_solution(Φ, d, T, i))...)
                for i in eachindex(d["muB"]) if 905.0 <= d["muB"][i] <= 911.0]
        i2, i3 = argmax([r[2] for r in rows]), argmax([r[3] for r in rows])
        say(@sprintf("T = %4.1f MeV: second order max %.1e (μ_B = %.2f MeV), third order max %.1e (μ_B = %.2f MeV)",
                     T, rows[i2][2], rows[i2][1], rows[i3][3], rows[i3][1]))
    end
    say("\n# Fourth order on all grid points: 2n+1 rule (c04) vs nested duals (c04_easy)")
    total, above = 0, []
    for T in (6.0, 12.0, 16.5, 20.0, 24.0)
        d = readcsv_data(cmf_file(T))
        δ = abs.(d["c04"] .- d["c04_easy"])
        rel = δ ./ maximum(abs, d["c04"])                      # relative to the largest magnitude at this T
        pw = δ ./ abs.(d["c04"])                               # pointwise
        i, j = argmax(rel), argmax(pw)
        say(@sprintf("T = %4.1f MeV: %d points, relative to max|c04| %.1e (μ_B = %.2f MeV), pointwise %.1e (μ_B = %.2f MeV)",
                     T, length(δ), rel[i], d["muB"][i], pw[j], d["muB"][j]))
        total += length(δ)
        append!(above, [(rel[k], T, d["muB"][k]) for k in eachindex(rel) if rel[k] > 1e-10])
    end
    say("points above 1e-10 relative to max|c04|: $(length(above)) of $total")
    foreach(a -> say(@sprintf("  T = %4.1f MeV, μ_B = %.2f MeV: %.1e", a[2], a[3], a[1])), sort(above; rev = true))
end end

# ---------------------------------------------------------------------------
# Cost per point of the fourth and fifth derivatives in the CMF model (one core)
# ---------------------------------------------------------------------------
if "timing" in SECTIONS let
    LinearAlgebra.BLAS.set_num_threads(1)
    Φ = cmf_potential()
    say("\n# CMF: time per point for ∂⁴P/∂μ_B⁴ and ∂⁵P/∂μ_B⁵ (2n+1 rule with n = 2, including both linear solves, vs nested duals through the gap solver)")
    for (T, μ) in ((16.5, 908.16), (6.0, 930.0))
        d = readcsv_data(cmf_file(T))
        x, χ̄ = [T, μ], cmf_solution(Φ, d, T, findfirst(==(μ), d["muB"]))
        surface(k) = () -> (ψ = pressure_surface(Φ, x, χ̄; degree = 2); nd(t -> ψ([0.0, t]), k)(0.0))
        easy(k) = () -> nd(m -> pressure(Φ, [T, m], χ̄), k)(μ)
        t4s, t4e, t5s, t5e = 1e3 .* timeit.((surface(4), easy(4), surface(5), easy(5)))
        say(@sprintf("T = %4.1f MeV, μ_B = %.2f MeV: fourth %.2f ms vs %.1f ms, fifth %.2f ms vs %.1f ms",
                     T, μ, t4s, t4e, t5s, t5e))
    end
end end

# ---------------------------------------------------------------------------
# 256-bit evaluation of c04 at the three grid points where the two routes differ most
# ---------------------------------------------------------------------------
if "bigfloat" in SECTIONS let
    Φ, Φb = cmf_potential(), cmf_potential(R = BigFloat)
    say("\n# c04 in 256-bit arithmetic at the three grid points with the largest deviation between the routes (relative to max|c04| at that T)")
    pts = []
    for T in (6.0, 12.0, 16.5, 20.0, 24.0)
        d = readcsv_data(cmf_file(T))
        s = maximum(abs, d["c04"])
        append!(pts, [(abs(d["c04"][i] - d["c04_easy"][i]) / s, T, i, s) for i in eachindex(d["muB"])])
    end
    for (dev, T, i, s) in sort(pts; rev = true, by = first)[1:3]
        d = readcsv_data(cmf_file(T))
        xb = BigFloat.([T, d["muB"][i]])
        χb = stationary_point(Φb, xb, BigFloat.(cmf_solution(Φ, d, T, i)))
        ψb = pressure_surface(Φb, xb, χb; degree = 2)
        ref = nd(t -> ψb([zero(t), t]), 4)(zero(BigFloat))
        say(@sprintf("T = %4.1f MeV, μ_B = %.2f MeV: routes differ by %.1e; from 256 bits, 2n+1 rule %.1e, nested duals %.1e",
                     T, d["muB"][i], dev, abs(d["c04"][i] - ref) / s, abs(d["c04_easy"][i] - ref) / s))
    end
end end

# ---------------------------------------------------------------------------
# C++ library: neutral three-flavor NJL matter from the mfderiv showcase
# (MeV/fm³ and fm⁻³, printed to 12 digits) against beta_neutral.csv
# ---------------------------------------------------------------------------
if "cpp" in SECTIONS let
    file = joinpath(get(ENV, "MFDERIV_DIR", joinpath(@__DIR__, "..", "..", "..", "mfderiv")), "showcase", "out", "njl_neutral.csv")
    say("\n# C++ library (mfderiv showcase output) vs data/beta_neutral.csv, maximum relative deviation")
    if !isfile(file)
        say("skipped: $file not found (set MFDERIV_DIR)")
    else
        hbc3 = 197.3269804^3                                   # MeV³ fm³
        lines = readlines(file)
        hdr = split(lines[1], ",")
        c = Dict(String(h) => [parse(Float64, split(l, ",")[k]) for l in lines[2:end]] for (k, h) in enumerate(hdr))
        j = readcsv_data("beta_neutral.csv")
        rows = []
        for (k, μ) in enumerate(c["mu"])
            i = findfirst(==(μ), j["mu"])
            i === nothing && continue
            push!(rows, (μ, abs(c["P"][k] * hbc3 / j["P"][i] - 1),
                         abs(c["n"][k] / (3 * 0.16 * j["nB_n0"][i]) - 1),   # n = 3 n_B, n₀ = 0.16 fm⁻³
                         abs(c["cs2"][k] / j["cs2"][i] - 1), j["P"][i]))
        end
        say(@sprintf("%d common points (μ = %.0f to %.0f MeV): P %.1e, n %.1e, c_s² %.1e", length(rows),
                     rows[1][1], rows[end][1], (maximum(r[k] for r in rows) for k in 2:4)...))
        # just above the onset, P relative to the vacuum is small and carries the round-off of Φ
        for r in filter(r -> max(r[2], r[3], r[4]) > 5e-12, rows)
            say(@sprintf("  above 5e-12 at μ = %.0f MeV (P = %.2e MeV⁴): P %.1e, n %.1e, c_s² %.1e", r[1], r[5], r[2], r[3], r[4]))
        end
    end
end end

open(joinpath(DATA, "checks.txt"), "w") do io
    println(io, "# scripts/checks.jl, sections: ", join(SECTIONS, " "))
    print(io, String(take!(LOG)))
end
println("wrote checks.txt")
