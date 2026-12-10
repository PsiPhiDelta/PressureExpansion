# julia --project=code code/test/runtests.jl
include(joinpath(@__DIR__, "..", "src", "MeanFieldDerivatives.jl"))
using .MeanFieldDerivatives, ForwardDiff, LinearAlgebra, Test
include(joinpath(@__DIR__, "..", "src", "models.jl"))
include(joinpath(@__DIR__, "..", "src", "eostable.jl"))

normerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))

@testset "exactly solvable model" begin
    Φ, Pex = vector_quark_gas(), vector_quark_gas_exact()
    setprecision(BigFloat, 256)
    for x in ([20.0, 300.0], [120.0, 80.0])
        χ̄ = stationary_point(Φ, x, [x[2] / 2])
        xb = BigFloat.(x)
        r2 = ForwardDiff.hessian(Pex, xb)
        r3 = reshape(ForwardDiff.jacobian(y -> ForwardDiff.hessian(Pex, y), xb), 2, 2, 2)
        _, _, P2, P3 = pressure_derivatives(Φ, x, χ̄)
        @test normerr(P2, r2) < 1e-13
        @test normerr(P3, r3) < 1e-13
        P(y) = pressure(Φ, y, χ̄)
        @test normerr(ForwardDiff.hessian(P, x), r2) < 1e-13
        ref22 = ForwardDiff.hessian(y -> ForwardDiff.hessian(Pex, y)[1, 1], xb)[2, 2]
        @test abs(pressure_coefficient(Φ, x, χ̄, (2, 2)) - ref22) / abs(ref22) < 1e-12
    end
end

@testset "hard way = easy way" begin
    cases = [
        (njl_potential(diquarks = false), [0.1, 420.0], [30.0]),
        (njl_potential(), [40.0, 400.0], [15.0, 250.0]),
        (cmf_potential(), [10.0, 930.0], [-54.0, -98.0, 25.0]),
        (magnetized_njl_potential(), [150.0, 0.0, 1.0e5], [340.0]),
    ]
    for (Φ, x, g) in cases
        χ̄ = stationary_point(Φ, x, g)
        _, _, P2 = pressure_derivatives(Φ, x, χ̄; order = 2)
        @test normerr(ForwardDiff.hessian(y -> pressure(Φ, y, χ̄), x), P2) < 1e-12
    end
end

@testset "tangent-plane expansion (third order)" begin
    Φhf, _, solve = hf_functional(N = 32)
    cases = [
        (njl_potential(), [40.0, 400.0], [15.0, 250.0]),
        (cmf_potential(), [10.0, 930.0], [-54.0, -98.0, 25.0]),
        (Φhf, [10.0, 40.0], nothing),
    ]
    for (Φ, x, g) in cases
        χ̄ = g === nothing ? solve(x) : stationary_point(Φ, x, g)
        A, B = pressure_derivatives(Φ, x, χ̄), tangent_plane_derivatives(Φ, x, χ̄)
        @test all(normerr(B[k], A[k]) < 1e-11 for k in 2:4)
    end
end

@testset "2n+1 rule (fourth and fifth order)" begin
    nd(f, k) = k == 0 ? f : t -> ForwardDiff.derivative(nd(f, k - 1), t)
    cases = [
        (njl_potential(), [40.0, 400.0], [15.0, 250.0]),
        (cmf_potential(), [10.0, 930.0], [-54.0, -98.0, 25.0]),
    ]
    for (Φ, x, g) in cases
        χ̄ = stationary_point(Φ, x, g)
        ψ = pressure_surface(Φ, x, χ̄; degree = 2)
        v = normalize(ones(length(x)))
        surface(t) = ψ(t * v)
        nested(t) = pressure(Φ, x + t * v, χ̄)
        @test all(isapprox(nd(surface, k)(0.0), nd(nested, k)(0.0); rtol = 1e-8) for k in 4:5)
    end
end

@testset "finite-difference stencil" begin
    # central differences are exact for a cubic, so all third derivatives agree up to rounding
    calls = Ref(0)
    Pc(y) = (calls[] += 1; y[1]^3 + 2y[1]^2 * y[2] - y[1] * y[2]^2 + 3y[2]^3 + 0.5y[1] * y[2] + y[1])
    x = [0.3, -0.7]
    P1, P2, P3, T3 = fd_derivatives(Pc, x, 0.1)
    @test calls[] == 13                                  # 1 + 4d + 2d(d - 1) points for d = 2
    @test P1 ≈ ForwardDiff.gradient(Pc, x) + 0.1^2 / 6 * [6.0, 18.0] rtol = 1e-12   # truncation h²/6 ∂³P
    @test P2 ≈ ForwardDiff.hessian(Pc, x) rtol = 1e-12
    @test P3 ≈ [6.0, 18.0] rtol = 1e-10
    @test T3 ≈ [6.0 4.0; -2.0 18.0] rtol = 1e-10          # T[a, b] = ∂³P/∂x_a²∂x_b
end

@testset "spline table" begin
    # bicubic spline of a smooth table: second derivatives converge, interpolation is exact at nodes
    Pc(T, μ) = 1.3T^4 + 0.7T^2 * μ^2 + 0.2μ^4
    Ts, μs = 10.0:2.0:100.0, 100.0:2.0:300.0
    s = SplineTable(Ts[1], 2.0, μs[1], 2.0, [Pc(T, μ) for T in Ts, μ in μs])
    @test s(Ts[10], μs[20], 0, 0) ≈ Pc(Ts[10], μs[20]) rtol = 1e-14
    @test s(51.0, 201.0, 0, 2) ≈ 1.4 * 51.0^2 + 2.4 * 201.0^2 rtol = 1e-4
end

@testset "Hurwitz zeta derivative" begin
    @test zeta_prime_m1(1.0) ≈ -0.16542114370045092 atol = 1e-13      # ζ'(-1)
    @test zeta_prime_m1(2.0) ≈ zeta_prime_m1(1.0) atol = 1e-13        # ζ'(-1,2) = ζ'(-1) - 1·ln 1
end

@testset "magnetic field → 0 limit" begin
    Φb, Φ0 = magnetized_njl_potential(), njl_potential(diquarks = false)
    # B² effects are ~1e-7 relative at eB = 100 MeV²
    @test Φb([50.0, 0.0, 100.0], [300.0]) ≈ Φ0([50.0, 0.0], [300.0]) rtol = 1e-6
    @test Φb([20.0, 350.0, 100.0], [30.0]) ≈ Φ0([20.0, 350.0], [30.0]) rtol = 1e-6
end

@testset "explicit two-field formulas (appendix)" begin
    Φ = njl_potential(); x = [40.0, 400.0]
    χ̄ = stationary_point(Φ, x, [15.0, 250.0])
    H = ForwardDiff.hessian(z -> Φ(z[1:2], z[3:4]), vcat(x, χ̄))
    M, Δ = 3, 4
    dH = H[M, M] * H[Δ, Δ] - H[M, Δ]^2
    c(y, w) = -H[y, w] + (H[Δ, Δ] * H[y, M] * H[w, M] - H[M, Δ] * (H[y, M] * H[w, Δ] + H[y, Δ] * H[w, M]) +
                          H[M, M] * H[y, Δ] * H[w, Δ]) / dH
    _, _, P2 = pressure_derivatives(Φ, x, χ̄; order = 2)
    @test normerr([c(1, 1) c(1, 2); c(2, 1) c(2, 2)], P2) < 1e-13
end

@testset "explicit one-field formulas (appendix)" begin
    Φ = njl_potential(diquarks = false); x = [60.0, 250.0]
    χ̄ = stationary_point(Φ, x, [250.0])
    f(z) = Φ(z[1:2], z[3:3])
    z = vcat(x, χ̄)
    d2 = ForwardDiff.hessian(f, z)
    d3 = reshape(ForwardDiff.jacobian(w -> ForwardDiff.hessian(f, w), z), 3, 3, 3)
    T, μ, χ = 1, 2, 3
    H = d2[χ, χ]
    c2(y, w) = -d2[y, w] + d2[y, χ] * d2[w, χ] / H
    c3(y) = -d3[y, y, y] + 3d2[y, χ] * d3[y, y, χ] / H - 3d2[y, χ]^2 * d3[y, χ, χ] / H^2 + d3[χ, χ, χ] * d2[y, χ]^3 / H^3
    c21(T, μ) = -d3[T, T, μ] + (2d3[T, μ, χ] * d2[T, χ] + d2[μ, χ] * d3[T, T, χ]) / H -
                d2[T, χ] * (2d3[T, χ, χ] * d2[μ, χ] + d2[T, χ] * d3[μ, χ, χ]) / H^2 + d3[χ, χ, χ] * d2[T, χ]^2 * d2[μ, χ] / H^3
    _, P1, P2, P3 = pressure_derivatives(Φ, x, χ̄)
    @test normerr(-ForwardDiff.gradient(y -> Φ(y, χ̄), x), P1) < 1e-14
    @test normerr([c2(y, w) for y in (T, μ), w in (T, μ)], P2) < 1e-12
    @test normerr([c3(T), c3(μ), c21(T, μ), c21(μ, T)], [P3[1, 1, 1], P3[2, 2, 2], P3[1, 1, 2], P3[2, 2, 1]]) < 1e-11
end

@testset "process derivatives" begin
    # conformal gas, P homogeneous of degree 4 in (T, μ): c_s² = 1/3
    Pc(x) = 1.3 * x[1]^4 + 0.7 * x[1]^2 * x[2]^2 + 0.2 * x[2]^4
    for x in ([50.0, 300.0], [150.0, 20.0])
        P1, P2 = ForwardDiff.gradient(Pc, x), ForwardDiff.hessian(Pc, x)
        cs2 = sound_speed2(x, P1, P2)
        @test cs2 ≈ 1 / 3 rtol = 1e-12
        # c_s² = (∂P/∂ε) at fixed s/n as a process derivative, with ε = -P + x⋅∇P
        ε(y) = -Pc(y) + dot(y, ForwardDiff.gradient(Pc, y))
        snc(y) = (g = ForwardDiff.gradient(Pc, y); g[1] / g[2])
        @test process_derivative(P1, ForwardDiff.gradient(ε, x), reshape(ForwardDiff.gradient(snc, x), 2, 1)) ≈ cs2 rtol = 1e-12
    end
end

@testset "neutral three-flavor NJL matter" begin
    Φ, masses = njl3_potential()
    x = [500.0]
    χ̄ = stationary_point(Φ, x, [-1.5, -1.1, -38.0, 400.0, -85.0])
    # minimum in the condensates, maximum in μ_V and μ_Q: three positive and two negative eigenvalues
    H = ForwardDiff.hessian(c -> Φ(x, c), χ̄)
    @test count(<(0), eigvals(Symmetric(H))) == 2
    # charge neutrality: Σ_f Q_f n_f = n_e + n_μ is the stationarity condition in μ_Q
    @test abs(ForwardDiff.gradient(c -> Φ(x, c), χ̄)[5]) < 1e-6
    _, P1, P2 = pressure_derivatives(Φ, x, χ̄; order = 2)
    @test normerr(ForwardDiff.hessian(y -> pressure(Φ, y, χ̄), x), P2) < 1e-11
    # the naive susceptibility is 1/(2G_V), since μ enters Φ only through the vector term
    _, n2, _ = naive_derivatives(Φ, x, χ̄)
    par = NJL3Params()
    @test n2[1, 1] ≈ par.Λ^2 / (2 * par.ηV * par.GΛ2) rtol = 1e-12
end

@testset "three-flavor NJL matter: hard way = easy way to third order" begin
    d3(P, x) = reshape(ForwardDiff.jacobian(y -> ForwardDiff.hessian(P, y), x), 1, 1, 1)
    # neutral matter below and above the strange-quark onset (μ ≈ 538 MeV), and symmetric matter
    cases = [
        (true, 500.0, [-3.34, -1.73, -43.9, 409.3, -88.5]),
        (true, 650.0, [-0.96, -0.52, -28.3, 474.1, -59.7]),
        (false, 650.0, [-0.59, -0.59, -40.8, 482.9]),
    ]
    for (neutral, μ, g) in cases
        Φ, _ = njl3_potential(; neutral)
        x = [μ]
        χ̄ = stationary_point(Φ, x, g)
        # maximum in μ_V (and μ_Q), minimum in the condensates after eliminating them
        @test count(<(0), eigvals(Symmetric(ForwardDiff.hessian(c -> Φ(x, c), χ̄)))) == (neutral ? 2 : 1)
        _, _, P2, P3 = pressure_derivatives(Φ, x, χ̄)
        P(y) = pressure(Φ, y, χ̄)
        @test normerr(ForwardDiff.hessian(P, x), P2) < 1e-12
        @test normerr(d3(P, x), P3) < 1e-11
    end
end

@testset "CMF model near the critical endpoint" begin
    # T = 16.5 MeV is 0.1 MeV above the endpoint. At the crossover peak the smallest eigenvalue of H
    # is about 2×10² MeV² (above 10⁴ MeV² away from the endpoint), and round-off is amplified by H⁻¹
    # at second order and by H⁻³ at third order, so the two routes agree to fewer digits.
    Φ = cmf_potential()
    d3(P, x) = reshape(ForwardDiff.jacobian(y -> ForwardDiff.hessian(P, y), x), 2, 2, 2)
    nd(f, k) = k == 0 ? f : t -> ForwardDiff.derivative(nd(f, k - 1), t)
    for (μ, g) in ((908.08, [-82.304, -103.565, 6.329]), (908.16, [-79.700, -102.924, 7.926]))
        x = [16.5, μ]
        χ̄ = stationary_point(Φ, x, g)
        @test minimum(abs, eigvals(Symmetric(ForwardDiff.hessian(c -> Φ(x, c), χ̄)))) < 2e3
        _, _, P2, P3 = pressure_derivatives(Φ, x, χ̄)
        P(y) = pressure(Φ, y, χ̄)
        @test normerr(ForwardDiff.hessian(P, x), P2) < 1e-8
        @test normerr(d3(P, x), P3) < 1e-6
        # fourth order: 2n+1 rule with n = 2 against nested duals through the gap solver
        ψ = pressure_surface(Φ, x, χ̄; degree = 2)
        @test isapprox(nd(t -> ψ([0.0, t]), 4)(0.0), nd(m -> pressure(Φ, [16.5, m], χ̄), 4)(μ); rtol = 1e-6)
    end
end
