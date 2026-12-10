# Shared helpers for the example scripts.
include(joinpath(@__DIR__, "..", "src", "MeanFieldDerivatives.jl"))
using .MeanFieldDerivatives, ForwardDiff, LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "src", "models.jl"))

const DATA = joinpath(@__DIR__, "..", "data")
mkpath(DATA)

posdef(H) = isposdef(Symmetric(Matrix(H)))
"""Minimum in the scalar fields and maximum in the last (vector) field."""
function saddle_ok(H)
    n = size(H, 1)
    H[n, n] < 0 || return false
    S = H[1:n-1, 1:n-1] - H[1:n-1, n] * H[n, 1:n-1]' / H[n, n]
    return posdef(S)
end

"""
    solve_global(Φ, x, guesses; admissible = posdef)

Stationary points from several starting values; returns the admissible one
with the lowest Ω (the thermodynamically stable phase), or `nothing`.
"""
function solve_global(Φ, x, guesses; admissible = posdef)
    best, Ωbest = nothing, Inf
    for g in guesses
        g === nothing && continue
        χ = try
            stationary_point(Φ, x, g)
        catch
            continue
        end
        all(isfinite, χ) || continue
        admissible(ForwardDiff.hessian(c -> Φ(x, c), χ)) || continue
        Ω = Φ(x, χ)
        Ω < Ωbest && ((best, Ωbest) = (χ, Ω))
    end
    return best
end

"""Pressure relative to `Pref`, with the stable phase selected at every point."""
pressure_fn(Φ, guesses_at; Pref = 0.0, admissible = posdef) =
    y -> -Φ(y, solve_global(Φ, y, guesses_at(y); admissible)) - Pref

"Columns of a CSV file in the data directory, as a Dict of Float64 vectors."
function readcsv_data(name)
    lines = readlines(joinpath(DATA, name))
    hdr = split(lines[1], ",")
    vals = [parse.(Float64, split(l, ",")) for l in lines[2:end]]
    return Dict(String(h) => [v[i] for v in vals] for (i, h) in enumerate(hdr))
end

function writecsv(name, header::Vector{String}, cols...)
    open(joinpath(DATA, name), "w") do io
        println(io, join(header, ","))
        for i in eachindex(cols[1])
            println(io, join((repr(Float64(c[i])) for c in cols), ","))
        end
    end
    println("wrote ", name)
end

"""Third-order tensor of Φ in z = [x; χ] and the derived single-field truncations."""
function tensors(Φ, x, χ̄)
    nx, nχ = length(x), length(χ̄)
    φ = z -> Φ(z[1:nx], z[nx+1:end])
    z = vcat(x, χ̄)
    nz = nx + nχ
    H = ForwardDiff.hessian(φ, z)
    T3 = reshape(ForwardDiff.jacobian(w -> ForwardDiff.hessian(φ, w), z), nz, nz, nz)
    return H, T3
end

"Stationary point with a maximum in the last `k` variables and a minimum in the others after eliminating them."
function saddle_ok(H, k::Int)
    n = size(H, 1); a, b = 1:n-k, n-k+1:n
    C = H[b, b]
    return posdef(-C) && posdef(H[a, a] - H[a, b] * (C \ H[b, a]))
end
"Neutral matter: two directions of maximum (the chemical potentials), minimum in the others."
neutral_ok(H) = saddle_ok(H, 2)

include(joinpath(@__DIR__, "..", "src", "eostable.jl"))
