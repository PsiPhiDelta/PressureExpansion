# Tabulated equations of state, as used by simulation codes, for comparison with
# the constrained derivatives: tensor-product natural cubic splines and central
# finite differences on a uniform (T, μ) grid.
using LinearAlgebra

# ---------------------------------------------------------------------------
"Second derivatives of the natural cubic spline through `y` with spacing `h`."
function spline_m(y, h)
    n = length(y); m = zeros(n)
    n < 3 && return m
    r = [6 * (y[i+1] - 2y[i] + y[i-1]) / h^2 for i in 2:n-1]
    m[2:n-1] = Tridiagonal(ones(n - 3), fill(4.0, n - 2), ones(n - 3)) \ r
    return m
end
"Derivative of order `d` (0 to 3) of the cubic spline (y, m) at `x`, nodes x0 + (i-1)h."
function spline_eval(y, m, x0, h, x, d)
    i = clamp(floor(Int, (x - x0) / h) + 1, 1, length(y) - 1)
    t = x - (x0 + (i - 1) * h)
    a, b = (h - t) / h, t / h
    d == 0 && return a * y[i] + b * y[i+1] + ((a^3 - a) * m[i] + (b^3 - b) * m[i+1]) * h^2 / 6
    d == 1 && return (y[i+1] - y[i]) / h - (3a^2 - 1) / 6 * h * m[i] + (3b^2 - 1) / 6 * h * m[i+1]
    d == 2 && return a * m[i] + b * m[i+1]
    return (m[i+1] - m[i]) / h
end

"Bicubic (tensor-product natural cubic) spline of a table P[i, j] = P(T0 + (i-1)hT, μ0 + (j-1)hμ)."
struct SplineTable
    T0::Float64; hT::Float64; μ0::Float64; hμ::Float64
    P::Matrix{Float64}; Mrow::Matrix{Float64}
end
SplineTable(T0, hT, μ0, hμ, P) = SplineTable(T0, hT, μ0, hμ, P,
                                             permutedims(reduce(hcat, [spline_m(P[i, :], hμ) for i in axes(P, 1)])))
"∂_T^a ∂_μ^b of the spline at (T, μ)."
function (s::SplineTable)(T, μ, a, b)
    v = [spline_eval(view(s.P, i, :), view(s.Mrow, i, :), s.μ0, s.hμ, μ, b) for i in axes(s.P, 1)]
    return spline_eval(v, spline_m(v, s.hT), s.T0, s.hT, T, a)
end
"Pressure derivatives (P, ∇P, ∇²P, ∇³P) of the splined table."
function spline_derivatives(s::SplineTable, T, μ)
    d(a, b) = s(T, μ, a, b)
    P3 = zeros(2, 2, 2)
    for i in 1:2, j in 1:2, k in 1:2
        nT = (i == 1) + (j == 1) + (k == 1)
        P3[i, j, k] = d(nT, 3 - nT)
    end
    return d(0, 0), [d(1, 0), d(0, 1)], [d(2, 0) d(1, 1); d(1, 1) d(0, 2)], P3
end
"Central finite differences (second order) of the table at node (i, j)."
function table_fd_derivatives(P, hT, hμ, i, j)
    f(a, b) = P[i+a, j+b]
    PT = (f(1, 0) - f(-1, 0)) / 2hT;  Pμ = (f(0, 1) - f(0, -1)) / 2hμ
    PTT = (f(1, 0) - 2f(0, 0) + f(-1, 0)) / hT^2;  Pμμ = (f(0, 1) - 2f(0, 0) + f(0, -1)) / hμ^2
    PTμ = (f(1, 1) - f(1, -1) - f(-1, 1) + f(-1, -1)) / (4hT * hμ)
    PTTT = (f(2, 0) - 2f(1, 0) + 2f(-1, 0) - f(-2, 0)) / (2hT^3)
    Pμμμ = (f(0, 2) - 2f(0, 1) + 2f(0, -1) - f(0, -2)) / (2hμ^3)
    PTTμ = ((f(1, 1) - 2f(0, 1) + f(-1, 1)) - (f(1, -1) - 2f(0, -1) + f(-1, -1))) / (2hμ * hT^2)
    PTμμ = ((f(1, 1) - 2f(1, 0) + f(1, -1)) - (f(-1, 1) - 2f(-1, 0) + f(-1, -1))) / (2hT * hμ^2)
    P3 = zeros(2, 2, 2)
    for a in 1:2, b in 1:2, c in 1:2
        nT = (a == 1) + (b == 1) + (c == 1)
        P3[a, b, c] = (PTTT, PTTμ, PTμμ, Pμμμ)[4 - nT]
    end
    return f(0, 0), [PT, Pμ], [PTT PTμ; PTμ Pμμ], P3
end
