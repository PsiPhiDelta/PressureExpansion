# Figures and LaTeX tables from the CSV files written by generate.jl.
#   julia --project=code code/scripts/make_figures.jl [njl 2sc gaps fdscan mag cmf beta hf tables]
# Figures are drawn at the EPJ C sizes (column 239 pt, page 495 pt) with pt_per_unit = 1,
# so that 8 pt in the script is 8 pt in print.
using CairoMakie, LaTeXStrings, Printf, Statistics

const DATA = joinpath(@__DIR__, "..", "data")
const FIG = joinpath(@__DIR__, "..", "..", "figures")
const TAB = joinpath(@__DIR__, "..", "..", "tables")
mkpath(FIG); mkpath(TAB)

const COLW, PAGEW = 239.0, 495.0

function readcsv(name)
    lines = readlines(joinpath(DATA, name))
    hdr = split(lines[1], ",")
    vals = [parse.(Float64, split(l, ",")) for l in lines[2:end]]
    return Dict(String(h) => [v[i] for v in vals] for (i, h) in enumerate(hdr))
end

# Methods: blue constrained, green naive and its truncations, red finite differences.
# Orange (with a darker shade for its markers) and a second blue for further series,
# an ordinal blue ramp for ordered series, a red ramp for finite differences at several
# storage precisions, and neutral tones for reference lines.
const C = (con = colorant"#0000ff", naive = colorant"#008000", fd = colorant"#ff0000",
           t1 = colorant"#eda100", t2 = colorant"#e87ba4", trunc = colorant"#008000",
           hi = colorant"#ff9500", hidark = colorant"#c46f00", blue2 = colorant"#0c5da5",
           ramp = (colorant"#86b6ef", colorant"#3987e5", colorant"#1c5cab", colorant"#0d366b"),
           fdramp = (colorant"#ff8080", colorant"#e00000", colorant"#800000"),
           ref = colorant"#8f8e8a", ink = colorant"#1f1f1e")

set_theme!(merge(theme_latexfonts(), Theme(
    fontsize = 8,
    Axis = (xgridvisible = false, ygridvisible = false,
            xticksmirrored = true, yticksmirrored = true, xtickalign = 1, ytickalign = 1,
            xminorticksvisible = true, yminorticksvisible = true,
            xminortickalign = 1, yminortickalign = 1,
            xticksize = 3.0, yticksize = 3.0, xminorticksize = 1.6, yminorticksize = 1.6,
            spinewidth = 0.6, xtickwidth = 0.6, ytickwidth = 0.6,
            xminortickwidth = 0.5, yminortickwidth = 0.5,
            xlabelpadding = 1, ylabelpadding = 2, titlesize = 8, titlegap = 3,
            titlefont = :regular),
    Legend = (framevisible = false, labelsize = 7.5, rowgap = 2, colgap = 8,
              patchsize = (14, 6), padding = (2, 2, 0, 0)),
    Lines = (linewidth = 1.15,),
    Scatter = (markersize = 3.6, strokewidth = 0.5, strokecolor = :white),
)))

save_pdf(name, f) = save(joinpath(FIG, name), f; pt_per_unit = 1)
# Drawing order and widths: thick solid reference curves at the back, thinner dashed
# or dotted comparisons in front, and hollow markers on top, so that nothing in
# front hides what lies behind it.
const LW = (ref = 1.6, cmp = 1.0, thin = 0.8)
fdscatter!(ax, x, y; markersize = 4.0, strokecolor = C.fd, color = (:white, 0.0), strokewidth = 0.8) =
    scatter!(ax, x, y; color, strokecolor, strokewidth, markersize)
relerr(a, b) = abs.(a .- b) ./ max.(abs.(b), 1e-300)
every(v, k) = v[1:k:end]
"Panel tag outside the axis, at the top-left corner of a grid position such as f[2, 1, TopLeft()]."
tag!(gp, s) = Label(gp, s; font = :bold, fontsize = 8, padding = (0, 5, 0, 0), halign = :right, valign = :bottom)
"Data coordinate at a relative position `r` along an axis (works for log axes)."
function relcoord(ax, r, dim)
    reset_limits!(ax)
    lim = ax.finallimits[]
    lo, w = lim.origin[dim], lim.widths[dim]
    scale = dim == 1 ? ax.xscale[] : ax.yscale[]
    return scale === log10 ? 10^(log10(lo) + r * (log10(lo + w) - log10(lo))) : lo + r * w
end
function vref!(ax, x; label = nothing, pos = 0.9, side = :right)
    label === nothing || (y = relcoord(ax, pos, 2))
    vlines!(ax, [x]; color = C.ref, linestyle = :dot, linewidth = 0.8)
    label === nothing || text!(ax, x, y; text = label, align = (side == :right ? :left : :right, :center),
                               offset = (side == :right ? 2 : -2, 0), fontsize = 7, color = C.ref)
end
function href!(ax, y; label = nothing, xpos = 0.97)
    label === nothing || (x = relcoord(ax, xpos, 1))
    hlines!(ax, [y]; color = C.ref, linestyle = :dot, linewidth = 0.8)
    label === nothing || text!(ax, x, y; text = label, align = (:right, :bottom), offset = (0, 1),
                               fontsize = 7, color = C.ref)
end

"""
Legend row spanning the top of a figure; items are (label, style, color[, width]).
With `mono = true` the lines and markers are drawn in black, for headers in which the
style alone identifies the curves (the panels keep their colors as an additional cue).
"""
function toplegend!(pos, items; nbanks = 1, mono = false)
    col(c) = mono ? C.ink : c
    elems = [it[2] === :marker ?
             MarkerElement(color = (:white, 0.0), marker = :circle, markersize = 5, strokecolor = col(it[3]), strokewidth = 0.8) :
             it[2] === :band ? PolyElement(color = it[3], strokewidth = 0) :
             LineElement(color = col(it[3]), linestyle = it[2], linewidth = length(it) > 3 ? it[4] : 1.3) for it in items]
    Legend(pos, elems, [it[1] for it in items]; orientation = :horizontal, nbanks,
           tellheight = true, tellwidth = false)
end
const LEG = [("constrained", :solid, C.con, LW.ref), ("naive (fixed internal variables)", :dash, C.naive, LW.cmp),
             ("finite differences", :marker, C.fd)]
"Legend entries for the guide bands of the relative-deviation panels."
const BANDS = [("dev. < 1%", :band, (C.ref, 0.22)), ("dev. < 10%", :band, (C.ref, 0.10))]

"Padded linear range of the finite values in `ys`."
function datarange(ys...; pad = 0.06)
    v = filter(isfinite, vcat(ys...))
    lo, hi = extrema(v)
    w = hi > lo ? hi - lo : abs(hi) + 1
    return (lo - pad * w, hi + pad * w)
end

"Decade range and ticks that enclose the relative deviations `rs` (at most ~5 ticks)."
function decaderange(rs...; floor_ = 1e-12, ceil_ = 1e2, min_decades = 3)
    v = filter(r -> isfinite(r) && r > 0, vcat(rs...))
    isempty(v) && return (1e-8, 1.0), LogTicks(-8:4:0)
    lo = max(floor(Int, log10(quantile(v, 0.01))), round(Int, log10(floor_)))
    hi = min(ceil(Int, log10(maximum(v))) + 0, round(Int, log10(ceil_)))
    hi - lo < min_decades && (lo = hi - min_decades)
    step = max(1, ceil(Int, (hi - lo) / 4))
    # half a decade of headroom keeps the top tick label off the panel above
    return (10.0^lo, 10.0^(hi + 0.5)), LogTicks(hi:-step:lo |> reverse)
end

"""
Main axis on top, relative deviation from the constrained result below; returns both axes.
Data are cropped to `xlims`; the y ranges of both panels follow the data, and relative
deviations are not shown where the constrained value is negligible (|c| < 1e-6 max|c|).
"""
function panel(gl, x, ex; naive = nothing, fd = nothing, extra = (), xlabel = "", ylabel = "",
               title = "", tagtext = "", ylims = nothing, xlims = nothing, fdstride = 4,
               errlims = nothing, errsize = 0.34, devscale = nothing, fdsize = (4.0, 3.4), fdstroke = 0.8)
    xlims === nothing && (xlims = extrema(x))
    k = (x .>= xlims[1]) .& (x .<= xlims[2])
    x, ex = x[k], ex[k]
    naive === nothing || (naive = naive[k])
    fd === nothing || (fd = fd[k])
    extra = [(y[k], col, ls) for (y, col, ls) in extra]
    g = gl[1, 1] = GridLayout()
    ax = Axis(g[1, 1]; ylabel, title, xticklabelsvisible = false)
    lines!(ax, x, ex; color = C.con, linewidth = LW.ref)
    for (y, col, ls) in extra
        lines!(ax, x, y; color = col, linestyle = ls, linewidth = LW.cmp)
    end
    naive === nothing || lines!(ax, x, naive; color = C.naive, linestyle = :dash, linewidth = LW.cmp)
    xf, ff = fd === nothing ? (Float64[], Float64[]) : (every(x, fdstride), every(fd, fdstride))
    fd === nothing || fdscatter!(ax, xf, ff; markersize = fdsize[1], strokewidth = fdstroke)
    xlims!(ax, xlims...)
    ylims!(ax, ylims === nothing ? datarange(ex, naive === nothing ? Float64[] : naive) : ylims)
    isempty(tagtext) || tag!(g[1, 1, TopLeft()], tagtext)
    # deviations relative to the local value, or to a fixed scale `devscale` where the value changes sign
    dev(a, b, keep) = devscale === nothing ? ifelse.(keep, relerr(a, b), NaN) : abs.(a .- b) ./ devscale
    big = abs.(ex) .> 1e-6 * maximum(abs, ex)
    rn = naive === nothing ? Float64[] : dev(naive, ex, big)
    exf = every(ex, fdstride); bigf = abs.(exf) .> 1e-6 * maximum(abs, ex)
    rf = fd === nothing ? Float64[] : dev(ff, exf, bigf)
    (lims, ticks) = errlims === nothing ? decaderange(rn, rf) : (errlims, LogTicks(round(Int, log10(errlims[1])):2:round(Int, log10(errlims[2]))))
    ae = Axis(g[2, 1]; xlabel, ylabel = devscale === nothing ? "rel. dev." : "dev./ampl.", yscale = log10, yticks = ticks,
              yminorticksvisible = false)
    # guides for the eye: deviations below 1 % (darker) and between 1 % and 10 % (lighter)
    for (lo, hi, α, lab) in ((lims[1], 1e-2, 0.22, "1%"), (1e-2, 1e-1, 0.10, "10%"))
        lo_, hi_ = max(lo, lims[1]), min(hi, lims[2])
        lo_ < hi_ || continue
        band!(ae, [xlims[1], xlims[2]], [lo_, lo_], [hi_, hi_]; color = (C.ref, α))
    end
    naive === nothing || lines!(ae, x, clamp.(rn, lims[1] * 1.001, lims[2]); color = C.naive, linestyle = :dash, linewidth = LW.cmp)
    fd === nothing || fdscatter!(ae, xf, clamp.(rf, lims[1] * 1.001, lims[2] * 0.999); markersize = fdsize[2],
                                 strokewidth = fdstroke)
    ylims!(ae, lims...)
    xlims!(ae, xlims...)
    linkxaxes!(ax, ae)
    rowsize!(g, 2, Relative(errsize)); rowgap!(g, 2)
    return ax, ae
end

# ---------------------------------------------------------------------------
function fig_njl()
    a = readcsv("njl_mu_T0.1.csv"); b = readcsv("njl_T_mu0.csv")
    μ = a["mu"]; g(k) = a[k]
    μc = μ[findfirst(g("M") .< 200)]
    f = Figure(size = (PAGEW, 330), figure_padding = (2, 6, 2, 2))
    ax, ae = panel(f[2, 1], μ, g("c02") ./ 1e3; naive = g("c02_naive") ./ 1e3, fd = g("c02_fd") ./ 1e3,
                   xlabel = L"\mu\;[\mathrm{MeV}]", ylabel = L"c_{0,2}\;[10^3\,\mathrm{MeV}^2]",
                   title = L"T=0.1\,\mathrm{MeV}", tagtext = "(a)", xlims = (376, 500), fdstride = 2, fdsize = (2.6, 2.2), fdstroke = 0.6,
                   ylims = (-10, 178))
    vref!(ax, μc; label = "first order", pos = 0.3); vref!(ae, μc)
    ax, ae = panel(f[2, 2], μ, g("c03"); naive = g("c03_naive"), fd = g("c03_fd"),
                   extra = ((g("c03_trunc1"), C.trunc, :dashdot), (g("c03_trunc2"), C.trunc, :dot)),
                   xlabel = L"\mu\;[\mathrm{MeV}]", ylabel = L"c_{0,3}\;[\mathrm{MeV}]",
                   title = L"T=0.1\,\mathrm{MeV}", tagtext = "(b)", xlims = (376, 500), fdstride = 2, fdsize = (2.6, 2.2), fdstroke = 0.6,
                   ylims = (-220, 720))
    ax.yticks = -200:200:600
    vref!(ax, μc); vref!(ae, μc)
    T = b["T"]; h(k) = b[k]
    Tpc = T[argmax(h("c20") .* (100 .< T .< 220))]
    ax, ae = panel(f[3, 1], T, h("c20") ./ 1e6; naive = h("c20_naive") ./ 1e6, fd = h("c20_fd") ./ 1e6,
                   xlabel = L"T\;[\mathrm{MeV}]", ylabel = L"c_{2,0}\;[10^6\,\mathrm{MeV}^2]",
                   title = L"\mu=0", tagtext = "(c)", fdstride = 4, fdsize = (2.6, 2.2), fdstroke = 0.6, xlims = (120, 280))
    vref!(ax, Tpc; label = "crossover", pos = 0.12, side = :left); vref!(ae, Tpc)
    ax, ae = panel(f[3, 2], T, h("c30") ./ 1e3; naive = h("c30_naive") ./ 1e3, fd = h("c30_fd") ./ 1e3,
                   xlabel = L"T\;[\mathrm{MeV}]", ylabel = L"c_{3,0}\;[10^3\,\mathrm{MeV}]",
                   title = L"\mu=0", tagtext = "(d)", fdstride = 4, fdsize = (2.6, 2.2), fdstroke = 0.6, xlims = (120, 280), ylims = (-30, 34))
    vref!(ax, Tpc); vref!(ae, Tpc)
    toplegend!(f[1, :], vcat(LEG[1:2], [(L"\mathrm{truncated\ at\ }H^{-1}", :dashdot, C.trunc),
                                        (L"\mathrm{truncated\ at\ }H^{-2}", :dot, C.trunc)], LEG[3:3], BANDS); nbanks = 2)
    rowgap!(f.layout, 4); colgap!(f.layout, 10)
    save_pdf("fig_njl.pdf", f)
end

# ---------------------------------------------------------------------------
function fig_2sc()
    a = readcsv("twosc_T0.csv"); b = readcsv("twosc_mu400.csv")
    Tc = b["T"][findfirst(abs.(b["Delta"]) .< 1e-6)]
    f = Figure(size = (PAGEW, 190), figure_padding = (2, 6, 2, 2))
    ax, _ = panel(f[2, 1], a["mu"], a["cs2"]; naive = a["cs2_naive"], fd = a["cs2_fd"], fdstride = 8,
                  xlabel = L"\mu\;[\mathrm{MeV}]", ylabel = L"c_s^2", title = L"T=0", tagtext = "(a)",
                  xlims = (320, 600), ylims = (0.328, 0.448))
    href!(ax, 1 / 3; label = "conformal")
    ax, ae = panel(f[2, 2], b["T"], b["cs2"]; naive = b["cs2_naive"], fd = b["cs2_fd"], fdstride = 4,
                   xlabel = L"T\;[\mathrm{MeV}]", ylabel = L"c_s^2", title = L"\mu=400\,\mathrm{MeV}", tagtext = "(b)")
    href!(ax, 1 / 3; label = "conformal", xpos = 0.45)
    vref!(ax, Tc; label = L"T_c", pos = 0.62, side = :left); vref!(ae, Tc)
    ax, ae = panel(f[2, 3], b["T"], b["cV"] ./ b["T"] ./ 1e4; naive = b["cV_naive"] ./ b["T"] ./ 1e4,
                   fd = b["cV_fd"] ./ b["T"] ./ 1e4, fdstride = 4,
                   xlabel = L"T\;[\mathrm{MeV}]", ylabel = L"c_V/T\;[10^4\,\mathrm{MeV}^2]",
                   title = L"\mu=400\,\mathrm{MeV}", tagtext = "(c)")
    vref!(ax, Tc; label = L"T_c", pos = 0.12, side = :left); vref!(ae, Tc)
    toplegend!(f[1, :], vcat(LEG, BANDS))
    rowgap!(f.layout, 4); colgap!(f.layout, 10)
    save_pdf("fig_2sc.pdf", f)
end

# ---------------------------------------------------------------------------
function fig_gaps()
    a = readcsv("gaps_mu.csv"); b = readcsv("gaps_T.csv")
    # the single-field M is wide at the back, the 2SC curves are thin in front, with M solid
    # and Δ dashed in one color
    sty = ((L"M\;\;(\chi=\{M\})", "M_single", C.blue2, :solid, 2.2),
           (L"M\;\;(\chi=\{M,\Delta\})", "M_2sc", C.hi, :solid, 1.1),
           (L"\Delta\;\;(\chi=\{M,\Delta\})", "Delta_2sc", C.hi, :dash, 1.2))
    f = Figure(size = (PAGEW, 150), figure_padding = (2, 6, 2, 2))
    for (k, (d, xkey, xlabel, title)) in enumerate(((a, "mu", L"\mu\;[\mathrm{MeV}]", L"T=0.1\,\mathrm{MeV}\;\;(\chi=\{M\}),\quad T=0\;\;(\chi=\{M,\Delta\})"),
                                                    (b, "T", L"T\;[\mathrm{MeV}]", L"\mu=0\;\;(\chi=\{M\}),\quad \mu=400\,\mathrm{MeV}\;\;(\chi=\{M,\Delta\})")))
        ax = Axis(f[2, k]; xlabel, ylabel = k == 1 ? L"\mathrm{mean\ field}\;[\mathrm{MeV}]" : "", title)
        for (_, key, col, ls, lw) in sty
            lines!(ax, d[xkey], d[key]; color = col, linestyle = ls, linewidth = lw)
        end
        xlims!(ax, extrema(d[xkey])...); ylims!(ax, -10, 420)
        tag!(f[2, k, TopLeft()], ("(a)", "(b)")[k])
    end
    toplegend!(f[1, :], [(lab, ls, col, lw) for (lab, _, col, ls, lw) in sty])
    rowgap!(f.layout, 4); colgap!(f.layout, 12)
    save_pdf("fig_gaps.pdf", f)
end

# ---------------------------------------------------------------------------
function fig_fdscan()
    a = readcsv("fdscan_njl.csv"); b = readcsv("fdscan_2sc.csv")
    # error of the constrained derivatives against the 256-bit reference (generate.jl)
    ref(file, key) = parse(Float64, split(only(filter(l -> startswith(l, key * " "), readlines(joinpath(DATA, file)))), "=")[2])
    refs = (ref("fdscan_njl_reference.txt", "rel_c02"), ref("fdscan_njl_reference.txt", "rel_c03"),
            ref("fdscan_2sc_reference.txt", "rel"))
    digits(e) = isfinite(e) ? clamp(-log10(e), 0.0, 16.0) : 0.0
    f = Figure(size = (PAGEW, 172), figure_padding = (2, 8, 2, 2))
    styles = (("6", C.fdramp[1], :solid, 1.6), ("10", C.fdramp[2], :dash, 1.2), ("16", C.fdramp[3], :dashdot, 1.0))
    ttl = (L"c_{0,2}\;\;(\chi=\{M\},\;T=0.1\,\mathrm{MeV})", L"c_{0,3}\;\;(\chi=\{M\},\;T=0.1\,\mathrm{MeV})",
           L"c_s^2\;\;(\chi=\{M,\Delta\},\;T=0)")
    for (i, key) in enumerate(("c02", "c03", "cs2"))
        d = key == "cs2" ? b : a
        ax = Axis(f[2, i]; xscale = log10, xlabel = L"\mathrm{step}\;h\;[\mathrm{MeV}]",
                  ylabel = i == 1 ? "correct significant digits" : "", title = ttl[i],
                  yticks = 0:4:16, xticks = LogTicks(-4:1:1), xminorticksvisible = false)
        vlines!(ax, [1.0]; color = C.ref, linestyle = :dot, linewidth = 0.8)
        text!(ax, 1.0, 11.0; text = L"h=1\,\mathrm{MeV}", fontsize = 7, color = C.ref, align = (:right, :center), offset = (-2, 0))
        # double-precision resolution and the constrained derivative, which has no step
        hlines!(ax, [-log10(eps(Float64))]; color = C.ref, linestyle = :dot, linewidth = 0.8)
        text!(ax, 1.4e-4, -log10(eps(Float64)); text = "machine precision", fontsize = 6.5, color = C.ref,
              align = (:left, :bottom), offset = (0, 1))
        hlines!(ax, [digits(refs[i])]; color = C.con, linewidth = 1.3)
        text!(ax, 1.4e-4, digits(refs[i]); text = @sprintf("constrained, no step: %.1f", digits(refs[i])), fontsize = 6.5,
              color = C.con, align = (:left, :top), offset = (0, -2))
        for (dig, col, ls, lw) in styles
            lines!(ax, d["h"], digits.(d["$(key)_d$(dig)"]); color = col, linestyle = ls, linewidth = lw)
        end
        ylims!(ax, -0.4, 17.4); xlims!(ax, 1e-4, 10)
        tag!(f[2, i, TopLeft()], ("(a)", "(b)", "(c)")[i])
    end
    toplegend!(f[1, :], [("constrained derivative", :solid, C.con),
                         ("finite differences, pressure stored to 6 digits", :solid, C.fdramp[1]),
                         ("10 digits", :dash, C.fdramp[2]), ("double precision", :dashdot, C.fdramp[3])])
    rowgap!(f.layout, 4); colgap!(f.layout, 10)
    save_pdf("fig_fdscan.pdf", f)
end

# ---------------------------------------------------------------------------
function fig_mag()
    a1 = readcsv("mag_mu0_eB100.csv"); a3 = readcsv("mag_mu0_eB300.csv"); d = readcsv("mag_dHvA.csv")
    f = Figure(size = (PAGEW, 195), figure_padding = (2, 6, 2, 2))
    g = f[2, 1] = GridLayout()
    ax = Axis(g[1, 1]; xlabel = L"T\;[\mathrm{MeV}]", ylabel = L"\mathcal{M}=\partial P/\partial(eB)\;[\mathrm{MeV}^2]",
              title = L"\mu=0")
    href!(ax, 0.0)
    l1 = lines!(ax, a1["T"], a1["magnetization"]; color = C.ramp[2], linewidth = LW.ref)
    l3 = lines!(ax, a3["T"], a3["magnetization"]; color = C.ramp[4], linestyle = :dashdot, linewidth = 1.3)
    fdscatter!(ax, every(a1["T"], 6), every(a1["magnetization_fd"], 6))
    fdscatter!(ax, every(a3["T"], 6), every(a3["magnetization_fd"], 6))
    axislegend(ax, [l1, l3], [L"eB=0.1\,\mathrm{GeV}^2", L"eB=0.3\,\mathrm{GeV}^2"]; position = (0.04, 0.22))
    tag!(g[1, 1, TopLeft()], "(a)")
    panel(f[2, 2], a1["T"], a1["chiB"] .* 1e3; naive = a1["chiB_naive"] .* 1e3, fd = a1["chiB_fd"] .* 1e3,
          fdstride = 5, xlabel = L"T\;[\mathrm{MeV}]", ylabel = L"\chi_{\mathrm{mag}}=\partial^2P/\partial(eB)^2\;[10^{-3}]",
          title = L"\mu=0,\;eB=0.1\,\mathrm{GeV}^2", tagtext = "(b)")
    eB = d["eB"] ./ 1e6
    kc = 0.03 .<= eB .<= 0.2
    amp = (maximum(d["chiB"][kc]) - minimum(d["chiB"][kc])) / 2    # oscillation amplitude: half the range shown
    panel(f[2, 3], eB, d["chiB"]; naive = d["chiB_naive"], fd = d["chiB_fd"], fdstride = 14,
          xlabel = L"eB\;[\mathrm{GeV}^2]", ylabel = L"\chi_{\mathrm{mag}}", title = L"T=5\,\mathrm{MeV},\;\mu=450\,\mathrm{MeV}",
          tagtext = "(c)", xlims = (0.03, 0.2), devscale = amp)
    toplegend!(f[1, :], vcat(LEG, BANDS))
    rowgap!(f.layout, 4); colgap!(f.layout, 10)
    save_pdf("fig_mag.pdf", f)
end

# ---------------------------------------------------------------------------
function fig_cmf(Ts; Tc = 16.5, μpk = 908.16)
    ħc3 = 197.3269804^3
    tname(T) = replace(string(T), "." => "p")
    tlabel(T) = T == Tc ? latexstring("T=$(T)\\,\\mathrm{MeV}\\gtrsim T_c") :
                          latexstring("T=$(round(Int, T))\\,\\mathrm{MeV}")
    others = filter(!=(Tc), Ts)
    # curves differ by color only: the ordinal blue ramp in T, orange for the slice just above T_c.
    # Finite differences are white-filled rings in a slightly darker shade of their curve's color.
    style = Dict{Float64,Any}(Tc => (C.hi, :solid, 2.0))
    dotc = Dict{Float64,Any}(Tc => C.hidark)
    for (k, T) in enumerate(others)
        style[T] = (C.ramp[k], :solid, 1.0)
        dotc[T] = (colorant"#6da7ec", colorant"#2a78d6", colorant"#184f95", colorant"#0a2a52")[k]
    end
    # signed logarithmic axis for the fourth derivative, which changes sign and spans many decades
    slog(lo) = Makie.Symlog10(lo)
    pow(p) = p == 0 ? "1" : "10^{$p}"
    sticks(ps) = (vcat(-reverse(10.0 .^ ps), 0.0, 10.0 .^ ps),
                  vcat([latexstring("-" * pow(p)) for p in reverse(ps)], [L"0"], [latexstring(pow(p)) for p in ps]))
    f = Figure(size = (PAGEW, 190), figure_padding = (2, 6, 2, 2))
    ax1 = Axis(f[2, 1]; xlabel = L"\mu_B\;[\mathrm{MeV}]", ylabel = L"\chi_B=\partial^2P/\partial\mu_B^2\;[\mathrm{fm}^{-3}\,\mathrm{MeV}^{-1}]",
               yscale = log10, yticks = LogTicks(-5:1:0), yminorticksvisible = false)
    ax2 = Axis(f[2, 2]; xlabel = L"\mu_B\;[\mathrm{MeV}]", ylabel = L"\partial^4P/\partial\mu_B^4\;[\mathrm{fm}^{-3}\,\mathrm{MeV}^{-3}]",
               yscale = slog(1e-5), yticks = sticks(-4:2:2), yminorticksvisible = false)
    every2(d) = (abs.(d["muB"] ./ 2.0 .- round.(d["muB"] ./ 2.0)) .< 1e-6) .& (d["muB"] .>= 890) .& (d["muB"] .<= 950)
    for T in vcat([Tc], others)                       # thick endpoint slice at the back
        d = readcsv("cmf_T$(tname(T)).csv")
        col, ls, lw = style[T]
        lines!(ax1, d["muB"], d["chiB"] ./ ħc3; color = col, linestyle = ls, linewidth = lw)
        lines!(ax2, d["muB"], d["c04"] ./ ħc3; color = col, linestyle = ls, linewidth = lw)
    end
    for T in Ts                                       # finite differences on top of all curves, every 2 MeV
        d = readcsv("cmf_T$(tname(T)).csv")
        sel = every2(d) .& isfinite.(d["chiB_fd"])
        if T < Tc                                     # in (a), also where the stencil straddles the first-order transition
            k = argmax(abs.(diff(d["nB"])))           # the jump in n_B lies between grid points k and k + 1
            m = round(Int, 0.5 / (d["muB"][2] - d["muB"][1]))   # the step of 0.5 MeV in grid spacings
            sel[max(1, k - m + 1):min(end, k + m)] .= true
        end
        fdscatter!(ax1, d["muB"][sel], d["chiB_fd"][sel] ./ ħc3; markersize = 3.4, strokecolor = dotc[T], color = :white)
        sel = every2(d) .& isfinite.(d["c04_fd_h1"])
        fdscatter!(ax2, d["muB"][sel], d["c04_fd_h1"][sel] ./ ħc3; markersize = 3.4, strokecolor = dotc[T], color = :white)
    end
    for ax in (ax1, ax2)
        vref!(ax, μpk)
        xlims!(ax, 890, 950)
    end
    ylims!(ax1, 1e-5, 3.0); ylims!(ax2, -1e4, 1e4)
    # insets: the slice just above T_c near its χ_B maximum μpk, finite differences every 0.2 MeV
    d = readcsv("cmf_T$(tname(Tc)).csv")
    μ = d["muB"]
    win = (μ .>= 906.0) .& (μ .<= 910.6)
    on02 = abs.(μ ./ 0.2 .- round.(μ ./ 0.2)) .< 1e-6
    # narrower than the lower inset, so that it clears the stencils straddling the transition at 6 MeV
    ins1 = Axis(f[2, 1]; width = Relative(0.36), height = Relative(0.44), halign = 0.96, valign = 0.94,
                yscale = log10, backgroundcolor = :white, xticks = [907, 909], yticks = LogTicks(-2:0),
                yminorticksvisible = false, xticklabelsize = 6, yticklabelsize = 6)
    lines!(ins1, μ[win], d["chiB"][win] ./ ħc3; color = C.hi, linewidth = 2.0)
    sel = win .& on02 .& isfinite.(d["chiB_fd"])
    fdscatter!(ins1, μ[sel], d["chiB_fd"][sel] ./ ħc3; markersize = 2.6, strokecolor = dotc[Tc], color = :white)
    vref!(ins1, μpk)
    xlims!(ins1, 906, 910.6); ylims!(ins1, 2e-3, 1.0)
    ins2 = Axis(f[2, 2]; width = Relative(0.44), height = Relative(0.42), halign = 0.96, valign = 0.14,
                yscale = slog(1e-3), backgroundcolor = :white, xticks = [907, 909], yticks = sticks([-2, 2]),
                yminorticksvisible = false, xticklabelsize = 6, yticklabelsize = 6)
    lines!(ins2, μ[win], d["c04"][win] ./ ħc3; color = C.hi, linewidth = 2.0)
    sel = win .& on02 .& isfinite.(d["c04_fd_h1"])
    fdscatter!(ins2, μ[sel], d["c04_fd_h1"][sel] ./ ħc3; markersize = 2.6, strokecolor = dotc[Tc], color = :white)
    vref!(ins2, μpk)
    xlims!(ins2, 906, 910.6); ylims!(ins2, -1e4, 1e4)
    for ins in (ins1, ins2)
        translate!(ins.blockscene, 0, 0, 150)
    end
    tag!(f[2, 1, TopLeft()], "(a)"); tag!(f[2, 2, TopLeft()], "(b)")
    toplegend!(f[1, :], vcat([(tlabel(T), style[T][2], style[T][1], style[T][3]) for T in Ts],
                             [("finite differences", :marker, C.ref)]))
    rowgap!(f.layout, 4); colgap!(f.layout, 14)
    save_pdf("fig_cmf.pdf", f)
end

# ---------------------------------------------------------------------------
function fig_beta()
    d = readcsv("beta_neutral.csv"); ons = readcsv("beta_onsets.csv")["nB_n0_neutral"][1]
    f = Figure(size = (COLW, 200), figure_padding = (2, 6, 2, 2))
    # the grid is uniform in μ; finite differences are shown at roughly uniform steps in n_B
    i = unique([argmin(abs.(d["nB_n0"] .- v)) for v in 0.25:0.25:10.5])
    elims = (1e-5, 10.0)
    ax, ae = panel(f[2, 1], d["nB_n0"], d["cs2"]; naive = d["cs2_naive"], xlabel = L"n_B/n_0", ylabel = L"c_s^2",
                   xlims = (0, 10.5), ylims = (0, 0.6), errlims = elims)
    ax.yticks = 0.2:0.2:0.6        # no label at zero, which would touch the top label of the lower panel
    fdscatter!(ax, d["nB_n0"][i], d["cs2_fd"][i])
    fdscatter!(ae, d["nB_n0"][i], clamp.(relerr(d["cs2_fd"][i], d["cs2"][i]), elims[1] * 1.001, elims[2] * 0.999);
               markersize = 3.4)
    vref!(ax, ons; label = L"s", pos = 0.12, side = :right); vref!(ae, ons)
    toplegend!(f[1, 1], vcat(LEG, BANDS); nbanks = 3)
    rowgap!(f.layout, 4)
    save_pdf("fig_beta.pdf", f)
end

# ---------------------------------------------------------------------------
function fig_hf()
    d = readcsv("hf_mu.csv")
    f = Figure(size = (COLW, 150), figure_padding = (2, 6, 2, 2))
    ax = Axis(f[1, 1]; xlabel = L"n\;[\mathrm{fm}^{-3}]", ylabel = L"c_{0,2}/c_{0,2}^{\mathrm{free}}\;\;(\mathrm{same}\;n)")
    lines!(ax, d["n_fm3"], d["c02"] ./ d["c02_free_same_n"]; color = C.con, linewidth = LW.ref, label = "constrained")
    scatter!(ax, every(d["n_fm3"], 4), every(d["c02_fd"] ./ d["c02_free_same_n"], 4); color = (:white, 0.0),
             strokecolor = C.fd, strokewidth = 0.8, markersize = 4.0, label = "finite differences")
    axislegend(ax; position = :rt)
    save_pdf("fig_hf.pdf", f)
end

# ---------------------------------------------------------------------------
# Tables and numbers for the text
# ---------------------------------------------------------------------------
sci(x) = (x == 0 ? "0" : ((m, e) = split(@sprintf("%.1e", x), "e");
          @sprintf("%s\\times10^{%d}", m, parse(Int, e))))

function tables()
    keys_ = readlines(joinpath(DATA, "toy_accuracy_keys.txt"))
    t = readcsv("toy_accuracy.csv")
    row(k) = (i = findfirst(==(k), keys_); (t["max"][i], t["median"][i]))
    open(joinpath(TAB, "toy.tex"), "w") do io
        println(io, "\\begin{tabular}{ccccc}\n\\hline\\noalign{\\smallskip}")
        println(io, "\$|\\alpha|\$ & hard way & easy way & \$\\mathcal{D}^\\alpha\$ & \$2n+1\$ \\\\\n\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}")
        for o in 1:3
            println(io, o, " & \$", sci(row("hard$o")[1]), "\$ & \$", sci(row("easy$o")[1]), "\$ & -- & -- \\\\")
        end
        for o in 4:5
            D = o == 4 ? "\$" * sci(row("Dop4")[1]) * "\$" : "--"
            println(io, o, " & -- & \$", sci(row("easy$o")[1]), "\$ & ", D, " & \$", sci(row("surf$o")[1]), "\$ \\\\")
        end
        println(io, "\\noalign{\\smallskip}\\hline\n\\end{tabular}")
    end
    open(joinpath(TAB, "toy_median.tex"), "w") do io
        m = maximum(vcat([row("$(p)$o")[2] for p in ("hard", "easy") for o in 1:3],
                         [row("$(p)$o")[2] for p in ("easy", "surf") for o in 4:5], [row("Dop4")[2]]))
        print(io, "\$", sci(m), "\$")
    end
    c = readcsv("cost.csv")
    ms(x) = @sprintf("%.2g", 1e3 * x[1])
    open(joinpath(TAB, "cost.tex"), "w") do io
        println(io, "\\begin{tabular}{lr}\n\\hline\\noalign{\\smallskip}\ntask & time [ms] \\\\\n\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}")
        println(io, "gap solution, local solver\$^{\\rm a}\$ & ", ms(c["gap_solve"]), " \\\\")
        println(io, "gap solution, multistart solver\$^{\\rm a}\$ & ", ms(c["gap_global"]), " \\\\")
        println(io, "hard way, orders 1 and 2 & ", ms(c["hard_order2"]), " \\\\")
        println(io, "hard way, orders 1 to 3 & ", ms(c["hard_order3"]), " \\\\")
        println(io, "tangent-plane function, orders 1 to 3 & ", ms(c["tangent_order3"]), " \\\\")
        println(io, "easy way, \$\\nabla^2P\$ & ", ms(c["easy_order2"]), " \\\\")
        println(io, "easy way, \$\\nabla^3P\$ & ", ms(c["easy_order3"]), " \\\\")
        println(io, "finite differences, local solver\$^{\\rm b}\$ & ", ms(c["fd_local"]), " \\\\")
        println(io, "finite differences, multistart solver\$^{\\rm b}\$ & ", ms(c["fd_order2_global"]), " \\\\")
        println(io, "\\noalign{\\smallskip}\\hline\n\\end{tabular}")
    end
    h = readcsv("hf_convergence.csv")
    open(joinpath(TAB, "hf.tex"), "w") do io
        # an empty spacer column separates the two groups, so that their rules do not touch
        println(io, "\\begin{tabular}{rcccc@{}p{0.8em}@{}cccc}\n\\hline\\noalign{\\smallskip}")
        println(io, " & \\multicolumn{4}{c}{constrained derivatives} & & \\multicolumn{3}{c}{wall time [s]} & \\\\")
        println(io, "\\cline{2-5}\\cline{7-9}\\noalign{\\smallskip}")
        println(io, "\$N\$ & \$c_{0,2}\$ [MeV\$^2\$] & \$c_{2,0}\$ [MeV\$^2\$] & \$c_{1,1}\$ [MeV\$^2\$] & \$c_{0,3}\$ [MeV] & & ",
                "\$\\nabla^2P\$ & \$\\nabla^3P\$, tensor & \$\\nabla^3P\$, tangent & \$\\delta_3\$ \\\\\n\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}")
        # eleven significant digits for the derivatives, two for times and deviations
        sig(v) = @sprintf("%.*f", max(0, 10 - floor(Int, log10(abs(v)))), v)
        num(v) = isnan(v) ? "--" : "\$" * sci(v) * "\$"
        for i in eachindex(h["N"])
            println(io, join([@sprintf("%d", h["N"][i]), sig(h["c02"][i]), sig(h["c20"][i]), sig(h["c11"][i]), sig(h["c03"][i]), "",
                              num(h["time_s"][i]), num(h["time3_tensor_s"][i]), num(h["time3_tangent_s"][i]),
                              num(h["relerr3_tangent"][i])], " & "), " \\\\")
        end
        println(io, "\\noalign{\\smallskip}\\hline\n\\end{tabular}")
    end
    ref(name) = Dict(strip(split(l, "=")[1]) => parse(Float64, strip(split(l, "=")[2])) for l in readlines(joinpath(DATA, name)))
    rn = ref("fdscan_njl_reference.txt"); rs = ref("fdscan_2sc_reference.txt")
    a = readcsv("fdscan_njl.csv"); b = readcsv("fdscan_2sc.csv")
    # robust optimum: worst error over three neighbouring steps (a quarter decade),
    # which excludes accidental cancellations between truncation and round-off
    best(v) = minimum(maximum(v[i-1:i+1]) for i in 2:length(v)-1 if all(isfinite, v[i-1:i+1]))
    at(v, hv) = v[argmin(abs.(a["h"] .- hv))]
    open(joinpath(TAB, "numbers.tex"), "w") do io
        p(name, x) = println(io, "\\newcommand{\\$name}{\$", sci(x), "\$}")
        p("NJLrelctwo", rn["rel_c02"]); p("NJLrelcthree", rn["rel_c03"]); p("TwoSCrelcs", rs["rel"])
        p("HFtangenterr", maximum(filter(isfinite, h["relerr3_tangent"])))
        kmax = argmax(h["N"])
        println(io, "\\newcommand{\\HFNlarge}{", @sprintf("%d", h["N"][kmax]), "}")
        println(io, "\\newcommand{\\HFtensorlarge}{", @sprintf("%.0f", h["time3_tensor_s"][kmax] / 60), "\\,min}")
        println(io, "\\newcommand{\\HFtangentlarge}{", @sprintf("%.1f", h["time3_tangent_s"][kmax]), "\\,s}")
        p("toymedian", maximum(vcat([row("$(q)$o")[2] for q in ("hard", "easy") for o in 1:3], [row("Dop4")[2]],
                                    [row("$(q)$o")[2] for q in ("easy", "surf") for o in 4:5])))
        for d in (6, 10, 16)
            w = Dict(6 => "six", 10 => "ten", 16 => "sixteen")[d]
            p("bestctwo$(w)", best(a["c02_d$d"])); p("bestcthree$(w)", best(a["c03_d$d"]))
            p("bestcs$(w)", best(b["cs2_d$d"]))
            p("honectwo$(w)", at(a["c02_d$d"], 1.0)); p("honecthree$(w)", at(a["c03_d$d"], 1.0))
            p("honecs$(w)", at(b["cs2_d$d"], 1.0))
        end
        hi = readcsv("fdscan_njl_higher.csv")
        for d in (6, 16)
            w = Dict(6 => "six", 16 => "sixteen")[d]
            p("bestctwofive$(w)", best(hi["c02_5pt_d$d"])); p("bestctworich$(w)", best(hi["c02_rich_d$d"]))
            p("bestcthreesixpt$(w)", best(hi["c03_6pt_d$d"]))
        end
    end
    println("tables written")
end

what = isempty(ARGS) ? ["njl", "2sc", "gaps", "fdscan", "mag", "cmf", "beta", "hf", "tables"] : ARGS
"njl" in what && fig_njl()
"2sc" in what && fig_2sc()
"gaps" in what && fig_gaps()
"fdscan" in what && fig_fdscan()
"mag" in what && fig_mag()
"cmf" in what && fig_cmf([6.0, 12.0, 16.5, 20.0, 24.0])
"beta" in what && fig_beta()
"hf" in what && fig_hf()
"tables" in what && tables()
