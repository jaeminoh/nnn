using CairoMakie, LaTeXStrings, NPZ


lw::Int=3

us = npzread("data/kf/nonlinear.npz")["uu"]
us_nonlinear = npzread("data/kf/nonlinear.npz")["uu_a"]
ts = npzread("data/kf/nonlinear.npz")["tt"]
us_linear = npzread("data/kf/linear.npz")["uu_a"]
us_etkf_100 = npzread("data/kf/etkf_100.npz")["uu_a"]
us_etkf_1000 = npzread("data/kf/etkf_1000.npz")["uu_a"]
cmap=:seaborn_icefire_gradient


with_theme(theme_latexfonts()) do
    f = Figure(size=(1800, 400), fontsize=22)

    # Snapshot
    u = us[end, :, :]
    u_nonlinear = us_nonlinear[end, :, :]
    u_linear = us_linear[end, :, :]
    u_etkf_100 = us_etkf_100[end, :, :]
    u_etkf_1000 = us_etkf_1000[end, :, :]
    xs = LinRange(0, 2π, size(u, 2))

    limits = (minimum(stack([u, u_nonlinear, u_linear, u_etkf_100, u_etkf_1000])), maximum(stack([u, u_nonlinear, u_linear, u_etkf_100, u_etkf_1000])))

    ax = Axis(f[1, 1], title="Ground truth", xlabel=L"x", ylabel=L"y", xticks=(0:π:2π, ["0", L"π", L"2π"]), yticks=(0:π:2π, ["0", L"π", L"2π"]))
    heatmap!(ax, xs, xs, u, colormap=cmap, colorrange=limits)
    poly!(ax, Rect(0.75π, 0.75π, 0.6π, 0.75π), color=:transparent, strokecolor=:yellow, strokewidth=3, overdraw=true)

    ax = Axis(f[1, 2], title="ETKF (100)", xlabel=L"x", xticks=(0:π:2π, ["", L"π", L"2π"]))
    heatmap!(ax, xs, xs, u_etkf_100, colormap=cmap, colorrange=limits)
    hideydecorations!(ax)
    ax = Axis(f[1, 3], title="ETKF (1000)", xlabel=L"x", xticks=(0:π:2π, ["", L"π", L"2π"]))
    heatmap!(ax, xs, xs, u_etkf_1000, colormap=cmap, colorrange=limits)
    hideydecorations!(ax)
    
    ax = Axis(f[1, 4], title="Linear", xlabel=L"x", xticks=(0:π:2π, ["", L"π", L"2π"]))
    heatmap!(ax, xs, xs, u_linear, colormap=cmap, colorrange=limits)
    hideydecorations!(ax)

    ax = Axis(f[1, 5], title="NNN", xlabel=L"x", xticks=(0:π:2π, ["", L"π", L"2π"]))
    heatmap!(ax, xs, xs, u_nonlinear, colormap=cmap, colorrange=limits)
    poly!(ax, Rect(0.75π, 0.75π, 0.6π, 0.75π), color=:transparent, strokecolor=:yellow, strokewidth=3, overdraw=true)
    hideydecorations!(ax)
    

    Colorbar(f[1, 6], colormap=cmap, limits=limits)

    save("data/kolmogorov_snapshot.pdf", f)
end
println("Done! See data/kolmogorov_snapshot.pdf")


with_theme(theme_latexfonts()) do
    f = Figure(size=(800, 400), fontsize=22)

    ax = Axis(f[1, 1], xlabel=L"t", ylabel="NRMSE")
    denominator = dropdims(sum(us.^2, dims=(2, 3)), dims=(2, 3))
    es_nonlinear = dropdims(sum((us_nonlinear .- us).^ 2, dims=(2, 3)), dims=(2,3)) ./ denominator .|> sqrt
    es_linear = dropdims(sum((us_linear .- us).^ 2, dims=(2, 3)), dims=(2,3)) ./ denominator .|> sqrt
    es_etkf_100 = dropdims(sum((us_etkf_100 .- us).^ 2, dims=(2, 3)), dims=(2,3)) ./ denominator .|> sqrt
    es_etkf_1000 = dropdims(sum((us_etkf_1000 .- us).^ 2, dims=(2, 3)), dims=(2,3)) ./ denominator .|> sqrt

    lines!(ax, ts[2:end], es_etkf_100, linewidth=lw, color=:red, linestyle=:dash, label="ETKF (100)")
    lines!(ax, ts[2:end], es_etkf_1000, linewidth=lw, color=:green, linestyle=:dot, label="ETKF (1000)")
    lines!(ax, ts[2:end], es_linear, linewidth=lw, color=:blue, linestyle=:dashdot, label="Linear")
    lines!(ax, ts[2:end], es_nonlinear, linewidth=lw, color=:black, label="NNN")
    Legend(f[1, 2], ax, orientation=:vertical)
    resize_to_layout!(f)
    save("data/kolmogorov_nrmse.pdf", f)
end
println("Done! See data/kolmogorov_nrmse.pdf")
println("t range: $(ts[2]) to $(ts[end])")