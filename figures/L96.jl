using CairoMakie, LaTeXStrings, NPZ


lw::Int=3

with_theme(theme_latexfonts()) do
    f = Figure(size=(1200, 400), fontsize=22)

    # solution profile
    data = npzread("data/l96/L96.npz")
    us = data["sol"]
    ts = data["tt"]
    Nx = size(us, 2)
    xs = 1:Nx

    ax1 = Axis(f[1, 1],
                xlabel = L"$t$",
                ylabel = L"$x$",
                )
    heatmap!(ax1, ts, xs, us, colormap=:jet)
    Colorbar(f[0, 1], limits=(minimum(us), maximum(us)), colormap=:jet, vertical=false)

    # Comparision: linear vs. nonlinear
    data_nonlinear = npzread("data/l96/nonlinear.npz")
    ts = data_nonlinear["tt"] # time points
    us = data_nonlinear["uu"] # reference solution
    
    # load analyses
    us_enkf = npzread("data/l96/enkf.npz")["uu_a"]
    us_etkf = npzread("data/l96/etkf.npz")["uu_a"]
    us_linear = npzread("data/l96/linear.npz")["uu_a"]
    us_nonlinear = data_nonlinear["uu_a"] # NNN

    
    ax2 = Axis(f[1, 2],
                xlabel = L"x",
                ylabel = L"ũ - u",
               )
    lines!(ax2, xs, us_enkf[end, :] .- us[end, :], linewidth=lw, color=:red, linestyle=:dash, label="EnKF (40)")
    lines!(ax2, xs, us_etkf[end, :] .- us[end, :], linewidth=lw, color=:green, linestyle=:dot, label="ETKF (40)")
    lines!(ax2, xs, us_linear[end, :] .- us[end, :], linewidth=lw, color=:blue, linestyle=:dashdot, label="Linear")
    lines!(ax2, xs, us_nonlinear[end, :] .- us[end, :], linewidth=lw, color=:black, label="NNN")
    Legend(f[0, 2:3], ax2, orientation=:horizontal)

    # error plot
    ax3 = Axis(f[1, 3],
                xlabel = L"t",
                ylabel = "NRMSE",
                xticks = (255:60:315, ["255", "315"]),
               )
    denominator = dropdims(sum(us.^2, dims=2), dims=2)
    es_enkf = dropdims(sum((us_enkf .- us).^2, dims=2), dims=2) ./ denominator .|> sqrt
    es_etkf = dropdims(sum((us_etkf .- us).^2, dims=2), dims=2) ./ denominator .|> sqrt
    es_linear = dropdims(sum((us_linear .- us).^2, dims=2), dims=2) ./ denominator .|> sqrt
    es_nonlinear = dropdims(sum((us_nonlinear .- us).^2, dims=2), dims=2) ./ denominator .|> sqrt
    lines!(ax3, ts[2:end], es_enkf, linewidth=lw, color=:red, linestyle=:dash, label="EnKF (40)")
    lines!(ax3, ts[2:end], es_etkf, linewidth=lw, color=:green, linestyle=:dot, label="ETKF (40)")
    lines!(ax3, ts[2:end], es_linear, linewidth=lw, color=:blue, linestyle=:dashdot, label="Linear")
    lines!(ax3, ts[2:end], es_nonlinear, linewidth=lw, color=:black, label="NNN")

    resize_to_layout!(f)

    save("data/L96.pdf", f)
    println("Done! See data/L96.pdf")
end