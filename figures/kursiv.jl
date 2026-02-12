using CairoMakie, LaTeXStrings, NPZ


lw::Int=3

with_theme(theme_latexfonts()) do
    f = Figure(size=(1200, 400), fontsize=22)

    # solution profile
    data = npzread("data/kursiv/kursiv.npz")
    us = data["sol"][begin:50:5001, :]
    ts = data["tt"][begin:50:5001]
    Nx = size(us, 2)
    xs = LinRange(0, 32 * pi, Nx)

    ax1 = Axis(f[1, 1],
                xlabel = L"$t$",
                ylabel = L"$x$",
                xticks = (3750:1250:5000, ["3750", "5000"]),
                yticks = (0:16π:32π, ["0", L"16π", L"32π"]),
               )
    heatmap!(ax1, ts, xs, us, colormap=:jet)
    Colorbar(f[0, 1], limits=(minimum(us), maximum(us)), colormap=:jet, vertical=false)

    # Comparision: linear vs. nonlinear
    data_nonlinear = npzread("data/kursiv/nonlinear.npz")
    us = data_nonlinear["uu"][begin:50:end, :]
    ts = data_nonlinear["tt"][begin:50:end]
    
    # load analyses
    us_enkf = npzread("data/kursiv/enkf.npz")["uu_a"][begin:50:end, :]
    us_etkf = npzread("data/kursiv/etkf.npz")["uu_a"][begin:50:end, :]
    us_linear = npzread("data/kursiv/linear.npz")["uu_a"][begin:50:end, :]
    us_nnn = data_nonlinear["uu_a"][begin:50:end, :]
    
    ax2 = Axis(f[1, 2],
                xlabel = L"x",
                xticks = (0:16π:32π, ["0", L"16π", L"32π"]),
                ylabel = L"ũ - u",
               )
    lines!(ax2, xs, us_enkf[end, :] .- us[end, :], linewidth=lw, color=:red, linestyle=:dash, label="EnKF (128)")
    lines!(ax2, xs, us_etkf[end, :] .- us[end, :], linewidth=lw, color=:green, linestyle=:dot, label="ETKF (128)")
    lines!(ax2, xs, us_linear[end, :] .- us[end, :], linewidth=lw, color=:blue, linestyle=:dashdot, label="Linear")
    lines!(ax2, xs, us_nnn[end, :] .- us[end, :], linewidth=lw, color=:black, label="NNN")
    Legend(f[0, 2:3], ax2, orientation=:horizontal)

    # error plot
    ax3 = Axis(f[1, 3],
                xlabel = L"t",
                ylabel = "NRMSE",
                xticks = (3750:1250:5000, ["3750", "5000"]),
               )
    denominator = dropdims(sum(us.^2, dims=2), dims=2)
    
    es_enkf = dropdims(sum((us_enkf .- us).^2, dims=2), dims=2) ./ denominator .|> sqrt
    es_etkf = dropdims(sum((us_etkf .- us).^2, dims=2), dims=2) ./ denominator .|> sqrt
    es_linear = dropdims(sum((us_linear .- us).^2, dims=2), dims=2) ./ denominator .|> sqrt
    es_nnn = dropdims(sum((us_nnn .- us).^2, dims=2), dims=2) ./ denominator .|> sqrt
    lines!(ax3, ts[2:end], es_enkf, linewidth=lw, color=:red, linestyle=:dash)
    lines!(ax3, ts[2:end], es_etkf, linewidth=lw, color=:green, linestyle=:dot)
    lines!(ax3, ts[2:end], es_linear, linewidth=lw, color=:blue, linestyle=:dashdot)
    lines!(ax3, ts[2:end], es_nnn, linewidth=lw, color=:black)

    resize_to_layout!(f)

    save("data/kursiv.pdf", f)
    println("Done! See data/kursiv.pdf")
    println("t range: $(ts[2]) to $(ts[end]), $(length(ts)) points.")
end

