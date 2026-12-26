# Style and input shared by the plots of scripts/plotting.

using DelimitedFiles, PythonCall, Statistics

const plt = pyimport("matplotlib.pyplot")
const STYLE = Dict(
    "font.family" => "serif", "font.serif" => pylist(["cmr10"]), "mathtext.fontset" => "cm",
    "axes.formatter.use_mathtext" => true, "font.size" => 9, "axes.labelsize" => 11, "axes.titlesize" => 10,
    "legend.fontsize" => 8, "legend.frameon" => false, "axes.linewidth" => 1.1, "xtick.top" => true, "ytick.right" => true,
    "xtick.direction" => "in", "ytick.direction" => "in", "xtick.minor.visible" => true, "ytick.minor.visible" => true)

"""Header of a result file of scripts/run.jl: the parameters `name=value` of the run."""
header(file) = open(io -> join(Iterators.takewhile(startswith("#"), eachline(io)), " "), replace(file, "_modes.csv" => ".csv"))
parameter(file, name) = parse(Float64, match(Regex(" $name=([^ ]+)"), header(file))[1])
bath_frequencies(file) = parse.(Float64, split(match(r"Δ=\[([^\]]*)\]", header(file))[1], ","))

"""The result files of a folder, without the mode energies."""
result_files(folder) = filter(f -> endswith(f, ".csv") && !endswith(f, "_modes.csv"), readdir(folder; join=true))

"""The cycles of the second half of a run."""
late(n) = n .> maximum(n) / 2

"""Mean `e` of the second half of the cycles of a result file, with the standard error over the repetitions."""
function late_mean(file)
    rows = readdlm(file, ','; comments=true)[2:end, :]
    kept = late(rows[:, 1])
    averages = [mean(Float64.(rows[kept .& (rows[:, 2] .== i), 3])) for i in unique(rows[:, 2])]
    return (; e=mean(averages), e_error=length(averages) > 1 ? std(averages) / √length(averages) : 0.0)
end

"""Logarithmic axis with a few labelled ticks, for less than two decades."""
function log_ticks(ax, axis, ticks, labels)
    set = axis == "x" ? ax.xaxis : ax.yaxis
    set.set_major_locator(plt.matplotlib.ticker.FixedLocator(ticks)); set.set_major_formatter(plt.matplotlib.ticker.FixedFormatter(labels))
    set.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
end

"""Quasimomenta of the open chain, from `ϵ_k = 2√(J² + h² - 2|Jh| cos k)`."""
function quasimomenta(ϵ, file)
    J, h = parameter(file, "J"), parameter(file, "h")
    return acos.(clamp.((J^2 + h^2 .- (ϵ ./ 2) .^ 2) ./ (2abs(J * h)), -1, 1))
end

"""Cycles `n`, mode energies `ϵ_k`, and `e_k` with its standard error (mode × cycle)."""
function read_modes(file)
    table = readdlm(file, ','; skipstart=1)
    N = Int(maximum(table[:, 2]))
    of(column) = reshape(Float64.(table[:, column]), N, :)
    return (; n=unique(Int.(table[:, 1])), ϵ=of(3)[:, 1], e=of(4), error=of(5))
end
