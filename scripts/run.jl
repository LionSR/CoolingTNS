# Runs the experiments described by the files in experiments/. Such a file ends with a list of `Run`s.
#
#   julia -p 4 --project=. scripts/run.jl experiments/small.jl         # all runs, on 4 processes
#   julia -p 4 --project=. scripts/run.jl experiments/small.jl 2 3     # only the runs 2 and 3
#   julia --project=. scripts/run.jl experiments/small.jl list         # parameters and results so far
#
# Results go to Results/<experiment>/<id>.csv, where `id` follows from the parameters, and to
# <id>_modes.csv for a free chain. A run whose result exists is not repeated.

using CoolingTNS, CRC32c, Distributed, LinearAlgebra, Printf, Random, Statistics
using CoolingTNS: Method, Trotter       # these names exist elsewhere too

"""
One simulation: `M` independent repetitions of `n` cooling cycles, measured after each `every`-th. With a `Ramp`
as protocol, `n` is the number of cooling cycles before the ramp and only the final state is measured.
`initial` is `:hot` or `:cold`, the product states of highest and lowest transverse-field energy, or
`:mixed`, infinite temperature. Repetition `i` uses the random seed `seed + i`.
"""
Base.@kwdef struct Run
    model::Model
    protocol::Union{Protocol,ModulatedProtocol,Ramp}
    method::Method = Trotter()
    state::Type = Trajectory
    noise::Noise = Noiseless()
    truncation::Truncation = Truncation()
    initial::Symbol = :hot
    n::Int
    every::Int = 1
    M::Int = 1
    seed::Int = 1
end

# ---------------------------------------------------------------------------- simulation

transverse_field(m::Union{Ising,ProjectorIsing}) = m.h
transverse_field(m::RydbergChain) = m.Ω / 2
const INITIAL = Dict(:hot => h -> [1, sign(h)] / √2, :cold => h -> [1, -sign(h)] / √2, :mixed => h -> :mixed)

new_state(::Type{ExactDensity}, m, truncation, rng; initial) = ExactDensity(m; initial)
new_state(::Type{Trajectory}, m, truncation, rng; initial) = Trajectory(m; initial, truncation, rng)
new_state(S::Type, m, truncation, rng; initial) = S(m; initial, truncation)

is_free(::Model) = false
is_free(m::Ising) = iszero(m.hz)

function repetition(run::Run, i)
    BLAS.set_num_threads(1)
    (; model, n) = run
    rng = Xoshiro(run.seed + i)
    state = new_state(run.state, model, run.truncation, rng; initial=INITIAL[run.initial](transverse_field(model)))
    e_k(state) = is_free(model) ? mode_energies(model, state).e : Float64[]
    measure(state) = (; D=bond_dimension(state), e_k=e_k(state))
    r = evolve(run.protocol, run, state, rng, measure)
    return (; r.E, D=getfield.(r.observed, :D), e_k=reduce(hcat, getfield.(r.observed, :e_k)))
end

evolve(protocol, (; model, method, noise, n, every)::Run, state, rng, measure) =
    cool!(state, model, protocol, method, draw_cycles(rng, protocol, n); observe=measure, every, noise)
function evolve(ramp::Ramp, (; model, method, noise, n)::Run, state, rng, measure)
    if ramp.cooling !== nothing
        start = CoolingTNS.path(model, ramp)(0)
        cool!(state, start, ramp.cooling, method, draw_cycles(rng, ramp.cooling, n); every=n, noise)
    end
    ramp!(state, model, ramp, method; noise)
    return (; E=[energy(state, model)], observed=[measure(state)])
end
measured_cycles((; protocol, n, every)::Run) = protocol isa Ramp ? (n:n) : (0:every:n)

function simulate(run::Run, path)
    E_GS = ground_state_energy(run.model)
    repetitions = pmap(i -> repetition(run, i), 1:run.M)
    e = relative_energy.(reduce(hcat, getfield.(repetitions, :E)), E_GS)      # time × repetition
    D = reduce(hcat, getfield.(repetitions, :D))
    e_k = cat(getfield.(repetitions, :e_k)...; dims=3)                        # mode × time × repetition
    cycles = measured_cycles(run)
    is_free(run.model) && write_file(replace(path, ".csv" => "_modes.csv")) do io
        println(io, "n,k,epsilon_k,e_k,stderr")
        ϵ = mode_energies(run.model)
        for (c, n) in enumerate(cycles), (k, ϵ_k) in enumerate(ϵ)
            println(io, join((n, k, ϵ_k, mean(e_k[k, c, :]), stderror(e_k[k, c, :])), ","))
        end
    end
    write_file(path) do io      # last, because it marks the run as done
        foreach(line -> println(io, "# ", line), description(run))
        println(io, "# E_GS=$E_GS commit=", commit(), "\nn,run,e,D")
        foreach(c -> println(io, join((cycles[c[1]], c[2], e[c], D[c]), ",")), CartesianIndices(e))
    end
end

stderror(x) = length(x) > 1 ? std(x) / √length(x) : 0.0
commit() = get(() -> readchomp(`git -C $(@__DIR__) describe --always --dirty`), ENV, "COOLING_COMMIT")
"""Write to a temporary file first, so that an interrupted run leaves no incomplete result."""
write_file(f, path) = (open(f, path * ".part", "w"); mv(path * ".part", path; force=true))

# ---------------------------------------------------------------------------- parameters and results

fields_of(x) = [(string(nameof(typeof(x))), string(f)) => getfield(x, f) for f in fieldnames(typeof(x))]

"""Parameters of a run as `(object, field) => value`, with the fields of the model, protocol, method, noise
and truncation in place of these objects."""
function parameters(run::Run)
    parts = (run.model, run.protocol, run.method, run.noise, run.truncation)
    own = filter(((_, value),) -> !(value in parts), fields_of(run))
    return [reduce(vcat, fields_of.(parts)); own]
end
function description(run::Run)
    p = parameters(run)
    return [name * " " * join(("$field=$(repr(value))" for ((object, field), value) in p if object == name), " ")
            for name in unique(first.(first.(p)))]
end

identifier(run::Run) = string(crc32c(join(description(run), "\n")); base=16, pad=8)

"""Average of `e` over the second half of the cycles, with the standard error over the repetitions."""
function late_average(path)
    rows = [split(line, ",") for line in eachline(path) if isdigit(first(line))]
    n, i, e = (parse.(T, getindex.(rows, c)) for (T, c) in ((Int, 1), (Int, 2), (Float64, 3)))
    averages = [mean(e[(i .== j) .& (n .>= maximum(n) / 2)]) for j in unique(i)]
    return @sprintf("e = %.4f ± %.4f", mean(averages), stderror(averages))
end

short(x) = string(x)
short(Δ::Vector{Float64}) = @sprintf("%.2f…%.2f(%d)", first(Δ), last(Δ), length(Δ))

"""Print the parameters that differ between the runs, and `e` in the second half of finished ones."""
function list(runs, path_of)
    p = parameters.(runs)
    fields = unique(first.(reduce(vcat, p)))
    values = [get(Dict(q), field, "-") for q in p, field in fields]
    varying = [length(unique(column)) > 1 for column in eachcol(values)]
    for (r, run) in enumerate(runs)
        parts = ["$(field[2])=$(short(value))" for (field, value) in zip(fields[varying], values[r, varying]) if value != "-"]
        result = isfile(path_of(run)) ? late_average(path_of(run)) : "not run"
        println(lpad(r, 3), "  ", identifier(run), "  ", rpad(result, 20), "  ", join(parts, " "))
    end
end

function main(file, selection...)
    runs = include(abspath(file))
    folder = mkpath(joinpath("Results", first(splitext(basename(file)))))
    path_of(run) = joinpath(folder, identifier(run) * ".csv")
    allunique(identifier.(runs)) || error("$file lists the same run twice")
    selection == ("list",) && return list(runs, path_of)
    nprocs() > 1 && @everywhere workers() include($(@__FILE__))
    chosen = isempty(selection) ? runs : runs[parse.(Int, collect(selection))]
    for run in chosen
        isfile(path_of(run)) || @time simulate(run, path_of(run))
        println(path_of(run), "  ", late_average(path_of(run)))
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
