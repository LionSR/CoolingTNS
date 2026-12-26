# Reproduces figures of Lloyd et al. and of Lin Lin et al. with the protocols of this package.
#
#   julia --project=. scripts/reproduce.jl <figure> [arguments]      # writes Results/reproduction/<figure>*.csv
#
# Figures: edge, edge_fidelity (arXiv:2404.12175, Fig. 2), bulk <phase> <protocol> <θ> <t_max> <D> (Fig. 3), single_spin (arXiv:2506.21318, Fig. 2),
# single_ancilla [T] (arXiv:2308.15676, Fig. 4), boundary, boundary_gap (arXiv:2503.15827, Fig. 2),
# mixing <N> <D> (Figs. 5 and 6). Their chains have the bonds
# along X and the field along Z, ours the other way round. Every file has the columns curve, x, y.

using CoolingTNS, LinearAlgebra, Random
using CoolingTNS: bath_site, relabel, system_site
using ITensorMPS: dmrg, inner, random_mps
BLAS.set_num_threads(1)

write_curves(name, rows) = open(joinpath(mkpath("Results/reproduction"), "$name.csv"), "w") do io
    println(io, "curve,x,y")
    foreach(row -> println(io, join(row, ",")), rows)
end

# ---------------------------------------------------------------------------- arXiv:2404.12175

# U_S = exp(-iπJ/2 Σ XX) exp(iπg/2 Σ Z), U_B = exp(iπh/2 Σ Z) and U_θ = exp(-iθ f_τ V) with V = π Σ (σ⁺σ⁻ + h.c.).
kicked_chain(phase; N=20) = ((J, g) = phase == "PM" ? (0.1, 0.2) : (0.2, 0.1); Ising(N; J=π * J / 2, h=-π * g / 2))
const PERIOD = Kicked(1.0)
gap(m) = 2abs(abs(m.J) - abs(m.h))         # smallest ϵ_k. The paper calls twice this value Δ.

"""Step-wise protocol (SCP) with reset time `T`: `f_τ = 1/T`."""
stepwise(m, sites, θ, T; h=0.3) = ModulatedProtocol(exchange(m.h; sites); g=π * θ / T, f=Constant(), Δ=π * h, t=T)
"""Modulated protocol (MCP). Its `f_τ` vanishes at `τ = T` for `T/2` even, so the last period is time alone."""
function modulated(m, sites, θ, T, β)
    n = iseven(T) ? T - 1 : T
    return ModulatedProtocol(exchange(m.h; sites); g=π * θ, f=StepFilter(π, β), Δ=π / 2, t=n, t_R=T - n)
end

"""Occupations `n_k` of the quasiparticles, without the edge mode of the ordered phase."""
function occupations(m, Γ, K=majorana_hamiltonian(m, PERIOD))
    (; ϵ, e) = mode_energies(K, Γ)
    return e[ϵ .> gap(m) / 2] ./ 2
end
density(m, Γ) = sum(occupations(m, Γ)) / m.N

function edge()
    rows = []
    θ = 0.02
    for phase in ("PM", "AFM"), (name, protocol, settings) in (("SCP", stepwise, (4,)), ("MCP", modulated, (28, 56 / 3)))
        m = kicked_chain(phase)
        p = protocol(m, [1, m.N], θ, settings...)
        ℰ = GaussianMap(m, p, PERIOD)
        for t in [0; 10 .^ range(-1, log10(300), 60)]
            push!(rows, ("$phase $name", t, density(m, power(ℰ, round(Int, t / θ^2))(zeros(2m.N, 2m.N)))))
        end
    end
    write_curves("edge", rows)
end

function edge_fidelity()
    rows = []
    θ = 0.01
    for phase in ("PM", "AFM"), T in 2:2:120
        m = kicked_chain(phase)
        β = 2T / 3
        2β * gap(m) <= 8.2π || continue
        for (name, p) in ("SCP" => stepwise(m, [1, m.N], θ, T), "MCP" => modulated(m, [1, m.N], θ, T, β))
            Γ = power(GaussianMap(m, p, PERIOD), round(Int, 1e5 / θ^2))(zeros(2m.N, 2m.N))
            push!(rows, ("$phase $name", 2β * gap(m) / π, -sum(log.(1 .- occupations(m, Γ))) / m.N))
        end
    end
    write_curves("edge_fidelity", rows)
end

"""MPO simulation with a bath spin at every site, `n(t)` for `t = νθ²` up to `t_max`."""
function bulk(phase, name, θ, t_max, D; N=20)
    m = kicked_chain(phase; N)
    p = name == "SCP" ? stepwise(m, 1:N, θ, 5) : modulated(m, 1:N, θ, 12, 12)
    every = max(1, round(Int, t_max / θ^2 / 60))
    n = every * 60
    state = DensityOperator(m; truncation=Truncation(cutoff=1e-14, maxdim=D))
    r = cool!(state, m, p, PERIOD, draw_cycles(Xoshiro(1), p, n); every, observe=state -> occupations(m, majorana_covariance(state)))
    curve = "$phase $name $θ D$D"
    write_curves("bulk_" * replace(curve, " " => "_"), [(curve, ν * θ^2, sum(n_k) / N) for (ν, n_k) in zip(0:every:n, r.observed)])
    write_curves("bulk_modes_" * replace(curve, " " => "_"), [(curve, k, n_k) for (k, n_k) in enumerate(last(r.observed))])
end

# ---------------------------------------------------------------------------- arXiv:2506.21318

"""Errors of the steady state of one spin, `H_S = -(g/2) Z` with `g = 1`, for reset times `T`. A cycle lasts `2T`."""
function single_spin()
    m = Ising(1; h=-0.5)
    A = SiteCoupling([(1 / √2, "X", "Z"), (1 / √2, "Y", "Z")], [1])
    function errors(θ, β, T; λ=0.0)
        p = ModulatedProtocol(A; g=θ, f=thermal_filter(β, 1.0), Δ=1.0, t=2T, t_R=λ * T, random_t_R=true)
        ρ = steady_state(CoolingMap(m, p, TDVP(tau=π / 40))).ρ
        plus, minus = [1, 1] / √2, [1, -1] / √2
        return abs(plus' * ρ * plus - 1 / (1 + exp(-β))), abs(plus' * ρ * minus)
    end
    rows = []
    for β in (0.3, 1.0, 2.0), θ² in range(0.02, 0.5, 13)
        pop, coh = errors(√θ², β, 10 / thermal_filter(β, 1.0).a)
        push!(rows, ("a pop $β", θ², pop), ("a coh $β", θ², coh))
    end
    for T in range(1.5π, 3.5π, 61), λ in (0.0, 1.0)
        pop, coh = errors(0.25, 1.0, T; λ)
        push!(rows, ("b pop $λ", T / π, pop), ("b coh $λ", T / π, coh))
    end
    write_curves("single_spin", rows)
end

# ---------------------------------------------------------------------------- arXiv:2308.15676

# The initial state of the published code, `randn(16)` of numpy with the seed 1. Its first spin is the highest bit.
const RANDOM_STATE = [1.62434536, -0.61175641, -0.52817175, -1.07296862, 0.86540763, -2.30153870, 1.74481176, -0.76120690, 0.31903910, -0.24937038, 1.46210794, -2.06014071, -0.32241720, -0.38405435, 1.13376944, -1.09989127]
reversed(state, N) = sum(((state >> (i - 1)) & 1) << (N - i) for i in 1:N)

"""`H = -Σ ZZ - 1.2 Σ X`, `A = Z_1`: energy and overlap with the ground state, continuous and discrete time."""
function single_ancilla(T=80.0)
    N = 4
    m = Ising(N; J=-1.0, h=-1.2)
    F = eigen(Hermitian(Matrix(assemble(H_S(m), N))))
    norm_H, Δ_gap = maximum(abs, F.values), F.values[2] - F.values[1]
    f = ErfFilter(2.5norm_H, 0.5norm_H, Δ_gap, Δ_gap)
    ψ_0 = F.vectors[:, 1]
    start = RANDOM_STATE[[reversed(state, N) + 1 for state in 0:2^N-1]]
    start = normalize(start - ψ_0 * dot(ψ_0, start))          # no overlap with the ground state
    rows = []
    record(name, x, x_H, ρ) = (E = real(tr(F.vectors * Diagonal(F.values) * F.vectors' * ρ)); p_0 = real(ψ_0' * ρ * ψ_0);
        push!(rows, ("E $name", x, E), ("p0 $name", x, p_0), ("p0_H $name", x_H, p_0)))
    for τ in (0.1, 1.0)
        p = ModulatedProtocol(SiteCoupling("Z"; sites=[1]); g=√τ, f, t=10 / Δ_gap, t_R=τ, rewind=true)
        ℰ = CoolingMap(m, p, TDVP(tau=π / (5norm_H)))
        ψ = F.vectors * (cis.(p.t / 2 .* F.values) .* (F.vectors' * start))        # the cycle starts at s = -t/2
        ρ = ψ * ψ'
        for n in 0:round(Int, T / τ)
            n * τ ≈ round(n * τ) && record(τ, n * τ, n * (p.t + τ), ρ)       # the paper counts one direction
            ρ = ℰ(ρ)
        end
    end
    K = jump_operator(m, "Z", 1, f)
    ρ = Matrix{ComplexF64}(start * start')
    for t in 0:T
        record("exact", t, NaN, ρ)
        ρ = lindblad(m, [K], ρ, 1.0)
    end
    push!(rows, ("E_GS", 0, F.values[1]))
    write_curves("single_ancilla_$N", rows)
end

# ---------------------------------------------------------------------------- arXiv:2503.15827

boundary_chain(N) = Ising(N; J=-1.0, h=-1.5)
const BOUNDARY_FILTER = ErfFilter(20.0, 4.0, 1.0, 1.0)

function boundary()
    rows = []
    for N in (10, 20, 30, 40)
        m = boundary_chain(N)
        K, (; X, Y) = majorana_hamiltonian(m), majorana_lindblad(m, BOUNDARY_FILTER)
        Γ_ss = lyap(X, Y)
        E_0 = -sum(mode_energies(m)) / 2
        for t in 0:25:2500
            U = exp(t * X)
            Γ = Γ_ss - U * Γ_ss * U'            # from Γ = 0, the mixed state
            push!(rows, ("$N", t, (sum(K .* Γ) / 2 - E_0) / N))
        end
    end
    write_curves("boundary", rows)
end
function boundary_gap()
    Δ_L(N) = -2maximum(real, eigvals(majorana_lindblad(boundary_chain(N), BOUNDARY_FILTER).X))
    write_curves("boundary_gap", [("inverse gap", N, 1 / Δ_L(N)) for N in round.(Int, 10 .^ range(log10(3), 2, 20))])
end

"""
Fidelity with the ground state for the jump operators of all `X_i`, `Y_i`, `Z_i`, as an MPO. As in the published code the
integral over `s` runs over `±2/Δ_gap` with `b = δ_b = Δ_gap/4`, and the Lindblad time per cycle is `τ`.
"""
function mixing(N, D; τ=0.05, t_max=2.0)
    m = boundary_chain(N)
    f = ErfFilter(12.0, 2.4, 0.25, 0.25)
    # The three couplings of a cycle follow each other, then H_S acts for the time τ.
    p = ModulatedProtocol([SiteCoupling(A; sites=1:N) for A in ("X", "Y", "Z")]; g=√τ, f, t=4.0, t_R=τ / 3, sequential=true, rewind=true)
    state = DensityOperator(m; truncation=Truncation(cutoff=1e-13, maxdim=D))
    bath_field = [OperatorTerm(1.0, bath_site(i) => "X") for i in 1:N]
    H = assemble([relabel.(H_S(m), system_site); bath_field], state.sites)
    ψ_0 = dmrg(H, random_mps(Xoshiro(1), state.sites; linkdims=8); nsweeps=12, maxdim=40, cutoff=1e-11, outputlevel=0)[2]
    n = round(Int, t_max / τ)
    r = cool!(state, m, p, Trotter(tau=0.1), draw_cycles(Xoshiro(1), p, 3n); every=3, observe=state -> real(inner(ψ_0', state.chain, ψ_0)))
    write_curves("mixing_$(N)_D$(D)_$τ", [("$N D$D τ$τ", k * τ, F) for (k, F) in zip(0:n, r.observed)])
end

function main(figure, arguments...)
    number(x) = something(tryparse(Int, x), tryparse(Float64, x), Some(x))
    @time getfield(Main, Symbol(figure))(number.(arguments)...)
end
isempty(ARGS) || main(ARGS...)
