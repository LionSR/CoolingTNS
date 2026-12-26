# Multi-frequency cooling

This is the protocol the repository exists to simulate. It follows
Molpeceres, Lu, Cirac, Kraus, "Quantum algorithms for cooling: a simple case
study" (arXiv:2503.24330), Sec. "Multi-frequencies".

## Notation

Symbols follow the paper.

| Paper | Meaning | Code |
|---|---|---|
| `N` | number of system sites | `model.N` |
| `g` | system-bath coupling | `Protocol.g` |
| `t` | mean cycle time; `t_m` is the time of cycle `m` | `Protocol.t`, `draw_cycles` |
| `Δ_r`, `r = 1..R` | bath frequencies | `Protocol.Δ` |
| `n` | number of elementary cycles | `length(cycles)` |
| `E_GS` | ground-state energy | `ground_state_energy` |
| `e = abs((E - E_GS)/E_GS)` | relative energy | `relative_energy` |
| `H_S`, `V_SB`, `H_SB` | system Hamiltonian, coupling, `H_S + H_B + V_SB` | `H_S`, `Protocol.V_SB`, `H_SB` |
| `ϵ_k`, `E_k`, `e_k` | mode energy, energy and relative energy of a mode | `mode_energies` |
| `ℰ`, `ρ_ss`, `α` | map of one cycle, its steady state, cooling rate per cycle | `CoolingMap`, `steady_state` |
| `θ` | `J = cos(θ)/2`, `h = sin(θ)/2` | `Ising(N, θ)` |

## Protocol

Each cycle couples a fresh bath to the system, evolves, and resets the bath.

1. Draw the bath frequency at random, independently in every cycle, from
   `Δ_1 … Δ_R`. Do not hold one frequency for many cycles: each block then
   relaxes towards the fixed point of that frequency alone.
2. Draw the cycle time `t_m` uniformly from `[0, 2t]`. The spread removes the
   resonant heating that a fixed time produces.
3. Repeat until the energy is stationary.

`Protocol(:ZZ; g, t, Δ)` does this by default. Run it with
`scripts/run.jl` and a file in `experiments/`. `steady_state(CoolingMap(model, protocol))` gives the
stationary state without sampling, for `N` up to about 5.

## Modulated coupling

`ModulatedProtocol` has the coupling `g f(s) V` for `-t/2 ≤ s ≤ t/2`. A weak cycle acts as a Lindblad jump operator
`K = Σ_ij f̂(λ_i - λ_j + Δ) |i⟩⟨i|A|j⟩⟨j|` with the rate `g²`, where `f̂` is the Fourier transform of `f`. The methods below differ
in `f`, in the coupling operators and in what is random.

| Paper | Protocol there | Here |
|---|---|---|
| 2404.12175 | step-wise protocol: angle `θ`, `T` periods | `f = Constant()`, `V = exchange(h)`, `g = πθ/T`, `Kicked(1)` |
| 2404.12175 | modulated protocol: `f_τ`, filter temperature `β` | `f = StepFilter(π, β)`, `g = πθ`, `Δ = π/2`, `Kicked(1)` |
| 2404.12175 | chain `J`, `g` with XX bonds and Z field | `J = πJ/2`, `h = -πg/2`, axes exchanged |
| 2506.21318 | filter of width `a = √(4h/β)`, bath splitting `h`, coupling `θ` | `f = thermal_filter(β, Δ)`, `Δ = h`, `g = θ` |
| 2506.21318 | half-length `T`, random rest `Exp(λT)` | `t = 2T`, `t_R = λT`, `random_t_R = true` |
| 2308.15676 | one ancilla, step `τ`, integral over `±S_s` | `f = ErfFilter(a, δ_a, b, δ_b)`, `g = √τ`, `t = 2S_s`, `t_R = τ`, `rewind = true` |
| 2508.05703 | Gaussian of width `σ` with `∫f² = 1`, coupling `α`, random `ω` | `f = GaussianFilter(a)`, `a² = 1/(2σ²)`, `g = α(8πσ²)^(1/4)`, `Δ` a list |

A kicked chain rests for whole periods, so its time alone is averaged over the powers of one period.

### Comparison at equal gate errors

`scripts/compare_methods.jl 3 <θ/π>`: exact steady states of `N = 3` with the exchange coupling and no rest. Every spin has the error
`p_2` per round of two-spin gates (two rounds per step for the bonds and two for the coupling) and `p_1 = p_2 / 10` per layer of rotations.
The angle, `t` and the Trotter step are optimised for each entry on one grid for all protocols. "One ancilla" couples to a random site in
every cycle. The best product state with all spins at one angle to the field has `e` = 0.065 (`θ/π = 1/6`), 0.098 (`θ/π = 0.28`), 0.053 (`θ/π = 1/3`).

| `θ/π` | `f` and what is random | `N` ancillas, `p_2` = 3e-4 | 1e-3 | 3e-3 | one ancilla, `p_2` = 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|---|---|---|---|
| 1/6 | constant, one `Δ` | 0.080 | 0.129 | 0.220 | 0.110 | 0.218 | 0.372 |
| 1/6 | constant, random `Δ` | 0.097 | 0.156 | 0.255 | 0.151 | 0.270 | 0.417 |
| 1/6 | constant, random `Δ` and `t` | 0.116 | 0.195 | 0.324 | 0.172 | 0.313 | 0.475 |
| 1/6 | `StepFilter` | 0.072 | 0.124 | 0.226 | 0.135 | 0.234 | 0.372 |
| 1/6 | `GaussianFilter`, one `Δ` | 0.082 | 0.127 | 0.233 | 0.113 | 0.247 | 0.395 |
| 1/6 | `GaussianFilter`, random `Δ` | 0.103 | 0.154 | 0.255 | 0.155 | 0.289 | 0.419 |
| 1/6 | `ErfFilter` | 0.106 | 0.171 | 0.281 | 0.159 | 0.288 | 0.457 |
| 0.28 | constant, one `Δ` | 0.040 | 0.073 | 0.125 | 0.061 | 0.126 | 0.247 |
| 0.28 | constant, random `Δ` | 0.052 | 0.087 | 0.145 | 0.095 | 0.173 | 0.285 |
| 0.28 | constant, random `Δ` and `t` | 0.065 | 0.115 | 0.192 | 0.111 | 0.201 | 0.348 |
| 0.28 | `StepFilter` | 0.036 | 0.067 | 0.123 | 0.066 | 0.125 | 0.237 |
| 0.28 | `GaussianFilter`, one `Δ` | 0.046 | 0.077 | 0.125 | 0.073 | 0.155 | 0.262 |
| 0.28 | `GaussianFilter`, random `Δ` | 0.055 | 0.091 | 0.145 | 0.106 | 0.173 | 0.285 |
| 0.28 | `ErfFilter` | 0.050 | 0.092 | 0.157 | 0.081 | 0.162 | 0.310 |
| 1/3 | constant, one `Δ` | 0.025 | 0.049 | 0.092 | 0.044 | 0.095 | 0.201 |
| 1/3 | constant, random `Δ` | 0.030 | 0.055 | 0.099 | 0.054 | 0.115 | 0.213 |
| 1/3 | constant, random `Δ` and `t` | 0.040 | 0.074 | 0.133 | 0.071 | 0.142 | 0.266 |
| 1/3 | `StepFilter` | 0.022 | 0.045 | 0.090 | 0.043 | 0.091 | 0.177 |
| 1/3 | `GaussianFilter`, one `Δ` | 0.030 | 0.049 | 0.092 | 0.052 | 0.107 | 0.201 |
| 1/3 | `GaussianFilter`, random `Δ` | 0.034 | 0.055 | 0.099 | 0.065 | 0.115 | 0.213 |
| 1/3 | `ErfFilter` | 0.035 | 0.063 | 0.106 | 0.054 | 0.122 | 0.243 |

A constant `f` with one `Δ` is within 11 % of the `StepFilter`, because the best cycles have only a few steps. A random `t` costs: with a fixed `t`
the multi-frequency protocol is 16 to 26 % lower. The best `t` for large `p_2` is often 2, the edge of the grid. The rewound cycle of
arXiv:2308.15676 is 12 % better than `ErfFilter` without rewinding at `θ = π/3`, `p_2 = 3e-4`, and equal or worse elsewhere with `N` ancillas.

The coupling ZZ was compared on the same grid and is no longer used: every protocol was colder with the exchange coupling, the multi-frequency
one by a factor of 1.4 to 3.8.

`experiments/compare_n20.jl` runs the parameters of `N = 3` on `N = 20` (`DensityOperator`, `N` ancillas). `e` for `Dmax` = 32, 64 and 128:

| `θ/π` | `p_2` | multi-frequency, random `t` | one `Δ`, constant `f` | `StepFilter` | product state |
|---|---|---|---|---|---|
| 0.28 | 3e-4 | 0.042, 0.059, 0.070(2) | 0.029, 0.044, 0.048 | 0.041, 0.056, 0.059 | 0.056 |
| 0.28 | 1e-3 | 0.104, 0.126, 0.134(4) | 0.071, 0.084, 0.087 | 0.066, 0.082, 0.086 | 0.056 |
| 1/3 | 3e-4 | 0.035, 0.041, 0.045(2) | 0.027, 0.030, 0.033 | 0.027, 0.029, 0.031 | 0.071 |
| 1/3 | 1e-3 | 0.084, 0.092, 0.094(2) | 0.057, 0.061, 0.061 | 0.055, 0.059, 0.059 | 0.071 |

A small `Dmax` looks too cold. From 64 to 128 `e` still rises by up to 20 % at `θ/π = 0.28`, 6 to 9 % at `θ/π = 1/3`, `p_2 = 3e-4`, and by less than 2 % at `10⁻³`. There `N = 3` is misleading: its product state has `e = 0.098`.

The mixing time `∝ log N` of arXiv:2503.15827 is not a preparation time: it is the Lindblad time, with `3N` jump operators of rate 1 at once,
until a maximally mixed state has overlap 1/2 with the ground state.

## Choosing parameters

The paper works in the regime `(g R t)^2 << 1` (weak coupling, found
numerically to be stricter than necessary) and `(Δ_r t)^2 >> 1` (cooling
condition). For many frequencies the steady-state relative energy of a mode
scales as `1/t`, or `1/t^2` when `(ϵ_M - ϵ_m) t << 1`. In weak coupling `g`
sets the cooling rate, about `(g t)^2` per cycle, and `t` sets the floor.
The paper uses `t = 10-200` and `g = 1e-4-0.1`.

The bath frequencies should cover the band with about one per linewidth `√(3/2)/t`, so `R` follows
`t` and not `N` (arXiv:2606.20551): `R = floor(√(2/3) W t) + 1` for a window of width `W`, which
is `frequencies_per_linewidth(W, t)`.

## First target: transverse-field Ising chain

`H_S = J Σ Z Z + h Σ X` with `J = 1`, `h = -2`, open boundaries. The exact
reference is `E_GS = -Σ_k ϵ_k / 2`.

**Use the `exchange` coupling, and never XX.** The tables of this section are older and use one Pauli coupling. The model conserves `P_x = Π X_i`. `X_i`
commutes with `P_x`, so XX coupling can only create or remove quasiparticles in
pairs. `Z_i` and `Y_i` change `P_x`, so they exchange single quasiparticles with
the bath, as `a† b + h.c.` does in the paper, and `Δ_r = ϵ_{k_r}` is resonant.

Exact density matrix, `N = 4`, `g = 0.1`, `t = 10`, hot product state (`e = 1.36`):

| Coupling | Bath frequencies | `e` at `n = 50` | `e` at `n = 100` |
|---|---|---|---|
| XX | `ϵ_k` | 1.030 | 0.957 |
| XX | `ϵ_k + ϵ_k'` | 0.689 | 0.464 |
| ZZ | `ϵ_k` | 0.005 | 0.005 |
| YY | `ϵ_k` | 0.005 | 0.006 |

MPS trajectories, `N = 10`, `g = 0.3`, `t = 2`, `R = 8`, `Dmax = 48`, one
trajectory each from the hot product state (`e = 1.43`): ZZ reaches `e` of about
0.03 after 20 cycles while the bond dimension falls from 32 to 20. XX is still at
`e = 0.96` after 25 cycles with the bond dimension at 32.

`h = -0.5` (ordered phase) also cools at `N = 4`, to `e = 0.02`, but more slowly.

### Random times, or only random frequencies?

With a fixed time `t` and a grid of `Δ` with spacing up to `2π/t`, the weak-coupling rate `Σ_Δ sin²((Δ-ϵ_k)t/2)/(Δ-ϵ_k)²` does not depend on `ϵ_k`.
With `t_m` uniform in `[0, 2t]` the spacing must be at most `π/t`. Random times are needed for one frequency, or for a coarser grid.

- Gate errors, `N = 3`, parameters optimised: a fixed time gives a 16 to 26 % lower `e` at all three `θ` and all three `p_2`.
- The same at `N = 20`, `Dmax = 128` (`experiments/random_times.jl`), fixed against random: 0.037 and 0.045 (`θ = π/3`, `p_2 = 3·10⁻⁴`), 0.069 and 0.094 (`10⁻³`),
  0.062 and 0.070 (`θ = 0.28π`, `3·10⁻⁴`), 0.101 and 0.134 (`10⁻³`). `θ = 0.28π` still rises with `Dmax`.
- No noise, `N = 4`, `gt = 0.3`, `t = 20`: the same `e` within about 10 %. At `N = 3` the energy relaxes at the same rate, 0.021 per cycle.
  The slowest rate `α` of the map is half as large for the fixed time, because coherences decay at half the rate and random times remove them.

## Errors of the gates

`scripts/error_budget.jl`, exact, `θ = π/3`, one frequency, `gt = 1.5`, `t = 6`, `τ = 1`. For small `p` the steady state is `e = e_0 + χ p`.

| `N` | `e_0` | `χ`, two-spin depolarizing | phase damping | amplitude damping | one-spin depolarizing | bath reset |
|---|---|---|---|---|---|---|
| 2 | 0.0048 | 47 | 63 | 19 | 22 | 2.0 |
| 3 | 0.0088 | 52 | 67 | 22 | 24 | 2.0 |
| 4 | 0.0111 | 55 | 69 | 24 | 25 | 2.0 |
| 10, 20 (MPO, `D = 64`) | 0.012, 0.013 | 55, 56 | | | | |

- `χ` does not depend on `N` and there is no exponential in the depth. An error of all gate angles by 2 % changes `e` by less than 0.001.
- `χ α` is the number of rounds of two-spin gates per cycle up to about 30 %, also for a Floquet target of period `T`. At `N = 3` and `p = 10⁻³`, `e` is
  0.173, 0.093, 0.050 and 0.046 for `T` = 0.25, 0.5, 1 and 1.5.
- Linear extrapolation from `p = 3·10⁻⁴` and `10⁻³` gives 0.0129 at `N = 20`. The noiseless steady state has 0.0128.
- Not included: loss of atoms, crosstalk, heating by the motion. The kicked free chain is integrable, so it says nothing about Floquet heating.

## Interacting chain (second target)

The interacting spin chain shows the same trend. Exact density-matrix runs for
niIsing with `N = 4`, `J = 1`, `hx = -1.05`, `hz = 0.5`, XX coupling, `R = 10`
bath frequencies on a uniform grid from the gap to six times the gap, random schedule,
random times, average over the last quarter of 400-500 cycles:

| `g` | `t` | `e`, started from the `theta` state | `e`, started from the ground state |
|---|---|---|---|
| 0.30 | 1 | 0.215 | 0.213 |
| 0.30 | 2 | 0.129 | 0.129 |
| 0.20 | 5 | 0.051 | 0.050 |
| 0.10 | 10 | 0.017 | 0.016 |
| 0.05 | 20 | 0.008 | 0.006 |

At `t = 10`, raising `g` from 0.10 to 0.30 raises the floor from 0.017 to
0.051. `R = 1`, `3` and `10` agree at this size, so `N = 4` does not test the
benefit of more frequencies. Each row is one random schedule.

ZZ coupling cools faster and lower. Steady state of the averaged cycle (`CoolingMap`), `N = 4`, `J = 1`,
`hz = 0.5`, with one bath frequency per linewidth:

| `h` | bath frequencies | `g` | `t` | `e`, ZZ | `e`, YY | `e`, XX |
|---|---|---|---|---|---|---|
| -2 | 2.17 to 6.40 | 0.1 | 5 | 0.010 | 0.011 | 0.018 |
| -2 | 2.17 to 6.40 | 0.05 | 10 | 0.005 | 0.005 | 0.008 |
| -1.05 | 0.45 to 4.50 | 0.1 | 5 | 0.028 | 0.036 | 0.043 |
| -1.05 | 0.45 to 4.50 | 0.05 | 10 | 0.013 | 0.017 | 0.019 |

The window runs from just below the gap to about `2(|h| + |J|)`. A window that ends 1.1 to 1.2 higher slows
cooling by about a fifth. The gap at `N = 10` is 2.20 for `h = -2` and 0.45 for `h = -1.05`, and still
falls with `N`. See `experiments/n100.jl`.

The large-N runs of June 2026 used `g = 0.3`, `t = 0.5-2`, 3-13 cycles, and a
product state above infinite temperature. They sit at the top of this table and
stopped in the high-entanglement transient, so they say nothing about the
steady state.

## Validation order

Increase `N` only when the previous size passes.

1. ED at `N = 4-6`: `e` falls with `t`, and runs started from the ground
   state and from the `theta` state meet.
2. TN trajectories (MPS) at `N = 10, 20, 40`: ensemble mean and standard error,
   converged in `Dmax` at the steady state. Start from the `theta` state.
3. MPO density matrices are for small-N checks only.
