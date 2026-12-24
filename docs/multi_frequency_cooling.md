# Multi-frequency cooling

This is the protocol the repository exists to simulate. It follows
Molpeceres, Lu, Cirac, Kraus, "Quantum algorithms for cooling: a simple case
study" (arXiv:2503.24330), Sec. "Multi-frequencies".

## Notation

Symbols follow the paper. The code still uses its older identifiers.

| Paper | Meaning | Code |
|---|---|---|
| `N` | number of system sites | `N` |
| `g` | system-bath coupling | `g` |
| `t` | mean cycle time; `t_m` is the time of cycle `m` | `te`, `te_list` |
| `Δ_r`, `r = 1..R` | bath detunings | `delta_values` |
| `R` | number of detunings | `length(delta_values)` |
| `n` | number of elementary cycles | `steps` |
| `E_GS` | ground-state energy | `e₀` |
| `e = abs((E - E_GS)/E_GS)` | relative energy | |
| `ε_k`, `ε_m`, `ε_M` | mode energy, its minimum and maximum | |

## Protocol

Each cycle couples a fresh bath to the system, evolves, and resets the bath.

1. Draw the detuning at random, independently in every cycle, from
   `Δ_1 … Δ_R`. Do not hold one detuning for many cycles: each block then
   relaxes towards the fixed point of that detuning alone.
2. Draw the cycle time `t_m` uniformly from `[0, 2t]`. The spread removes the
   resonant heating that a fixed time produces.
3. Repeat until the energy is stationary.

Run it with `scripts/multi_freq_cooling.jl`. In code: `MultiFrequencyCouplingParameters(coupling, g, steps, te, deltas;
schedule=:random, randomize_times=true)`, where `te` is `t`. Both options must be passed; the
defaults are `:round_robin` and fixed times.

## Choosing parameters

The paper works in the regime `(g R t)^2 << 1` (weak coupling, found
numerically to be stricter than necessary) and `(Δ_r t)^2 >> 1` (cooling
condition). For many frequencies the steady-state relative energy of a mode
scales as `1/t`, or `1/t^2` when `(ε_M - ε_m) t << 1`. In weak coupling `g`
sets the cooling rate, about `(g t)^2` per cycle, and `t` sets the floor.
The paper uses `t = 10-200` and `g = 1e-4-0.1`.

## First target: transverse-field Ising chain

`H_S = J Σ Z Z + h Σ X` with `J = 1`, `h = -2`, open boundaries. The exact
reference is `E_GS = -Σ_k ε_k / 2`.

**Use ZZ or YY coupling, not XX.** The model conserves `P_x = Π X_i`. `X_i`
commutes with `P_x`, so XX coupling can only create or remove quasiparticles in
pairs. `Z_i` and `Y_i` change `P_x`, so they exchange single quasiparticles with
the bath, as `a† b + h.c.` does in the paper, and `Δ_r = ε_{k_r}` is resonant.

Exact density matrix, `N = 4`, `g = 0.1`, `t = 10`, hot product state (`e = 1.36`):

| Coupling | Detunings | `e` at `n = 50` | `e` at `n = 100` |
|---|---|---|---|
| XX | `ε_k` | 1.030 | 0.957 |
| XX | `ε_k + ε_k'` | 0.689 | 0.464 |
| ZZ | `ε_k` | 0.005 | 0.005 |
| YY | `ε_k` | 0.005 | 0.006 |

MPS trajectories, `N = 10`, `g = 0.3`, `t = 2`, `R = 8`, `Dmax = 48`, one
trajectory each from the hot product state (`e = 1.43`): ZZ reaches `e` of about
0.03 after 20 cycles while the bond dimension falls from 32 to 20. XX is still at
`e = 0.96` after 25 cycles with the bond dimension at 32.

`h = -0.5` (ordered phase) also cools at `N = 4`, to `e = 0.02`, but more slowly.

## Interacting chain (second target)

The interacting spin chain shows the same trend. Exact density-matrix runs for
niIsing with `N = 4`, `J = 1`, `hx = -1.05`, `hz = 0.5`, XX coupling, `R = 10`
detunings on a uniform grid from the gap to six times the gap, random schedule,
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
