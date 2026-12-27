# CLAUDE.md

Guidance for Claude Code in this repository.

CoolingTNS is a Julia package that simulates cooling of spin chains by a bath that is reset in
every cycle. The target is the multi-frequency protocol with random bath frequencies and random times,
first on the transverse-field Ising chain and then on interacting chains. Read
`docs/multi_frequency_cooling.md` before choosing `g`, `t` or the bath frequencies, and use the notation
of arXiv:2503.24330 (source in `2503.24330/`, table in that document) in code, docs and plots. `n` is
the number of cycles, never an occupation.

## Commands

```bash
julia --project=. test/runtests.jl                    # all tests
julia --project=. test/runtests.jl exact              # one file: exact, fermions, density, trajectories, modulated
julia -p 4 --project=. scripts/run.jl experiments/small.jl       # simulate; skips finished runs
julia --project=. scripts/run.jl experiments/small.jl list       # parameters and results
julia --project=. scripts/ed_cooling_scan.jl ising    # steady state of small systems
```

`src/precompile.jl` stores compiled code at installation, which takes a minute after every change of
`src/`. Run `Pkg.precompile()` once, then the five test files in parallel.

`scripts/reproduce.jl` reproduces figures of the papers behind `ModulatedProtocol`, and `scripts/compare_methods.jl` compares the
protocols at equal noise. `scripts/error_budget.jl` gives the steady state against the
probability of each kind of error, and `scripts/plotting/plot_report.jl` draws the figures of the report.

The default Hamiltonian has `J = 1`, `h = -2` (paramagnetic phase). Cool the Ising chain with the
`exchange` coupling (`σ⁺σ⁻ + h.c.`) in new runs, not with ZZ: at equal gate errors it is colder for every protocol. XX conserves `Π X_i` and has
no unique steady state.

## Structure

`cool!(state, model, protocol, method, cycles)` runs every simulation. Its arguments select the
code by dispatch.

| File | Content |
|---|---|
| `models.jl` | `Ising`, `ProjectorIsing`, `RydbergChain`, `Coupling`; Hamiltonians as lists of `OperatorTerm`, assembled into a matrix, an MPO or gates |
| `protocol.jl` | `Protocol(V_SB; g, t, Δ)`, sets of bath frequencies, random cycles |
| `methods.jl` | `TDVP`, `Trotter`, `NativeCircuit`, `FixedPhases` (native circuit with calibrated gate phases): groups of commuting blocks and the layers of a cycle |
| `noise.jl` | `Depolarizing(κ)` acts all the time, `PulseErrors(p)` after every pulse, `GateErrors(p_1, p_2)` after every layer of rotations and round of two-spin gates (`p_2 = 1 - F_2`); all are channels between the layers. `KrausErrors(; pulse, round, reset)` takes any one-spin channel and an error of the bath reset (exact calculations only) |
| `exact.jl` | `ExactDensity` (ED) |
| `networks.jl` | `Trajectory` (MPS), `PurifiedDensity` (MPDO), `DensityOperator` (MPO) |
| `gates.jl` | Trotter layers and native gates on tensor networks, on plain arrays |
| `fermions.jl` | Majorana covariance from one sweep, `mode_energies` (`ϵ_k`, `E_k`, `e_k`) |
| `cooling.jl` | the cooling loop |
| `ramp.jl` | `Ramp`, `ramp!`: adiabatic preparation, from the ground state or a cooled state |
| `filters.jl` | filters `f(s)` of a time-dependent coupling and their Fourier transforms |
| `modulated.jl` | `ModulatedProtocol`: coupling `g f(s) V`; `Kicked(T)`, a Floquet chain |
| `published.jl` | the protocols of 2503.24330, Lloyd et al. and Lin Lin et al. as functions of the coupling, its angle and `t` |
| `cooling_map.jl` | `CoolingMap`, with or without noise, averaged over all that is random, and its `steady_state`; `jump_operator` and `lindblad` |
| `gaussian.jl` | `GaussianMap`: modulated cooling of the free chain on the covariance, for hundreds of spins |

- A new model needs `H_S`. A new method needs `groups` and `layers`. A new state type
  needs `prepare_bath!`, `attach_bath!`, `prepare`, `evolve!`, `depolarize!`, `reset_bath!`,
  `system_operator`, `expectation` and `bond_dimension`.
- The chain is `[s_1, b_1, s_2, b_2, …]`: system sites `2i-1`, bath sites `2i`. In `ExactDensity`
  the system spins come first and the bath spins after them.
- ED works in dimension `2^(2N)`: `N = 5` is comfortable, `N = 6` needs 0.25 GiB per matrix.
- A `DensityOperator` is truncated in `ρ` itself, with an error of about `√cutoff`. It needs a
  cutoff near `1e-14`. The other two states are fine with `1e-9`.
- A new protocol needs `mean_cycles`, `draw_cycles`, `bath` and `circuits`. A new filter needs `envelope` and `transform`.
- `Protocol` and `ModulatedProtocol` with `f = Constant()` describe the same cycles. The first runs with every method and coupling, also on the
  Rydberg models. Its fields must stay as they are, because they name the finished runs.
- `Trotter` and `NativeCircuit` need terms that fit their gates. Long-range models use `TDVP`.
- ED evolves the groups of `Trotter` and `NativeCircuit` exactly, so it runs the same circuit as
  the tensor networks and can be compared cycle by cycle for the same `cycles`.

## Where things live

Each kind of material has one place. Edit it there, and link to it instead of copying it.

| Material | Place |
|---|---|
| Code, tests, experiments, protocol document | this repository, branch `main` |
| Results of simulations | Dropbox, `Projects - data/202612_CoolingTNS/Results`; `Results` in the working copy is a symbolic link to it and is ignored by git |
| Note on the tensor-network methods | the Overleaf project `CoolingAlgTN`, not `Notes/` |
| Unpublished ideas and proposals | the same Dropbox folder as the results, never this repository, which is public |

On a new computer, link the results with `ln -s "<Dropbox>/Projects - data/202612_CoolingTNS/Results" Results`.

## Performance

- Run trajectories in separate processes (`julia -p`), with one BLAS thread each. Threads share one
  garbage collector: 32 trajectories on 32 threads ran 4.7 times slower than on separate cores.
- `tau = 0.1` shifts the steady-state `e` by about 1 % at `J = 1`, `h = -2`, and `tau = 0.2` by 16 %
  (ED, `N = 4`, `g = 0.1`, `t = 5`).
- Converge `Dmax` before quoting a steady-state `e` or a cooling rate. A small `Dmax` slows the transient, and it
  also makes the steady state look too cold, because it drops the weak excitations: at `h = -1.05`, `hz = 0.5`,
  `g = 0.1`, `t = 5`, `N = 8`, `Dmax = 4` gives `e = 0.015(2)` and `Dmax = 8` gives `0.023(2)`. The exact value at
  `N = 4` is `0.031`.
- A hot start needs a much larger `Dmax` than the steady state. At `N = 100`, `hz = 0.5`, `Dmax = 16` it freezes near
  `e = 1.4` to `2.1`, while `N = 8` cools at the same parameters. Compare hot and cold starts before trusting either.
- Reduce a matrix by QR before an SVD or an eigendecomposition, and check the shape: work on the short side.
  `truncated_split` does both.
- Time one cycle and estimate the total before submitting a sweep. Profile when a run is late.
- For the steady state with the `exchange` coupling use trajectories with `Dmax = 16`, with and without noise. A `DensityOperator` is too cold at small
  `Dmax`: `N = 20`, `θ = π/3`, `gt = 0.5`, `t = 5`, `κ = 1e-3` gives `e` = 0.074, 0.079, 0.081 for `Dmax` = 32, 64, 128, and trajectories give 0.081(2) to 0.082(2)
  from `Dmax = 8` on. During the cooling it is the other way round: the density operator has converged at `Dmax = 32`. `scripts/validate_methods.jl` compares both.
- With ZZ at weak coupling and noise use a `DensityOperator`. There trajectories converge too slowly in `Dmax` and look too cold:
  `N = 20`, `θ = π/3`, `g = 0.025`, `t = 10`, `κ = g²` gives `e` = 0.23, 0.28, 0.33 for `Dmax` = 16, 32, 64, while the
  `DensityOperator` gives 0.43, 0.42, 0.43. A `PurifiedDensity` with a small Kraus dimension looks far too cold: `N = 6`, `θ = π/3`, `κ = 0.3 g²`, `e` after 20
  cycles is 0.14 with 16 Kraus states, 0.33 for the MPO with `Dmax = 64` and 0.34(2) for 200 trajectories.
- An unreasonable time or value has a cause. Find it before blaming the method.
- A new kind of simulation belongs in the workload of `src/precompile.jl`.

## Experiments

A sweep is a file in `experiments/` that ends with a list of `Run`s (`scripts/run.jl`), built from the types of
the package. Do not add command-line options or generate parameter files. The result file is named by a
checksum of all parameters, so a new field in `Run` or in a type it holds makes finished runs run again.

## Code style

- Code reads like the paper it implements. Names in code, options, output columns, plots and docs are
  the symbols of that paper. Look a symbol up in the source before naming a quantity, and never reuse
  one of its symbols for something else. Only quantities the paper does not have get a name of their
  own, in plain words.
- One symbol has one meaning in this repository. The base is arXiv:2503.24330 (`2503.24330/`). When
  another paper names the same quantity differently, keep the base symbol and record the translation
  in the table of `docs/multi_frequency_cooling.md`. What only the other paper has keeps its symbol there.
- Multiple dispatch selects models, methods and states. No if-else blocks or string comparisons
  for that purpose, and no empty wrappers.
- One definition for ED and tensor networks wherever possible. Never add twin files.
- Small functions, plain names, no compatibility layers for old code.
- Julia only.
- Test physics and behaviour: agreement with exact results, limits, convergence. Do not test names,
  fields, types, or the wording of docs and comments.
- Trajectories are random. Compare averages, with their standard error, to exact results.
- Compare numbers with a tolerance and print the difference. Never print a hardcoded conclusion.

## LaTeX notes (`Notes/`)

- Refer to equations with `\ref{eq:label}` or `\cref{eq:label}`, never by number, also in code
  comments.
- Use descriptive labels such as `\label{eq:JW_transformation}`.
