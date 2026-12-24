# Run history

Inventory of the simulations whose data and logs were removed on 2026-12-24. It
records which parameters were run and which observables were stored. It was compiled
from file names, HDF5/JLD2 dataset names and the saving scripts, so it is not a
record of validated results. The tensor-network runs from 2024 predate the fixes of
February 2026 (non-adjacent Trotter gates, bath operator, TDVP step) and should not
be quoted.

Notation: `t` is the cycle time (`te` in file names), `n` the number of cycles
(`steps`), `R` the number of detunings, `D` the maximum bond dimension, `p` the noise
strength, and `e = |(E - E_GS)/E_GS|`. "TFIM" is `J ZZ + h X`. "niIsing" is
`J ZZ + hx X + hz Z` with `J=1, hx=-1.05, hz=0.5` unless stated. "N = 10..100" means
steps of 10. The bath has one spin per system spin unless stated.

## Multi-frequency cooling, N = 64 (June 2026)

MPS trajectories with TDVP, XX coupling, TDVP step 0.2, one trajectory per `R`,
fixed cycle times. Runs were set to stop when the bond dimension reached `D`, and none
completed the requested number of cycles. The table gives the last recorded cycle.

niIsing, open boundaries, product start (`e = 2.12`), descending schedule:

| g | t | D | R | last cycle | e at that cycle |
|---|---|---|---|---|---|
| 0.05 | 1 | 64 | 1, 2, 5, 10 | 5 | 2.12 for every R |
| 0.1 | 1 | 64 | 10 | 5 | 2.01 |
| 0.2 | 1 | 64 | 1, 2, 5 | 5, 4, 5 | 2.05, 2.02, 2.01 |
| 0.2 | 1 | 64, 128 | 10 | 4, 5 | 1.85, 1.83 |
| 0.3 | 1 | 192 | 1, 2, 5 | 6 | 2.05, 1.64, 1.68 |
| 0.3 | 1 | 256 | 1, 2, 5 | 7, 6, 6 | 2.03, 1.64, 1.68 |
| 0.3 | 1 | 192, 256, 320 | 10 | 6, 6, 7 | 1.57, 1.57, 1.56 |
| 0.3 | 0.5 | 128 | 1, 2, 5, 10 | 10 | 1.85, 1.81, 1.74, 1.76 |
| 0.3 | 0.5 | 192, 256, 320 | 10 | 11, 12, 13 | 1.76 for every D |

TFIM, periodic boundaries, with mode observables:

| g | t | D | start | R | last cycle | e at that cycle |
|---|---|---|---|---|---|---|
| see note | 0.5 | 16 | product | 1, 2, 5, 10 | 3 | 1.72, 1.72, 1.78, 1.65 |
| see note | 0.5 | 16 | theta = 0 | 1, 2, 5, 10 | 2 | 0.37, 0.33, 0.34, 0.33 |
| 0.3 | 0.5 | 80 | theta = 0 | 1, 2, 5, 10 | 4 | 0.26, 0.21, 0.23, 0.26 |
| 0.3 | 2 | 80 | theta = 0 | 1, 2, 5, 10 | 2 | 0.22, 0.17, 0.21, 0.20 |

The `D = 16` probes did not log `g`. The one TFIM file whose header was read (last
row) has `h = -1.05` and a round-robin schedule.

Observables: energy per trajectory, mean and standard error, `e`, ground-state overlap,
purity, system and evolved bond dimensions (maximum and mean), detuning and time lists,
seeds and stop reasons. The TFIM runs also stored `h_k`, `n_k` and `e_k`.

## Small TFIM checks and scaling study (February 2026)

- TFIM `J=1, h=-2`, XX coupling (one ZZ run), single detuning, `g = 0.1, 0.2, 0.3`,
  `t = 0.2, 0.5, 1, 2`, `n = 3..20`, `D = 10..50`. Backends: ED and TN, density matrix
  and trajectories, continuous and Trotter with step 0.1.
  Observables: energy after each cycle, ground-state overlap, bath magnetization,
  purity (density matrix), bond dimensions (MPS).
- Scaling study: TFIM, XX, `N = 4, 8, 16, 32, 64`, `g=1, t=1.5`, Trotter step 0.1,
  `D=50`, `n=30`, 3 trajectories. Observables: energy, energy density, run time.
- Figures only: cross-backend, method-consistency, Trotter-convergence and invariant
  checks.

## niIsing tensor-network runs (2024)

XX coupling, `g=0.3, t=2`, single detuning. Trotter step 0.1 for MPO and Trotter MPS.
Observables: energy after each cycle, final energy density, ground-state overlap, and
bond dimensions for MPS. These parameters also describe the job logs.

| Date | Method | N | D | n | p | Data files |
|---|---|---|---|---|---|---|
| Apr | MPS | 10..100 | 20 | 50, 200, 500 | 0, 0.001 | 42 |
| Apr | MPO | 10..100 | not in name | 50, 200 | 0, 0.001 | 12 |
| Apr | MPS | 10..100 | 20 (some 30) | 500 (some 50) | 0 to 0.01 in steps of 0.001 | 112 |
| Apr | MPO | 10..100 | not in name | 500 | 0 to 0.01 in steps of 0.001 | 110 |
| Jul | MPS | 10..100 | 20 to 100 | 1000 (some 100, 500) | 0 to 0.01 | 299 |
| Jul | MPO | 10..50 | 20 to 80 | 1000 (some 100) | 0 to 0.01 | 92 |
| Oct | MPO | 10..70 | 20, 40 | 1000 (some 100) | 0 to 0.01 | 85 |
| Oct | Trotter MPS | 10 | 20 to 80 | 1000 (some 10, 100) | 0 to 0.01 | 46 |

Not every combination in a row has a data file. The October jobs were submitted for
`N = 10..100` and `D = 20, 40, 60, 80` with all three methods, but only the files above
were found.

Optimisation of `g` and `t` per system size, niIsing, `D=20`:

- Bayesian (5, 10 or 20 trials) and grid (10 trials), `N = 10..100`, `n=200`; two random
  searches at `N = 10, 20`, `n=50`. Stored: best parameters, final energy density and
  ground-state overlap.
- July 2024 jobs for `N = 10..100`, `n=200`, MPS (`D = 20..80`) and MPO, `p = 0..0.01`:
  only logs remained and no result file was found.

## Older `Cooling` repository

The code and its history remain in the private GitHub repository `Cooling`. The data
below were local.

**MPO density matrix (mostly 2022 and 2023), Trotter step 0.1, N = 10..100**

| Model | g | t | n | p | Files |
|---|---|---|---|---|---|
| TFIM, `J=1, h=2` | 0.1 to 0.3 | 1, 2 (one set 0.1) | 5 to 2000, mostly 500 | 0 | 162 |
| TFIM, `J=1, h=2` | 0.1 to 0.3 | 1, 2 | 10, 50, 500 | 0.001 to 0.01 | 862 |
| niIsing | 0.05 to 0.25 | 1, 2 | 5 to 500 | 0 | 53 |
| niIsing | 0.05 to 0.2 | 2 | 500 | 0.001 to 0.01 | 200 |
| niIsing, `hx=hz=1` | 0.3 | 1 | 50, 400 | 0 | 11 |

Observables: energy after each cycle, initial and final energy, ground-state overlap,
overlaps with the lowest eigenstates (`ES0` to `ES3`), system and bath gaps. The
coupling was not stored. File counts include duplicates between two data folders.

**Free fermions (Gaussian states).** Data and code are still in `CoolingGaussian`.

- Cooling, TFIM `J=1, h=2`, `g=0.3, t=2`, `n = 1000, 2000`, 5 to 200 bath spins:
  108 noiseless files (`N = 10..200`) and 2254 noisy files (`N = 20..200` in steps of
  20, `p = 0.0001..0.01`). Observables: energy and entropy (`Eβs`, `Sβs`), eigenstate
  and ground-state overlaps, ancilla populations, gaps. Coupling not stored.
- Quantum annealing, TFIM `h = 0.5, 1, 2`, `N = 10..140`, total time 1 to 200, and
  noisy annealing at `h = 1`, `N = 10..100`, `p = 0.0002..0.005`. Observables along the
  sweep: energy, instantaneous ground-state energy, overlap, gaps.

**MATLAB exact diagonalization.** niIsing with XX coupling, plus some TFIM runs at
`N = 6` (`hx = 1, -1.05, 2.05, -2.05`, `hz = 0`). Up to 10000 cycles, mostly 480 to 800.
The `.mat` files are still in the GitHub repository.

- Density matrix, noiseless: `N = 6`. Noisy: `N = 6, 8, 9, 10, 12`.
- Density matrix, several cooling schemes: `N = 3..12`.
- Trajectories, noiseless: `N = 3..18`. Noisy: `N = 6, 8, 10, 12, 14`.
- Observables: energy, ground-state overlap, purity (density matrix), eigenstate
  populations, ancilla `Z`, with errors for trajectories.
- Annealing at `N = 10`: energy, ground-state overlap and gaps.

**Variational circuits (VQE).** TFIM `N = 30, 50` and niIsing `N = 10..100`, depth 1
to 8, mostly `p = 0.01`. Stored: energy, DMRG energy, loss per iteration.
