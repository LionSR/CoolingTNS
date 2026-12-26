"""
Cooling of spin chains by repeatedly coupling them to a bath that is reset in every cycle
(arXiv:2503.24330). See `docs/multi_frequency_cooling.md` for the protocol and `CLAUDE.md`
for the structure of the code.
"""
module CoolingTNS

using ITensorMPS
using ITensors
using KrylovKit: eigsolve, exponentiate
using LinearAlgebra
using Random
using SparseArrays

include("models.jl")       # Hamiltonians and couplings as lists of operator terms
include("protocol.jl")     # bath frequencies Δ_r, random cycle times t_m
include("methods.jl")      # how a cycle is split into layers
include("noise.jl")        # noise channels between the layers
include("exact.jl")        # exact density matrix
include("networks.jl")     # trajectories (MPS), purified (MPDO) and full (MPO) density operators
include("gates.jl")        # Trotter layers and native gates on tensor networks
include("fermions.jl")     # Majorana covariance and mode energies ϵ_k, E_k, e_k
include("cooling.jl")      # the cooling loop
include("ramp.jl")         # adiabatic preparation, for comparison

export Model, Ising, ProjectorIsing, RydbergChain, Coupling, OperatorTerm, H_S, H_SB, assemble
export Protocol, draw_cycles, resonant_frequencies, equidistant_frequencies, frequencies_per_linewidth
export SiteCoupling, exchange
export Noise, Noiseless, Depolarizing, PulseErrors, GateErrors, KrausErrors
export Method, TDVP, Trotter, NativeCircuit, FixedPhases
export ExactDensity, Trajectory, PurifiedDensity, DensityOperator, Truncation
export cool!, Ramp, ramp!, energy, ground_state_energy, relative_energy, bond_dimension
export majorana_covariance, mode_energies
export majorana_hamiltonian


end
