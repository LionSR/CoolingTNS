# The runs of spectra.jl (R = 9), size.jl and optimum.jl (gt = 0.5) with the exchange coupling instead of ZZ. On resonance both have the
# same rate at the same g.
include("free_chain.jl")
function exchange_chain(N, Δ; g, t, options...)
    V = exchange(Ising(N, THIRD).h; sites=1:N)
    return free_chain(N, THIRD, Δ; g, t, protocol=ModulatedProtocol(V; g, f=Constant(), t, Δ, random_times=true), options...)
end
function weak(N, t; κ=0.0, options...)
    Δ, g = equidistant(THIRD, t), 0.5 / t
    return exchange_chain(N, Δ; g, t, κ, n=enough(g, t, length(Δ)), options...)
end
[[weak(N, t; κ) for (t, κ) in ((20.0, 0.0), (10.0, 0.0), (10.0, 0.1 * 0.05^2)) for N in (10, 20, 40, 100)];
 [weak(20, t; κ) for κ in (1e-5, 1e-4, 1e-3, 1e-2) for t in (2.5, 5.0, 10.0, 20.0, 40.0)];
 exchange_chain(40, resonant(THIRD, 9); g=0.01, t=50.0, n=2000, initial=:hot);
 # truncation: a hot start and larger D without noise, and trajectories with noise
 [weak(20, 10.0; initial, D) for initial in (:hot, :cold) for D in (8, 32)];
 weak(20, 10.0; initial=:hot);
 [weak(20, 10.0; κ=1e-4, state=Trajectory, initial=:mixed, D) for D in (16, 32, 64)];
 [weak(20, 1.25; κ) for κ in (1e-5, 1e-4, 1e-3, 1e-2)];
 # the trajectories at κ = 1e-4 again, with other seeds and eight times as many
 weak(20, 10.0; κ=1e-4, state=Trajectory, initial=:mixed, D=16, M=256, seed=100);
 # from the hottest product state, with the mode energies
 [weak(N, 10.0; initial=:hot, D) for (N, D) in ((40, 16), (100, 16), (100, 32))];
 # the density matrix with larger D against the trajectories at κ = 1e-4, and for the other noise rates
 [weak(20, 10.0; κ=1e-4, D, M=2) for D in (64, 128)];
 [weak(20, 5.0; κ, D=64, M=2) for κ in (1e-4, 1e-3)];
 # with noise the density matrix is too cold at these D, so optimum and sizes again with trajectories
 [weak(20, t; κ, state=Trajectory, initial=:cold, D=κ < 1e-3 ? 16 : 32, M=256, seed=100) for κ in (1e-5, 1e-4, 1e-3) for t in (1.25, 2.5, 5.0, 10.0, 20.0)];
 [weak(N, 10.0; κ=0.1 * 0.05^2, state=Trajectory, initial=:cold, D=16, M=128, seed=100) for N in (10, 20, 40, 100)];
 [weak(N, 10.0; κ=0.1 * 0.05^2, state=Trajectory, initial=:cold, D=32, M=64, seed=100) for N in (40, 100)]]
