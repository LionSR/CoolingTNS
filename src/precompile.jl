# One small cycle of every kind runs when the package is installed, so that its compiled code is
# stored and a simulation starts in seconds.
@setup_workload begin
    truncation = Truncation(cutoff=1e-6, maxdim=4, kraus=4)
    @compile_workload begin
        m = Ising(2)
        protocol = Protocol(:ZZ; g=0.1, t=0.1, Δ=equidistant_frequencies(m, 2))
        cycles = [(Δ_r, 0.1) for Δ_r in protocol.Δ]
        measure(state) = (; D=bond_dimension(state), e_k=mode_energies(m, state).e)
        for method in (Trotter(), TDVP())
            states = (ExactDensity(m), Trajectory(m; initial=[1, -1], truncation), Trajectory(m; truncation),
                      PurifiedDensity(m; truncation), DensityOperator(m))
            foreach(state -> cool!(state, m, protocol, method, cycles; observe=measure), states)
            foreach(state -> cool!(state, m, protocol, method, cycles[1:1]; noise=Depolarizing(0.1)), states)
            steady_state(CoolingMap(m, protocol, method))
        end
        modulated = ModulatedProtocol(exchange(m.h; sites=1:2); g=0.1, f=StepFilter(4.0, 4.0), Δ=2.0, t=0.2, t_R=0.1)
        for method in (Trotter(), Kicked(0.1))
            for state in (ExactDensity(m), Trajectory(m; truncation), DensityOperator(m)), noise in (Noiseless(), Depolarizing(0.1))
                cool!(state, m, modulated, method, draw_cycles(Xoshiro(1), modulated, 1); noise)
            end
            steady_state(CoolingMap(m, modulated, method))
        end
        feedback!(Trajectory(m; truncation), m, modulated, Trotter(), draw_cycles(Xoshiro(2), modulated, 2),
                  (history, rng) -> only(modulated.Δ))
        ground_state_energy(m)
        ground_state_energy(Ising(13))
    end
end
