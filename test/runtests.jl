using Test
using CoolingTNS

include("test_helpers.jl")

const RUN_FULL_TESTS = full_tests_enabled()

if !RUN_FULL_TESTS
    @info "Skipping slow/stochastic tests (set COOLINGTNS_FULL_TESTS=1 to enable)."
end

@testset "CoolingTNS" begin
    @testset "Fast" begin
        include("test_interleaved_layout.jl")
        include("test_hamiltonians.jl")
        include("test_initial_states.jl")
        include("test_bath_measurements.jl")
        include("test_noise.jl")
        include("test_result_structs.jl")
        include("test_cooling_interface.jl")
        include("test_ed_tn_density_channel.jl")
        include("test_native_gate_cooling.jl")
        include("test_multi_frequency.jl")
    end

    @testset "Correctness" begin
        include("test_correctness.jl")
        include("test_tdvp_convention.jl")
        include("test_trotter_time.jl")
    end

    @testset "Mode Analysis" begin
        include("test_mode_analysis.jl")
        include("test_measure_hk.jl")
        include("test_tn_mode_observables.jl")
    end
end
