# Full cooling at N = 100 and its convergence in Dmax. The hot start is the product state of highest field energy, the
# mixed start infinite temperature. Once converged, the hot, mixed and cold starts end at the same e.
# One trajectory of 350 cycles takes about 1, 4 and 17 hours for Dmax = 32, 64, 128 on one core.
# window: as in n100.jl.
free, paramagnetic, near_critical = (h=-2.0, hz=0.0, window=(1.6, 6.4)), (h=-2.0, hz=0.5, window=(1.8, 6.4)), (h=-1.05, hz=0.5, window=(0.3, 4.5))

function cooling((; h, hz, window), D, initial; N=100, t=5.0)
    protocol = Protocol(:ZZ; g=0.5 / t, t, Δ=equidistant_frequencies(window..., frequencies_per_linewidth(window[2] - window[1], t)))
    return Run(; model=Ising(N; h, hz), protocol, truncation=Truncation(maxdim=D), initial, n=350, every=5, M=D > 64 ? 16 : 32)
end

interacting = (paramagnetic, near_critical)
[[cooling(chain, D, initial) for D in (32, 64) for chain in interacting for initial in (:hot, :mixed, :cold)];
 [cooling(free, 32, initial) for initial in (:hot, :mixed)];
 [cooling(chain, D, :hot; N=20) for D in (16, 32, 64, 128) for chain in interacting];
 [cooling(chain, 128, initial) for chain in interacting for initial in (:hot, :mixed)]]
