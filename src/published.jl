# The protocols of the literature for a chain with the band [ϵ_m, ϵ_M]. They differ in the filter and in what is random, so any of them
# can be combined with any coupling `V`. `angle` is the angle `∫ g f ds` of the coupling on resonance and `t` the cycle time.
# The linewidth of a cycle, `π/t` or `5/t` for a Gaussian, decides how many bath frequencies cover the band.

"""Constant coupling, bath frequencies and times at random: the multi-frequency protocol of arXiv:2503.24330."""
multi_frequency(m::Ising, V; angle, t, random_times::Bool=true) =
    ModulatedProtocol(V; g=angle / t, f=Constant(), t, Δ=covering(band(m), π / t), random_times)

"""Constant coupling and one bath frequency in the middle of the band: the step-wise protocol of arXiv:2404.12175."""
single_frequency(m::Ising, V; angle, t) = ModulatedProtocol(V; g=angle / t, f=Constant(), t, Δ=sum(band(m)) / 2)

"""Filter that lets the energy drop by up to `2ϵ_M`: the modulated protocol of arXiv:2404.12175."""
step_filtered(m::Ising, V; angle, t) = ((_, ϵ_M) = band(m); ModulatedProtocol(V; g=angle, f=StepFilter(2ϵ_M, t), t, Δ=ϵ_M))

"""Gaussian filter with one bath frequency (arXiv:2506.21318), or with random ones that cover the band (arXiv:2508.05703)."""
gaussian_filtered(m::Ising, V; angle, t, random_frequencies::Bool) =
    ModulatedProtocol(V; g=angle, f=GaussianFilter(5 / t), t, Δ=random_frequencies ? covering(band(m), 5 / t) : sum(band(m)) / 2)

"""Filter about 1 for all energies of the band (arXiv:2308.15676), without the rewinding of that paper unless `rewind`."""
function band_filtered(m::Ising, V; angle, t, rewind::Bool=false)
    ϵ_m, ϵ_M = band(m)
    return ModulatedProtocol(V; g=angle, f=ErfFilter(ϵ_M + 8 / t, 8 / t, ϵ_m / 2, 8 / t), t, rewind)
end

"""At least two bath frequencies at most a `linewidth` apart."""
covering((ϵ_m, ϵ_M), linewidth) = equidistant_frequencies(ϵ_m, ϵ_M, max(2, ceil(Int, (ϵ_M - ϵ_m) / linewidth) + 1))
