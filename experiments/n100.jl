# Integrable and non-integrable Ising chains at N = 100. The cold start gives the steady state, the hot
# start shows the cooling, Dmax and N = 20 test the truncation and the size.
# window: from just below the gap to about 2(|h| + |J|), see docs/multi_frequency_cooling.md.
chains = [(h=-2.0, hz=0.0, window=(1.6, 6.4)),
          (h=-2.0, hz=0.5, window=(1.8, 6.4)),
          (h=-1.05, hz=0.5, window=(0.3, 4.5))]

function cooling((; h, hz, window); N=100, t=5.0, D=16, initial=:cold, n=350)
    R = frequencies_per_linewidth(window[2] - window[1], t)
    protocol = Protocol(:ZZ; g=0.5 / t, t, Δ=equidistant_frequencies(window..., R))
    return Run(; model=Ising(N; h, hz), protocol, truncation=Truncation(maxdim=D), initial, n, every=5, M=32)
end

[[cooling(chain; N=20) for chain in chains[2:3]];
 [cooling(chain; D) for chain in chains for D in (8, 16)];
 [cooling(chain; initial=:hot) for chain in chains];
 [cooling(chain; t=10.0, n=500) for chain in chains];
 cooling(chains[3]; D=32)]
