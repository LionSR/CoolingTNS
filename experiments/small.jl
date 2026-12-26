# Transverse-field Ising chain, N = 4: exact density matrix against MPS trajectories. A minute or two.
model = Ising(4)
protocol = Protocol(:ZZ; g=0.1, t=5.0, Δ=equidistant_frequencies(model, 20; margin=0.4))

[Run(; model, protocol, n=100, state=ExactDensity, method=TDVP(), M=4),
 Run(; model, protocol, n=100, truncation=Truncation(maxdim=16), M=16),
 Run(; model, protocol, n=100, truncation=Truncation(maxdim=16), M=16, initial=:cold)]
