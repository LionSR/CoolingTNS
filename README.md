# CoolingTNS

Simulates multi-frequency cooling of spin chains with a repeatedly reset bath,
using exact diagonalization and tensor networks.

- Protocol, parameter choice and validation order: `docs/multi_frequency_cooling.md`
- Measurement records and learned detunings: [feedback benchmark](docs/feedback.md)
- Commands, architecture and conventions: `CLAUDE.md`
- Derivations: `Notes/`

```bash
julia -p 4 --project=. scripts/run.jl experiments/small.jl   # transverse-field Ising chain, N = 4
julia --project=. test/runtests.jl                # tests
```
