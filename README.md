# CoolingTNS

Simulates multi-frequency cooling of spin chains with a repeatedly reset bath,
using exact diagonalization and tensor networks.

- Protocol, parameter choice and validation order: `docs/multi_frequency_cooling.md`
- Commands, architecture and conventions: `CLAUDE.md`
- Derivations: `Notes/`

```bash
julia --project=. scripts/multi_freq_cooling.jl   # small ED demonstration
julia --project=. test/runtests.jl                # tests
```
