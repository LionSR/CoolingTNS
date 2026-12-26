# Filters f(s) of a time-dependent coupling g f(s) V, and their Fourier transforms f̂(ω), which decide the jumps in energy.

abstract type Filter end

"""Constant coupling, `f = 1`: the step-wise protocol of arXiv:2404.12175 and the cycles of arXiv:2503.24330."""
struct Constant <: Filter end

"""
`f(s) ∝ sin(Ws/2) / sinh(2πs/β)`, the modulated protocol of arXiv:2404.12175. With `Δ = W/2` it lets the energy drop by
`0` to `W`, with edges of width `1/β`, so that heating is suppressed by detailed balance. `∫ f = 1`.
"""
struct StepFilter <: Filter
    W::Float64
    β::Float64
end

"""`f(s) ∝ exp(-a²s²/2)` with `∫ f = 1`, so `f̂(ω) = exp(-ω²/2a²)`."""
struct GaussianFilter <: Filter
    a::Float64
end
"""Filter of arXiv:2506.21318: detailed balance at the inverse temperature `β` for the bath frequency `Δ`."""
thermal_filter(β, Δ) = GaussianFilter(√(4Δ / β))

"""
`f̂(ω) = (erf((ω+a)/δ_a) - erf((ω+b)/δ_b))/2`, about 1 for `-a < ω < -b` (arXiv:2308.15676). Used with `Δ = 0`, because `f`
is complex and holds the frequencies itself.
"""
struct ErfFilter <: Filter
    a::Float64
    δ_a::Float64
    b::Float64
    δ_b::Float64
end

envelope(::Constant, s) = 1.0
envelope((; W, β)::StepFilter, s) = iszero(s) ? W * β / 4π : sin(W * s / 2) / sinh(2π * s / β)
envelope((; a)::GaussianFilter, s) = exp(-(a * s)^2 / 2)
envelope((; a, δ_a, b, δ_b)::ErfFilter, s) = iszero(s) ? (a - b) / 2π + 0im :
    (exp(-(δ_a * s)^2 / 4) * cis(a * s) - exp(-(δ_b * s)^2 / 4) * cis(b * s)) / (2π * im * s)

"""`f(s_l) ds` on the grid `s`. For the filters with `∫ f = 1` the weights are normalized to the sum 1."""
weights(f::Union{Constant,ErfFilter}, s, ds) = envelope.(Ref(f), s) .* ds
weights(f::Filter, s, ds) = (w = envelope.(Ref(f), s); w ./ sum(w))

"""Fourier transform `f̂(ω) = ∫ ds f(s) exp(iωs)`."""
transform((; W, β)::StepFilter, ω) = (tanh((ω + W / 2) * β / 4) - tanh((ω - W / 2) * β / 4)) / 2tanh(W * β / 8)
transform((; a)::GaussianFilter, ω) = exp(-(ω / a)^2 / 2)
transform((; a, δ_a, b, δ_b)::ErfFilter, ω) = (erf((ω + a) / δ_a) - erf((ω + b) / δ_b)) / 2
