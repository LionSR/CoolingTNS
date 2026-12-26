# Quadratic fermion observables of the Ising chain from one measurement.
#
# The Jordan-Wigner string runs along X: γ_{2i-1} = (Π_{j<i} X_j) Z_i, γ_{2i} = (Π_{j<i} X_j) Y_i.
# Γ_ab = ⟨i γ_a γ_b⟩ (a ≠ b) is real and antisymmetric. For i < j every element is one Pauli string
# L_i X_{i+1} … X_{j-1} R_j, and one sweep over the chain measures all of them.

majorana(i, α) = 2(i - 1) + α   # α = 1 for Z, 2 for Y
antisymmetric(Γ) = (Γ - Γ') / 2

# i γ_{i,Z} γ_{j,β} = -Y_i X…X β_j and i γ_{i,Y} γ_{j,β} = Z_i X…X β_j for i < j.
const STRING_STARTS = (-PAULI_Y, PAULI_Z)
const STRING_ENDS = (PAULI_Z, PAULI_Y)

"""`γ_a ψ` for all Majoranas, as columns."""
function majorana_images(ψ::AbstractVector, N::Int)
    images = Matrix{ComplexF64}(undef, 2^N, 2N)
    for i in 1:N
        site = 1 << (i - 1)
        for state in 0:2^N-1
            sign = iszero(state & site) ? 1 : -1
            flipped = state ⊻ (site - 1)
            images[flipped+1, majorana(i, 1)] = sign * ψ[state+1]
            images[(flipped⊻site)+1, majorana(i, 2)] = im * sign * ψ[state+1]
        end
    end
    return images
end

"""
    majorana_covariance(state) -> Matrix{Float64}

`Γ_ab = ⟨i γ_a γ_b⟩` of the system. The cost is `O(N² D³)` for trajectories and purified states and
`O(N² D²)` for density operators, for all `N(2N-1)` strings together.
"""
function majorana_covariance(state::ExactDensity)
    (; ρ) = state
    N = Int(log2(size(ρ, 1)))
    unit = Matrix{ComplexF64}(I, 2^N, 2^N)
    # Tr(ρ γ_a γ_b) = Σ_s ⟨γ_a s | (γ_b ρ)_s⟩
    return antisymmetric(-sum(imag(majorana_images(view(unit, :, s), N)' * majorana_images(view(ρ, :, s), N)) for s in 1:2^N))
end

function majorana_covariance(state::Union{Trajectory,PurifiedDensity})
    N = length(state.sites) ÷ 2
    Γ = zeros(2N, 2N)
    chain = orthogonalize(state.chain, 1)            # so everything to the right contracts to 1
    norm_left = ones(ComplexF64, 1, 1, 1)            # (bra, batch, ket)
    strings = zeros(ComplexF64, 1, 0, 1)             # one string per Majorana to the left
    for i in 1:N
        A = site_array(state, chain, system_site(i))
        for β in 1:2
            Γ[1:2(i-1), majorana(i, β)] = close_strings(strings, A, STRING_ENDS[β])
        end
        Γ[majorana(i, 1), majorana(i, 2)] = only(close_strings(norm_left, A, PAULI_X))
        i == N && break
        strings = cat(transfer(strings, A, PAULI_X), (transfer(norm_left, A, P) for P in STRING_STARTS)...; dims=2)
        norm_left = transfer(norm_left, A, I(2))
        B = site_array(state, chain, bath_site(i))
        strings, norm_left = transfer(strings, B, I(2)), transfer(norm_left, B, I(2))
    end
    return Γ - Γ'
end

"""Move every environment `(bra, batch, ket)` over one site that carries `P`."""
function transfer(E, A, P)
    l, d, k, r = size(A)
    m = size(E, 2)
    m == 0 && return zeros(ComplexF64, r, 0, r)
    ket = reshape(reshape(E, l * m, l) * reshape(apply_spin(P, A), l, d * k * r), l, m, d * k, r)
    ket = reshape(permutedims(ket, (1, 3, 2, 4)), l * d * k, m * r)
    return reshape(reshape(A, l * d * k, r)' * ket, r, m, r)
end

"""Value of every environment when `P` acts on this site and nothing acts to the right."""
function close_strings(E, A, P)
    l = size(A, 1)
    ending = reshape(conj(A), l, :) * transpose(reshape(apply_spin(P, A), l, :))
    return real(vec(transpose(vec(ending)) * reshape(permutedims(E, (1, 3, 2)), l^2, size(E, 2))))
end

function majorana_covariance(state::DensityOperator)
    N = length(state.sites) ÷ 2
    traced(j, P) = begin
        s, left, right = state.sites[j], link_legs(state.chain, j - 1), link_legs(state.chain, j)
        T = state.chain[j] * itensor(ComplexF64.(Matrix(P)), s, s')     # Tr(ρ P)
        reshape(Array{ComplexF64}(T, left..., right...), prod(dim, left; init=1), prod(dim, right; init=1))
    end
    bath = [traced(bath_site(i), I(2)) for i in 1:N]
    unit = [traced(system_site(i), I(2)) for i in 1:N]
    closed = Vector{Vector{ComplexF64}}(undef, N)    # trace of everything after system site i
    closed[N] = vec(bath[N])
    for i in N-1:-1:1
        closed[i] = bath[i] * (unit[i+1] * closed[i+1])
    end
    Γ = zeros(2N, 2N)
    norm_left, strings = ones(ComplexF64, 1, 1), zeros(ComplexF64, 0, 1)
    for i in 1:N
        X = traced(system_site(i), PAULI_X)
        for β in 1:2
            Γ[1:2(i-1), majorana(i, β)] = real(strings * (traced(system_site(i), STRING_ENDS[β]) * closed[i]))
        end
        Γ[majorana(i, 1), majorana(i, 2)] = real(only(norm_left * (X * closed[i])))
        strings = [strings * X; (norm_left * traced(system_site(i), P) for P in STRING_STARTS)...] * bath[i]
        norm_left = norm_left * unit[i] * bath[i]
    end
    return (Γ - Γ') / real(only(norm_left))
end

# ---------------------------------------------------------------------------- modes

"""
Real antisymmetric `K` with `H = ½ Σ_ab K_ab (i γ_a γ_b)`. For a closed chain the last bond is
`Z_N Z_1 = -P iγ_{2N} γ_1`, so `K` depends on the parity `P = Π X_i`.
"""
function majorana_hamiltonian(m::Ising; parity::Int=1)
    iszero(m.hz) || throw(ArgumentError("the Ising chain is free only for hz = 0"))
    K = zeros(2m.N, 2m.N)
    for i in 1:m.N
        K[majorana(i, 1), majorana(i, 2)] = m.h
        i < m.N && (K[majorana(i, 2), majorana(i + 1, 1)] = m.J)
    end
    K[2m.N, 1] -= parity * boundary_sign(m.bc) * m.J
    return K - K'
end

"""
    mode_energies(model; parity=1) -> ϵ
    mode_energies(model, state_or_Γ; parity=1) -> (; ϵ, E, e)

Mode energies `ϵ_k`, ascending, of `H_S = ½ Σ_k ϵ_k h_k` with `h_k = â_k† â_k - â_k â_k†`, and, in a
state, the energy `E_k = ½ ϵ_k ⟨h_k⟩` of every mode and its relative energy `e_k = (E_k + ϵ_k/2)/(ϵ_k/2)`,
which is 0 in the ground state, 1 at infinite temperature and 2 in the highest state. `Σ_k E_k = E`.
For a closed chain `parity` selects the sector.
"""
mode_energies(m::Ising; parity::Int=1) = 2 .* eigvals(Hermitian(im * majorana_hamiltonian(m; parity)))[m.N+1:end]
mode_energies(m::Ising, Γ::AbstractMatrix; parity::Int=1) = mode_energies(majorana_hamiltonian(m; parity), Γ)
"""The same for the quadratic Hamiltonian `½ Σ_ab K_ab (i γ_a γ_b)`, for example a Floquet Hamiltonian."""
function mode_energies(K::Matrix{Float64}, Γ::AbstractMatrix)
    N = size(K, 1) ÷ 2
    F = eigen(Hermitian(im * K))
    ϵ = 2 .* F.values[N+1:end]
    h = [real(dot(u, im * (Γ * u))) for u in eachcol(F.vectors[:, N+1:end])]
    return (; ϵ, E=ϵ .* h ./ 2, e=1 .+ h)
end
mode_energies(m::Ising, state; parity::Int=1) = mode_energies(m, majorana_covariance(state); parity)
