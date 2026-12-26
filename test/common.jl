using CoolingTNS, LinearAlgebra, Random, Statistics, Test
using ITensors: prime
using ITensorMPS: siteinds
using CoolingTNS: product_density

const MINUS = [1, -1] / √2      # highest product state for h < 0
const PLUS = [1, 1] / √2
# Truncation below the tolerance of the tests. The operator space of 4 + 4 spins needs D = 4^4.
accurate(::Type{PurifiedDensity}) = Truncation(cutoff=1e-13, maxdim=200, kraus=200)
accurate(::Type{DensityOperator}) = Truncation(cutoff=1e-17, maxdim=256)
kernel(N, terms) = Matrix(assemble(terms, N))
