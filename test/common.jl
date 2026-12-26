using CoolingTNS, LinearAlgebra, Random, Statistics, Test
using ITensors: prime
using ITensorMPS: siteinds
using CoolingTNS: product_density

const MINUS = [1, -1] / √2      # highest product state for h < 0
const PLUS = [1, 1] / √2
kernel(N, terms) = Matrix(assemble(terms, N))
