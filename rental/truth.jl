# Exact ATE and the limit of each estimator, for one parameter setting.
#
# usage: julia rental/truth.jl <truth.csv> N=.. lam=.. v0=.. v1=..   (other keys are ignored)
include("rental.jl")

opt = Dict(Pair(split(a, "="; limit = 2)...) for a in ARGS[2:end])
num(k) = parse(Float64, opt[k])
m = Rental(Int(num("N")), num("lam"), 1.0, (num("v0"), num("v1")))
x = limits(m)
q, beta = tsr_fluid_rates(m), tsr_design(m).beta
row = (N = m.N, lam = m.lam, v0 = m.v[1], v1 = m.v[2], x...,
       tsri1 = tsri(q, beta, 1), tsri2 = tsri(q, beta, 2))
mkpath(dirname(ARGS[1]))
open(ARGS[1], "w") do io
    println(io, join(keys(row), ","))
    println(io, join((v isa Int ? v : round(v; sigdigits = 10) for v in row), ","))
end
