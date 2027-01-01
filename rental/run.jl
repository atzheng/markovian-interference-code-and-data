# Estimates for one parameter setting, all seeds.  Standard library only.
#
# usage: julia --threads=K rental/run.jl <estimates.csv> N=.. lam=.. v0=.. v1=.. T=.. seeds=..
#        alpha_dq=.. alpha_ope=.. two_sided=true|false td=true|false
include("rental.jl")

out = ARGS[1]
opt = Dict(Pair(split(a, "="; limit = 2)...) for a in ARGS[2:end])
num(k) = parse(Float64, opt[k])
flag(k) = parse(Bool, lowercase(opt[k]))

m = Rental(Int(num("N")), num("lam"), 1.0, (num("v0"), num("v1")))
T, seeds = Int(num("T")), Int(num("seeds"))
BLAS.set_num_threads(1)
rows = Vector{Any}(undef, seeds)
Threads.@threads :dynamic for i in 1:seeds
    rows[i] = run_seed(m, T, i; alpha_dq = num("alpha_dq"), alpha_ope = num("alpha_ope"),
                       tsr = flag("two_sided"), td = flag("td"))
end
mkpath(dirname(out))
open(out, "w") do io
    println(io, "seed,t,estimator,estimate")
    for r in Iterators.flatten(rows)
        println(io, r.seed, ",", r.t, ",", r.estimator, ",", round(r.estimate; sigdigits = 8))
    end
end
