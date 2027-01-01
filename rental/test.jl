# usage: julia --threads=4 rental/test.jl   (standard library only, under a minute)
include("rental.jl")
using Test, Statistics

dense(down, up) = Matrix(Tridiagonal(down[2:end], 1 .- down .- up, up[1:end-1]))
"Average reward and bias function from a dense linear solve."
function solve(P, r)
    n = length(r)
    x = [(I - P) ones(n)] \ r
    x[1:n], x[end]
end

@testset "exact limits match dense solves" begin
    for N in (3, 4, 5, 10, 50), v1 in (0.355, 0.3937, 0.475)
        m = Rental(N, 1.0, 1.0, (0.315, v1))
        (d0, u0), (d1, u1) = transition_probs.(Ref(m), m.v)
        P0, P1 = dense(d0, u0), dense(d1, u1)
        @test all(sum(P0; dims = 2) .≈ 1)     # state 0 included: no probability is lost
        V, eta = solve((P0 + P1) / 2, (d0 + d1) / 2)
        rho = [((P0 + P1) / 2 - I)'; ones(N + 1)'] \ [zeros(N + 1); 1]
        x = limits(m)
        @test x.ate ≈ solve(P1, d1)[2] - solve(P0, d0)[2] rtol = 1e-8
        @test x.dq ≈ rho' * (d1 + P1 * V - d0 - P0 * V) rtol = 1e-8
        @test x.delta_tv ≈ maximum(sum(abs, P1 - P0; dims = 2)) / 2 rtol = 1e-8
        @test x.delta_tv ≈ m.lam / (m.lam + m.mu) * x.delta rtol = 1e-8
        @test x.naive ≈ rho' * (d1 - d0) rtol = 1e-8
    end
    # value stored with the original experiments (taus.csv)
    @test limits(Rental(5000, 1.0, 1.0, (0.315, 0.3937))).ate ≈ 0.01553418838507456 rtol = 1e-8
    @test limits(Rental(5000, 10.0, 1.0, (0.315, 0.3937))).ate ≈ 0.0035761636238642452 rtol = 1e-8
end

@testset "simulator follows the exact transition probabilities" begin
    m = Rental(10, 1.0, 1.0, (0.315, 0.475))
    simulate_cr(Xoshiro(1), m, 3_000_000) do t, counts, _
        t < 3_000_000 && return
        for a in 1:2
            down, up = transition_probs(m, m.v[a])
            n = vec(sum(counts[:, :, a]; dims = 2))
            for s in 1:11, (move, p) in ((1, down[s]), (3, up[s]))
                z = (counts[s, move, a] - n[s] * p) / sqrt(max(n[s] * p * (1 - p), 1))
                @test abs(z) < 5
            end
        end
    end
end

@testset "estimators given exact transition frequencies return their limits" begin
    m = Rental(8, 1.0, 1.0, (0.315, 0.475))
    (d0, u0), (d1, u1) = transition_probs.(Ref(m), m.v)
    rho = stationary((d0 + d1) / 2, (u0 + u1) / 2)
    counts = zeros(9, 3, 2)
    for (a, d, u) in ((1, d0, u0), (2, d1, u1))
        counts[:, 1, a], counts[:, 2, a], counts[:, 3, a] = rho .* d, rho .* (1 .- d .- u), rho .* u
    end
    counts .*= 1e8
    x = limits(m)
    @test dq(counts, 1e-7) ≈ x.dq rtol = 1e-6
    for alpha in (0, 1e-7)
        @test ope_reward(counts, 2, alpha) - ope_reward(counts, 1, alpha) ≈ x.ate rtol = 1e-6
    end
end

@testset "two-sided simulation agrees with its fluid limit" begin
    m = Rental(500, 1.0, 1.0, (0.315, 0.3937))
    (; aL, aC) = tsr_design(m)
    p = [1 - aC, aC] * [1 - aL, aL]'
    T = 4_000_000
    q = Matrix{Float64}[]
    for seed in 1:8
        simulate_tsr((t, sales) -> t == T && push!(q, sales ./ p ./ t), Xoshiro(seed), m, T)
    end
    limit = tsr_fluid_rates(m)
    for c in 1:2, l in 1:2
        x = getindex.(q, c, l)
        @test abs(mean(x) - limit[c, l]) < 5 * std(x) / sqrt(8) + 2e-4   # 2e-4: finite N
    end
end
