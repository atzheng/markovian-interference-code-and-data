# The rental-market model of Johari et al. (2022) and the estimators compared on it.
#
# State: available listings s in 0..N (split into control and treatment listings under the
# two-sided design).  One step is one event of the uniformized chain, whose total rate is
# N * (lambda + mu).  Arms are indexed 1 = control, 2 = treatment.
using LinearAlgebra, Random, SparseArrays

struct Rental
    N::Int
    lam::Float64
    mu::Float64
    v::NTuple{2,Float64}   # average utility under control, treatment
end

# ---------------------------------------------------------------------- exact quantities

"Probabilities of s -> s-1 (a rental, reward 1) and s -> s+1 for s = 0..N."
function transition_probs(m::Rental, v)
    s = 0:m.N
    down = @. m.lam / (m.lam + m.mu) * s * v / (m.N + s * v)
    up = @. (m.N - s) * m.mu / (m.N * (m.lam + m.mu))
    down, up
end

"Log of the stationary distribution (some states have probabilities below the smallest float)."
function log_stationary(down, up)
    w = cumsum([0.0; log.(up[1:end-1]) .- log.(down[2:end])])
    w .-= maximum(w)
    w .- log(sum(exp, w))
end

stationary(down, up) = exp.(log_stationary(down, up))

"True ATE, and the limits of the Naive and DQ estimators."
function limits(m::Rental)
    (d0, u0), (d1, u1) = transition_probs.(Ref(m), m.v)
    d, u = (d0 + d1) / 2, (u0 + u1) / 2
    log_rhos = log_stationary.((d0, d1, d), (u0, u1, u))
    rho0, rho1, rho = map(l -> exp.(l), log_rhos)
    # Bias function of the experiment policy, up to a constant: (I - P) V = d - eta
    A = Tridiagonal(-d[2:end], d .+ u, -u[1:end-1])
    V = [0.0; A[2:end, 2:end] \ (d .- rho'd)[2:end]]
    dV = [0.0; diff(V)]                      # V(s) - V(s-1)
    P(dn, up) = -dn .* dV .+ up .* [dV[2:end]; 0.0]
    (ate = rho1'd1 - rho0'd0,
     naive = rho' * (d1 - d0),
     dq = rho' * (d1 - d0 + P(d1, u1) - P(d0, u0)),
     # increase in an arriving customer's rental probability when all listings are available,
     # and the resulting max_s d_TV(P1(s, .), P0(s, .)) = lam / (lam + mu) * delta
     delta = m.v[2] / (1 + m.v[2]) - m.v[1] / (1 + m.v[1]),
     delta_tv = maximum(abs, d1 - d0),
     log10_occupancy_ratio = maximum(maximum(l - log_rhos[3]) for l in log_rhos[1:2]) / log(10))
end

"Two-sided design of Johari et al.: listing and customer treatment probabilities, and beta."
function tsr_design(m::Rental)
    beta = exp(-m.lam / m.mu)
    (aL = 0.5 * (1 - beta) + beta, aC = (1 - beta) + 0.5 * beta, beta = beta)
end

"TSRI-k from rental rates q[customer arm, listing arm], already divided by assignment probabilities."
function tsri(q, beta, k)
    by_customer = q[2, 2] - q[1, 2] - k * (1 - beta) * (q[1, 1] - q[1, 2])
    by_listing = q[2, 2] - q[2, 1] - k * beta * (q[1, 1] - q[2, 1])
    beta * by_customer + (1 - beta) * by_listing
end

"""
Limit of the TSRI inputs in the fluid approximation (error O(1 / N)).  The number of treatment
listings is rounded down to an integer, but, as in the simulation, rates are divided by aL.
"""
function tsr_fluid_rates(m::Rental)
    (; aL, aC) = tsr_design(m)
    treated = floor(Int, m.N * aL) / m.N
    pL, pC, w = (1 - treated, treated), (1 - aC, aC), m.lam / (m.lam + m.mu)
    x = [pL[1], pL[2]]                      # available listings / N
    rates(x) = [w * x[l] * (l == 2 ? m.v[c] : m.v[1]) /
                (1 + x[1] * m.v[1] + x[2] * m.v[c]) for c in 1:2, l in 1:2]
    for _ in 1:100_000
        out = [sum(pC[c] * rates(x)[c, l] for c in 1:2) for l in 1:2]
        step = [(pL[l] - x[l]) * m.mu / (m.lam + m.mu) - out[l] for l in 1:2]
        x .+= step
        maximum(abs, step) < 1e-15 && break
    end
    q = rates(x)
    [q[c, l] / (1 - aL, aL)[l] for c in 1:2, l in 1:2]
end

# ---------------------------------------------------------------------- simulation

"Times at which estimates are reported: powers of 1.1, rounded, and T itself."
checkpoints(T) = [filter(<(T), unique(round.(Int, 1.1 .^ (0:floor(Int, log(1.1, T) + 1))))); T]

"""
Customer-randomized trajectory.  Calls `report(t, counts, rewards, td)` at each checkpoint.
`counts[s+1, move, arm]` counts moves (1 = down, 2 = stay, 3 = up).  `td` holds the off-policy
average rewards from differential TD (Wan et al. 2021), step size lr / sqrt(t).
"""
function simulate_cr(report, rng, m::Rental, T; burn_in = 5 * m.N, lr = 0.01, beta = 0.5)
    N, rate = m.N, m.N * (m.lam + m.mu)
    counts = zeros(Int, N + 1, 3, 2)
    Q = (zeros(N + 1, 2), zeros(N + 1, 2))
    eta = [0.0, 0.0]
    ts = checkpoints(T)
    next = 1
    s, a = N, rand(rng, 1:2)
    for t in (1 - burn_in):T
        x = rand(rng) * rate
        snew = s
        if x < N * m.lam                     # customer arrival
            x < N * m.lam * s * m.v[a] / (N + s * m.v[a]) && (snew = s - 1)
        elseif x < N * m.lam + (N - s) * m.mu  # rental ends
            snew = s + 1
        end
        anew = rand(rng, 1:2)
        if t > 0
            counts[s+1, snew-s+2, a] += 1
            if a == anew                     # otherwise both importance weights are zero
                q = Q[a]
                err = (snew < s) - eta[a] + q[snew+1, a] - q[s+1, a]
                g = 4 * lr / sqrt(t) * err   # importance weight (1 / 0.5)^2
                q[s+1, a] += g
                eta[a] += beta * g
            end
            if next <= length(ts) && t == ts[next]
                report(t, counts, eta)
                next += 1
            end
        end
        s, a = snew, anew
    end
end

"Two-sided trajectory.  `sales[c, l]` counts rentals by customer arm c and listing arm l."
function simulate_tsr(report, rng, m::Rental, T; burn_in = 5 * m.N)
    (; aL, aC) = tsr_design(m)
    N, rate = m.N, m.N * (m.lam + m.mu)
    Nt = floor(Int, N * aL)
    Nc = N - Nt
    sales = zeros(Int, 2, 2)
    ts = checkpoints(T)
    next = 1
    sc, st = Nc, Nt
    for t in (1 - burn_in):T
        a = rand(rng) < aC ? 2 : 1
        x = rand(rng) * rate
        l = 0
        if x < N * m.lam
            wc, wt = sc * m.v[1], st * m.v[a]
            u = x / (N * m.lam) * (N + wc + wt)
            if u < wc
                sc -= 1; l = 1
            elseif u < wc + wt
                st -= 1; l = 2
            end
        elseif x < N * m.lam + (Nc - sc) * m.mu
            sc += 1
        elseif x < N * m.lam + (Nc - sc + Nt - st) * m.mu
            st += 1
        end
        if t > 0
            l > 0 && (sales[a, l] += 1)
            if next <= length(ts) && t == ts[next]
                report(t, sales)
                next += 1
            end
        end
    end
end

# ---------------------------------------------------------------------- estimators

moves(counts, a) = spdiagm(-1 => counts[2:end, 1, a], 0 => counts[:, 2, a], 1 => counts[1:end-1, 3, a])

naive(counts, t) = 2 * (sum(@view counts[:, 1, 2]) - sum(@view counts[:, 1, 1])) / t

"DQ: LSTD for Q under the experiment policy with ridge alpha, on the visited states."
function dq(counts, alpha)
    n = vec(sum(counts; dims = (2, 3)))
    ss = findall(>(0), n)
    C = [moves(counts, a)[ss, ss] for a in 1:2]
    visits = [vec(sum(counts[ss, :, a]; dims = 2)) for a in 1:2]
    r = [counts[ss, 1, a] for a in 1:2]
    ns = vcat(visits...)
    rbar = sum(sum, r) / sum(ns)
    A = spdiagm(ns) - [0.5C[1] 0.5C[1]; 0.5C[2] 0.5C[2]] + alpha * I
    # The last row and column pin down the constant that Q is only defined up to.
    Q = ([A sparse(ns); sparse(ns') spzeros(1, 1)] \ [vcat(r...) .- ns .* rbar; 0.0])[1:end-1]
    k = length(ss)
    (n[ss] ./ sum(n))' * (Q[k+1:end] .- Q[1:k])
end

"Average reward of arm a by off-policy LSTD.  alpha = 0: no regularization, visited states only."
function ope_reward(counts, a, alpha)
    if alpha == 0
        ss = findall(>(0), vec(sum(counts; dims = (2, 3))))
        C = moves(counts, a)[ss, ss]
        ns = vec(sum(C; dims = 2))
        return (Float64.([spdiagm(ns) - C sparse(ns)]) \ Float64.(counts[ss, 1, a]))[end]
    end
    C = moves(counts, a)
    ns = vec(sum(C; dims = 2))
    M = [(spdiagm(ns) - C + alpha * I) sparse(ns); sparse(ns') spzeros(1, 1)]
    (M \ [counts[:, 1, a]; 0.0])[end]
end

"Singular systems, which occur at short horizons, give NaN."
function or_nan(f)
    try
        f()
    catch e
        e isa Union{SingularException,LinearAlgebra.LAPACKException} || rethrow()
        NaN
    end
end

"All estimates of one seed as rows (seed, t, estimator, estimate)."
function run_seed(m::Rental, T, seed; alpha_dq, alpha_ope, tsr = true, td = true)
    rows = NamedTuple{(:seed, :t, :estimator, :estimate),Tuple{Int,Int,String,Float64}}[]
    add(t, e, x) = push!(rows, (; seed, t, estimator = e, estimate = x))
    simulate_cr(Xoshiro(2seed), m, T) do t, counts, eta
        add(t, "Naive", naive(counts, t))
        add(t, "DQ", or_nan(() -> dq(counts, alpha_dq)))
        add(t, "OPE (LSTD)", or_nan(() -> ope_reward(counts, 2, alpha_ope) - ope_reward(counts, 1, alpha_ope)))
        td && add(t, "OPE (TD)", eta[2] - eta[1])
    end
    if tsr
        (; aL, aC, beta) = tsr_design(m)
        p = [1 - aC, aC] * [1 - aL, aL]'
        simulate_tsr(Xoshiro(2seed + 1), m, T) do t, sales
            q = sales ./ p ./ t
            add(t, "TSRI-1", tsri(q, beta, 1))
            add(t, "TSRI-2", tsri(q, beta, 2))
        end
    end
    rows
end
