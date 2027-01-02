"""Figure 5 (online appendix): plug-in standard deviation of the DQ estimator.

Rental model of Section 5.1 with a small number of states. Each trial simulates one
trajectory under pi_{1/2}, computes the DQ estimate and its plug-in standard deviation
(sigma_DQ in the appendix, with f-tilde from eq. linearization-f), and standardizes.

    python plugin_variance.py --states 10 --T 50000 --trials 1000 --seed 0
"""
import argparse
import numpy as np


def rental_model(states, lam=1.0, mu=1.0, v=(0.315, 0.3937)):
    n = states - 1                                  # listings; state = available listings
    P, r = np.zeros((states, 2, states)), np.zeros((states, 2))
    for s in range(states):
        for a in range(2):
            r[s, a] = v[a] * s / (n + v[a] * s)     # booking probability
            if s < n:
                P[s, a, s + 1] = (n - s) * mu / (n * (mu + lam))
            if s > 0:
                P[s, a, s - 1] = lam / (mu + lam) * r[s, a]
            P[s, a, s] = 1 - P[s, a].sum()
    return P, r


def group_inverse(P):
    """Stationary distribution rho and group inverse of I - P."""
    m = len(P)
    rho = np.linalg.solve(np.vstack([(np.eye(m) - P.T)[:-1], np.ones(m)]), np.eye(m)[-1])
    A = np.outer(np.ones(m), rho)
    return rho, np.linalg.inv(np.eye(m) - P + A) - A


def dq_mean(P, r):
    rho, Z = group_inverse(P.mean(1))
    return rho @ (r[:, 1] - r[:, 0] + (P[:, 1] - P[:, 0]) @ Z @ r.mean(1))


def dq_variance(P, r):
    """Asymptotic variance sigma_DQ^2 of sqrt(T) * DQ."""
    rho, Z = group_inverse(P.mean(1))
    lam, V = rho @ r.mean(1), Z @ r.mean(1)
    z = rho @ (P[:, 1] - P[:, 0]) @ Z / rho
    w = 0.5 * rho[:, None, None] * P                # stationary law of (s, a, s')
    q = r[:, :, None] + V[None, None, :] - lam      # r(s,a) + V(s') - lambda
    f = z[:, None, None] * (q - V[:, None, None]) + 2 * np.array([-1, 1])[None, :, None] * q
    f = f - (w * f).sum()
    t = 0.5 * (f * P).sum((1, 2))
    return (w * f**2).sum() + 2 * (w * f * (Z @ t)[None, None, :]).sum()


def simulate(P, T, trials, rng):
    """Transition counts N(s, a, s') of independent trajectories, simulated in parallel."""
    m = len(P)
    cum = P.cumsum(2)[:, :, :-1].reshape(2 * m, m - 1)
    counts = np.zeros(trials * 2 * m * m)
    base, s = np.arange(trials) * 2 * m * m, np.full(trials, m - 1)
    for _ in range(T):
        sa = 2 * s + rng.integers(0, 2, trials)
        s = (rng.random(trials)[:, None] >= cum[sa]).sum(1)
        counts[base + sa * m + s] += 1
    return counts.reshape(trials, m, 2, m)


def analyze(c, r):
    """DQ estimate and plug-in variance from the transition counts of one trajectory."""
    keep = np.arange(len(r))
    while True:          # drop states without data under both arms, or never entered or left
        d = c[keep][:, :, keep]
        stay = np.einsum("iai->i", d)
        ok = (d.sum(2).min(1) > 0) & (d.sum((1, 2)) > stay) & (d.sum((0, 1)) > stay)
        if ok.all():
            break
        keep = keep[ok]
    rr, n_sa = r[keep], d.sum(2)
    M = d.sum(1)
    _, Z = group_inverse(M / M.sum(1, keepdims=True))
    V = Z @ ((n_sa * rr).sum(1) / n_sa.sum(1))
    total = (n_sa * rr).sum(0) + (d * V[None, None, :]).sum((0, 2))
    dq = total[1] / n_sa[:, 1].sum() - total[0] / n_sa[:, 0].sum()
    return dq, dq_variance(d / n_sa[:, :, None], rr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=10)
    ap.add_argument("--T", type=int, default=50_000)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="distribution.pdf")
    a = ap.parse_args()
    P, r = rental_model(a.states)
    est, var = np.array([analyze(c, r) for c in simulate(P, a.T, a.trials, np.random.default_rng(a.seed))]).T
    x = (est - dq_mean(P, r)) / np.sqrt(var / a.T)
    print(f"states={a.states} T={a.T} trials={a.trials} seed={a.seed}")
    print(f"std of DQ: simulated {est.std():.6f}, plug-in {np.sqrt(var / a.T).mean():.6f}, "
          f"theoretical {np.sqrt(dq_variance(P, r) / a.T):.6f}")
    for c, k in ((80, 1.2816), (90, 1.6449), (95, 1.9600), (98, 2.3263)):
        print(f"coverage of nominal {c}% interval: {(abs(x) <= k).mean():.3f}")
    print(f"range of standardized values: [{x.min():.2f}, {x.max():.2f}]")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = np.linspace(-4, 4, 400)
    plt.figure(figsize=(5, 5))
    plt.grid(color="0.85"); plt.gca().set_axisbelow(True)
    plt.hist(x, bins=np.linspace(-4, 4, 41), density=True, edgecolor="white")
    plt.plot(grid, np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi), "r", label="$N(0, 1)$")
    plt.xlim(-4, 4)
    plt.ylabel("Density", fontsize=18); plt.legend(fontsize=14); plt.tight_layout()
    plt.savefig(a.out)
