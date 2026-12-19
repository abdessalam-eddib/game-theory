"""Monte Carlo and fixed-contract checks."""

import numpy as np
from .model import save
from .advance import plan_table, outcome
from .menus import replay


def monte_carlo(n=200000, seed=17):
    """Simulate the Table I policies."""
    rng = np.random.default_rng(seed)
    taste = rng.uniform(-1, 1, n)
    shock = rng.uniform(-1, 1, n)
    z = (shock > 0) ^ (rng.random(n) > 0.7)
    y = (shock > 0) ^ (rng.random(n) > 0.9)
    d, g, ea, la, eb, lb, query, both = plan_table()
    rows = []
    for e, fee, alpha in [
        (0.02, 0.126530612245, 0),
        (0.005, 0.126530612245, 1),
        (0.005, 0.13737244898, 1),
    ]:
        intercept = g - fee * ((ea + eb) / 2 + la + lb) - 0.01 * query - e * both
        best = np.full(n, -np.inf)
        chosen = np.zeros(n, dtype=int)
        for i, (slope, b) in enumerate(zip(d - 0.5, intercept)):
            u = slope * taste + b
            chosen[u > best] = i
            best = np.maximum(best, u)
        # plan index -> action (Z=- first)
        dual = chosen >= 2
        act = np.where(z, (chosen - 2) % 6, (chosen - 2) // 6)
        ask = dual & (act >= 2)
        keep = np.where(
            dual, np.where(ask, ((act - 2) >> y.astype(int)) & 1, act), chosen
        )
        payment = dual * np.where(ask, fee, fee / 2)
        cs = (keep - 0.5) * (taste + shock) - 2 - payment - e * dual - 0.01 * ask
        profit = keep + (1 - keep) * (payment - dual * np.where(ask, 0.05, 0.01))
        truth = outcome(2, fee, 2, fee, alpha)
        for name, draws, target in zip(
            ["profit", "overlap", "cs"], [profit, dual, cs], truth
        ):
            rows.append(
                dict(
                    e=e,
                    fee=fee,
                    metric=name,
                    exact=target,
                    simulated=draws.mean(),
                    se=draws.std() / np.sqrt(n),
                )
            )
    return rows


def main():
    save("table2_fixed_contracts", replay())
    save("monte_carlo", monte_carlo())


if __name__ == "__main__":
    main()
