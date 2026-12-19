"""Finite contract games for Table II."""

from functools import lru_cache
from itertools import product
import numpy as np
from scipy.optimize import differential_evolution, minimize_scalar
from .model import ROOT, Market, Contract, solve, save
import csv


@lru_cache(maxsize=50000)
def payoffs(q, a, b):
    contracts = [Contract(p, f / 4, f) for p, f in (a, b)]
    return solve(Market(), contracts, q)


def mix(q, a, b, alpha, key):
    human, ai = payoffs(q, a, b)
    return (1 - alpha) * human[key] + alpha * ai[key]


def search(q, rival, alpha, seed):
    def objective(x):
        p, f = x
        if p < f:
            return 100 + f - p
        return -mix(q, (p, f), rival, alpha, "profitA")

    result = differential_evolution(
        objective, [(0, 4), (0, 4)], popsize=6, maxiter=35, seed=seed, tol=1e-10
    )
    points = [tuple(result.x), rival, (rival[0], 0.0), (rival[0], rival[0])]
    # the gain can sit in a narrow band at the rival's price
    local = minimize_scalar(
        lambda f: objective((rival[0], f)),
        bounds=(0, min(0.3, rival[0])),
        method="bounded",
    )
    points.append((rival[0], local.x))
    return min(points, key=objective)


def equilibria(q, menu, alpha):
    # don't assume symmetry
    pairs = list(product(menu, repeat=2))
    matrices = [
        np.array([mix(q, a, b, alpha, key) for a, b in pairs]).reshape(len(menu), -1)
        for key in ("profitA", "profitB")
    ]
    a, b = matrices
    gain = np.maximum(a.max(axis=0) - a, b.max(axis=1)[:, None] - b)
    return [(menu[i], menu[j], gain[i, j]) for i, j in np.argwhere(gain <= 1e-9)], gain


def run(q):
    menu = [
        (float(p), f)
        for p in np.arange(0.5, 2.51, 0.25)
        for f in (0.0, 0.05, 0.15, 0.3, 0.6)
        if f <= p
    ]
    for iteration in range(7):
        add = set()
        results = []
        for alpha in (0.0, 0.5, 1.0):
            eq, _ = equilibria(q, menu, alpha)
            symmetric = [r for r in eq if r[0] == r[1]]
            if not symmetric:
                raise RuntimeError(
                    f"No symmetric equilibrium at {q}, {alpha}, round {iteration}"
                )
            a, b, regret = min(
                symmetric,
                key=lambda r: (abs(r[0][0] - 1.5), -mix(q, *r[:2], alpha, "profitA")),
            )
            best = search(q, b, alpha, 7 + iteration)
            change = mix(q, best, b, alpha, "profitA") - mix(q, a, b, alpha, "profitA")
            # off-menu only, the finite game uses 1e-9
            add_tolerance = 2.1e-6
            if change > add_tolerance:
                add.add(best)
            results.append(
                dict(
                    q=q,
                    alpha=alpha,
                    price=a[0],
                    late_fee=a[1],
                    overlap=mix(q, a, b, alpha, "overlap"),
                    wait=mix(q, a, b, alpha, "wait"),
                    contracts=len(menu),
                    on_menu_gain=regret,
                    detected_gain=change,
                    br_price=best[0],
                    br_fee=best[1],
                )
            )
        print(
            f"q={q:.2f}  round {iteration}  {len(menu)} contracts  overlap {results[-1]['overlap']:.2%}",
            flush=True,
        )
        if not add or iteration == 6:
            break
        menu.extend(sorted(add))
    return results, [dict(q=q, price=p, fee=f) for p, f in menu]


def replay():
    with (ROOT / "data/table2_contracts.csv").open() as f:
        for r in csv.DictReader(f):
            q, p, fee = map(float, r.values())
            a = (p, fee)
            yield dict(
                q=q,
                price=p,
                fee=fee,
                overlap=mix(q, a, a, 1, "overlap"),
                wait=mix(q, a, a, 1, "wait"),
            )


def check_reported(menus):
    """Add the reported contracts to the menus and recheck at alpha = 1."""
    for row in replay():
        q = row["q"]
        a = (row["price"], row["fee"])
        choices = {(r["price"], r["fee"]) for r in menus if r["q"] == q}
        choices.add(a)
        for j in ("A", "B"):
            key = "profit" + j
            base = mix(q, a, a, 1, key)
            row["gain_" + j] = max(
                mix(q, *((b, a) if j == "A" else (a, b)), 1, key) - base
                for b in choices
            )
        yield dict(**row, contracts=len(choices))


def main():
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(3) as pool:
        cases = list(pool.map(run, [0.0, 0.75, 1.0]))
    save("table2", [row for results, _ in cases for row in results])
    menus = [row for _, menu in cases for row in menu]
    save("menus", menus)
    save("reported_menu_check", check_reported(menus))


if __name__ == "__main__":
    main()
