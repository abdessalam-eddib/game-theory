"""Two-date advance booking game."""

from itertools import product
from functools import lru_cache
import numpy as np
from scipy.optimize import differential_evolution, minimize, root
from .model import save


def plan_table(accuracy=0.9):
    # one action per early sign: 0 = keep B, 1 = keep A, 2..5 = query (bits = late choices)
    plans = [[0] * 8, [1] + [0] * 7]
    for acts in product(range(6), repeat=2):
        v = np.zeros(8)
        for sign, z, y in product(range(2), repeat=3):
            pr = (
                0.5
                * (0.7 if z == sign else 0.3)
                * (accuracy if y == sign else 1 - accuracy)
            )
            j = acts[z]
            query = int(j >= 2)
            a = ((j - 2) >> y) & 1 if query else j
            v += pr * np.array(
                [
                    a,
                    (a - 0.5) * (sign - 0.5),
                    (1 - a) * (1 - query),
                    (1 - a) * query,
                    a * (1 - query),
                    a * query,
                    query,
                    1,
                ]
            )
        plans.append(v)
    return np.round(plans, 12).T


A, fit, ea, la, eb, lb, query, double = plan_table()
slopes, groups = np.unique(A - 0.5, return_inverse=True)
groups = groups.ravel()
diff = slopes[:, None] - slopes
den = np.where(diff == 0, 1, diff)


def regions(y):
    """Taste interval where each plan is optimal."""
    best = np.full(len(slopes), -np.inf)
    np.maximum.at(best, groups, y)
    ids = np.full(len(slopes), len(A))
    np.minimum.at(
        ids, groups, np.where(best[groups] - y < 1e-13, np.arange(len(A)), len(A))
    )
    x = (best - best[:, None]) / den
    lo = np.maximum(-1, np.where(diff > 0, x, -1).max(1))
    hi = np.minimum(1, np.where(diff < 0, x, 1).min(1))
    return lo, np.maximum(lo, hi), ids


def outcome(p, f, r, b, alpha, beta=0, human=0.02):
    """A's profit, overlap, consumer utility (without V)."""
    intercept = (
        fit - A * (p - r) - r - f * (ea * 0.5 + la) - b * (eb * 0.5 + lb) - 0.01 * query
    )
    rev = A * (p - 1) + ea * (0.5 * f - 0.01) + la * (f - 0.05)
    result = np.zeros(3)
    for e, wt in ((human, 1 - alpha), (0.005, alpha)):
        if wt == 0:
            continue
        y = intercept - e * double
        lo, hi, ids = regions(y)
        mass = (hi - lo) * 0.5
        first = mass * (hi + lo) * 0.5
        if beta:
            k = np.pi
            mass += beta * (np.sin(k * hi) - np.sin(k * lo)) / (2 * k)

            def part(x):
                return beta * (x * np.sin(k * x) + np.cos(k * x) / k) / (2 * k)

            first += part(hi) - part(lo)
        result += wt * np.array(
            [mass @ rev[ids], mass @ double[ids], mass @ y[ids] + first @ slopes]
        )
    return result


def candidate(params):
    """Interior stationary point with fee closest to 0.13."""
    alpha, beta, human = params

    def gradient(z):
        p, f = z

        def value(x, y):
            return outcome(x, y, p, f, *params)[0]

        h = 1e-5
        return np.array(
            [value(p + h, f) - value(p - h, f), value(p, f + h) - value(p, f - h)]
        ) / (2 * h)

    price = 1 + 1 / (1 + beta)
    if alpha == 0 and human >= 0.25:
        return (price, 0.13)
    roots = []
    for f0 in (0.13, 0.08, 0.045, 0.16, 0.105, 0.02):
        sol = root(gradient, [price, f0])
        p, f = sol.x
        if (
            p > 0
            and 0.05 < f < 0.5
            and max(abs(sol.fun)) < 1e-7
            and outcome(p, f, p, f, *params)[1] > 1e-6
        ):
            roots.append((float(p), float(f)))
    if not roots:
        raise ValueError(params)
    return min(roots, key=lambda z: abs(z[1] - 0.13))


def check(params):
    p, f = candidate(params)
    baseline = outcome(p, f, p, f, *params)[0]

    @lru_cache(maxsize=None)
    def profit(a, b):
        return outcome(a, b, p, f, *params)[0]

    row = dict(zip(("alpha", "beta", "eH"), params))
    row.update(price=p, fee=f, profit=baseline)
    for capped in (False, True):

        def objective(z):
            a, b = z
            return -profit(float(a), float(min(a, b) if capped else b))

        bounds = [(0, p + 2), (0, 2)]
        points = [(p, f), (2.25, f)]
        points.extend(product(np.linspace(0, p + 2, 21), np.linspace(0, 2, 21)))
        for seed in (7, 29):
            result = differential_evolution(
                objective,
                bounds,
                seed=seed,
                popsize=12,
                maxiter=200,
                tol=1e-9,
                atol=1e-12,
            )
            points.append(result.x)
        best = min(points, key=objective)
        points.append(minimize(objective, best, bounds=bounds, method="Powell").x)
        a, b = min(points, key=objective)
        prefix = "capped_" if capped else ""
        gain = -objective((a, b)) - baseline
        row.update(
            {
                prefix + "gain": gain,
                prefix + "br_price": a,
                prefix + "br_fee": min(a, b) if capped else b,
                prefix + "rejected": bool(gain > 1e-7),
            }
        )
    return row


def adoption():
    original = candidate((0, 0, 0.02))
    base = outcome(*original, *original, 0)[2]
    rows = []
    for alpha in np.linspace(0, 1, 5):
        for kind, contract in [
            ("fixed", original),
            ("adjusted", candidate((alpha, 0, 0.02))),
        ]:
            profit, o, u = outcome(*contract, *contract, alpha)
            rows.append(
                dict(
                    alpha=alpha,
                    terms=kind,
                    p=contract[0],
                    fee=contract[1],
                    overlap=o,
                    gain_per_1000=1000 * (u - base),
                    profit=profit,
                )
            )
    save("table1", rows)
    print("Fraction offset:", 1 - rows[-1]["gain_per_1000"] / rows[-2]["gain_per_1000"])


def beliefs():
    rows = []
    for assumed in (0.55, 0.9):

        def values(acc):
            d, g, e, l, ee, ll, q, b = plan_table(acc)
            return d - 0.5, g - 0.05 * (e + ee) - 0.1 * (l + ll) - 0.01 * q - 0.005 * b

        a, y = values(assumed)
        actual, intercept = values(0.55)
        gain = -0.25  # E[|s|/2] for the best single booking
        for i, (slope, b) in enumerate(zip(a, y)):
            l, r = -1, 1
            for j, (other, c) in enumerate(zip(a, y)):
                if slope > other:
                    l = max(l, (c - b) / (slope - other))
                elif slope < other:
                    r = min(r, (c - b) / (slope - other))
                elif c > b or (c == b and j < i):
                    l = 2
            if r > l:
                gain += (r - l) / 2 * (actual[i] * (r + l) / 2 + intercept[i])
        rows.append(dict(actual=0.55, assumed=assumed, gain=gain))
    save("beliefs", rows)


def grid():
    from concurrent.futures import ProcessPoolExecutor

    cases = product(np.linspace(0, 1, 5), (-0.5, 0, 0.5), (0.02, 0.1, 0.3))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(check, cases))
    save("advance_search", rows)
    print("Rejected:", sum(r["rejected"] for r in rows))


if __name__ == "__main__":
    adoption()
    beliefs()
    grid()
