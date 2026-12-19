"""Analytical equilibria, normalized to h = 1 or sigma = 1."""

import numpy as np
from .model import save


def h0(u):
    return (1 - u) ** 2 / 4 - u * (1 - u) / (1 + u)


def width(cost):
    """Solve h0(w) = cost by bisection."""
    cost = np.asarray(cost)
    if np.any((cost < 0) | (cost > 0.25)):
        raise ValueError("Use normalized cost in [0, 1/4]")
    lo = np.zeros_like(cost, dtype=float)
    hi = lo + np.sqrt(5) - 2
    for _ in range(60):
        mid = (lo + hi) / 2
        above = h0(mid) > cost
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return np.where(cost == 0.25, 0, (lo + hi) / 2)


def welfare(w, k):
    return (1 - (1 - w) ** 3) / 12 - k * w


def main():
    rows = []
    for K, tau, L in [
        (0, 0, 1),
        (0.02, 1 / 150, 2.25),
        (0.02, 0.01 + 399 / 4400, 2.25),
    ]:
        w = float(width(K + tau))
        fee = (1 - w) ** 2 / 4 - tau
        A = (1 - w) / 2
        B = (1 - 2 * w - w * w) / (1 + w) ** 2
        rows.append(
            dict(
                K=K,
                tau=tau,
                L=L,
                fee=fee,
                width=w,
                ai_overlap=w / L,
                capture=B / (A + B),
            )
        )
    save("analytical", rows)
    V, S, p, kappa = 12, 2.5, 3.25, 399 / 4400
    guarantee = V - S / 2 - p
    q0 = 1 - np.sqrt(1 - guarantee / (V + (S + 1) / 2))
    save(
        "waiting_bounds",
        [
            dict(
                q=q,
                guarantee=guarantee,
                basic=(2 * q - q * q) * (V + (S + 1) / 2),
                sharper=(2 * q - q * q) * V + q * q * S / 2,
                query_bound=q / 4,
                query_cost=kappa,
            )
            for q in [0.30, q0, 4 * kappa]
        ],
    )


if __name__ == "__main__":
    main()
