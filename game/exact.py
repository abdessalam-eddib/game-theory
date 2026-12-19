"""Appendix E in exact fractions."""

from fractions import Fraction as F
from itertools import product
from .model import save


def plans(fee):
    # P(A), intercept (up to a constant), early/late cancellations at A, overlap, label
    # slope is P(A) - 1/2
    yield 0, 0, 0, 0, 0, "Single B"
    yield 1, 0, 0, 0, 0, "Single A"
    for pair in product(range(6), repeat=2):
        d = ea = la = 0
        b = -F(1, 200)
        for t, z, y in product([0, 1], repeat=3):
            prob = F((7 if z == t else 3) * (9 if y == t else 1), 200)
            a = pair[z]
            q = a >= 2
            keep = ((a - 2) >> y) & 1 if q else a
            d += prob * keep
            ea += prob * (1 - keep) * (1 - q)
            la += prob * (1 - keep) * q
            b += prob * (F((2 * keep - 1) * (2 * t - 1), 4) - F(q, 100))
        yield d, b - fee * (ea / 2 + la), ea, la, 1, "".join(
            "E" if a < 2 else "Q" for a in pair
        )


def evaluate(fee):
    lines = list(plans(fee))
    out = [0] * 4
    rows = []
    for d, b, ea, la, k, policy in lines:
        left, right = F(-1), F(1)
        for d1, b1, *_ in lines:
            if d > d1:
                left = max(left, F(b1 - b, d - d1))
            elif d < d1:
                right = min(right, F(b1 - b, d - d1))
            elif b1 > b:
                left = 2
        if right <= left:
            continue
        rows.append(dict(fee=fee, policy=policy, left=left, right=right))
        out = [x + (right - left) * v / 2 for x, v in zip(out, [d, ea, la, k])]
    assert sum(r["right"] - r["left"] for r in rows) == 2
    d, ea, la, k = out
    profit = d + (fee / 2 - F(1, 100)) * ea + (fee - F(1, 20)) * la
    return sorted(rows, key=lambda r: r["left"]), dict(
        fee=fee, demand=d, early=ea, late=la, overlap=k, profit=profit
    )


def main():
    before, x = evaluate(F(0))
    after, y = evaluate(F(1, 10))
    save("table6", before + after)
    save("appendix_e", [x, y])
    print("Deviation gain:", y["profit"] - x["profit"])


if __name__ == "__main__":
    main()
