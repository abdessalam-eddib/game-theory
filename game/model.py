"""Waiting game (Sections V and VI)."""

from dataclasses import dataclass
from itertools import product
from math import sin, cos, pi
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def save(name, rows):
    rows = list(rows)
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


@dataclass(frozen=True)
class Market:
    L: float = 1
    sigma: float = 1
    V: float = 5
    beta: float = 0
    aE: float = 0.7
    aL: float = 0.9
    kappa: float = 0.01
    c: float = 0.5
    KE: float = 0.005
    KL: float = 0.02


@dataclass(frozen=True)
class Contract:
    price: float
    early: float
    late: float


# rows are slope, intercept, then these
FIELDS = "dA dB earlyA earlyB lateA lateB query overlap wait".split()
A, B = 1, 2  # bit masks
SETS = (0, A, B, A | B)


def envelope(lines):
    """Upper envelope as (left breakpoint, row) pairs."""
    # ties go to the first plan
    best = {}
    for row in lines:
        key = round(float(row[0]), 12)
        if key not in best or row[1] > best[key][1] + 1e-12:
            best[key] = row
    hull = []
    for key in sorted(best):
        row = best[key]
        while hull:
            left, prev = hull[-1]
            cross = (prev[1] - row[1]) / (row[0] - prev[0])
            if cross > left + 1e-12:
                break
            hull.pop()
        hull.append((cross if hull else -float("inf"), row))
    return hull


def choose(curves):
    return envelope(row for curve in curves for _, row in curve)


def expect(weighted):
    """Weighted average of piecewise linear curves."""
    weighted = [(p, c) for p, c in weighted if p > 0]
    if len(weighted) == 1 and weighted[0][0] == 1:
        return weighted[0][1]
    current = sum(p * c[0][1] for p, c in weighted)
    changes = []
    for p, c in weighted:
        for (_, prev), (x, row) in zip(c, c[1:]):
            changes.append((x, p * (row - prev)))
    result = [(-float("inf"), current)]
    for x, delta in sorted(changes, key=lambda v: v[0]):
        current = current + delta
        if x - result[-1][0] < 1e-12:
            result.pop()
        result.append((x, current))
    return result


def shift(curve, cost=0, **events):
    extra = np.zeros(11)
    extra[1] = -cost
    for name, value in events.items():
        extra[2 + FIELDS.index(name)] = value
    return [(x, r + extra) for x, r in curve]


def moments(m, l, r):
    """Mass and first moment (unnormalized) of density (36) on [l, r]."""
    k = pi / m.L
    mass = (r - l) / (2 * m.L) + m.beta * (sin(k * r) - sin(k * l)) / (2 * pi)

    def primitive(x):
        return x * x / (4 * m.L) + m.beta * (x * sin(k * x) + cos(k * x) / k) / (2 * pi)

    return mass, primitive(r) - primitive(l)


def aggregate(m, contracts, curve):
    vals = np.zeros(11)
    for i, (x, row) in enumerate(curve):
        right = curve[i + 1][0] if i + 1 < len(curve) else m.L
        l, r = max(-m.L, x), min(m.L, right)
        if r <= l:
            continue
        mass, first = moments(m, l, r)
        vals += mass * row
        vals[1] += first * row[0]
    out = dict(zip(FIELDS, vals[2:]))
    out["cs"] = vals[1]
    for j, t in zip("AB", contracts):
        out["profit" + j] = (
            (t.price - m.c) * out["d" + j]
            + (t.early - m.KE) * out["early" + j]
            + (t.late - m.KL) * out["late" + j]
        )
    out["welfare"] = out["cs"] + out["profitA"] + out["profitB"]
    return out


def terminal(m, contracts, retained, mu, q):
    scenarios = []
    for available in SETS:
        # only draw availability for seats not already held
        if available & retained:
            continue
        probability = 1
        for j in (A, B):
            if not retained & j:
                probability *= q if available & j else 1 - q
        if not probability:
            continue
        lines = []
        for service in (0, A, B):
            if service and not (retained | available) & service:
                continue
            row = np.zeros(11)
            if service:
                row[0] = 0.5 if service == A else -0.5
                row[1] = m.V + mu * row[0] - contracts[service - 1].price
                row[1 + service] = 1
            for j in (A, B):
                if retained & j and j != service:
                    row[1] -= contracts[j - 1].late
                    row[5 + j] = 1
            lines.append(row)
        scenarios.append((probability, envelope(lines)))
    return expect(scenarios)


def booking_values(m, contracts, q):
    """Eqs. (37)-(40). E[shock | sign] = +-sigma/2."""
    if not 0 <= q <= 1:
        raise ValueError("q outside [0,1]")
    early = []
    for z in (-1, 1):
        # P(shock > 0 | z)
        prior = m.aE if z == 1 else 1 - m.aE
        means = []
        for y in (-1, 1):
            accuracy = m.aL if y == 1 else 1 - m.aL
            pos = prior * accuracy
            prob = pos + (1 - prior) * (1 - accuracy)
            if prob:
                means.append((prob, m.sigma * (pos / prob - 0.5)))
        continuation = {}
        for retained in SETS:
            direct = terminal(m, contracts, retained, m.sigma * (prior - 0.5), q)
            informed = expect(
                [(p, terminal(m, contracts, retained, mu, q)) for p, mu in means]
            )
            continuation[retained] = choose([direct, shift(informed, m.kappa, query=1)])
        values = []
        for booked in SETS:
            alternatives = []
            for retained in SETS:
                if retained & ~booked:
                    continue
                released = booked ^ retained
                a, b = bool(released & A), bool(released & B)
                cost = contracts[0].early * a + contracts[1].early * b
                alternatives.append(
                    shift(continuation[retained], cost, earlyA=a, earlyB=b)
                )
            values.append(choose(alternatives))
        early.append(values)
    return [expect([(0.5, x), (0.5, y)]) for x, y in zip(*early)]


def solve(m, contracts, q, efforts=(0.3, 0.005)):
    values = booking_values(m, contracts, q)
    single = choose([shift(values[0], wait=1), values[1], values[2]])
    return [
        aggregate(m, contracts, choose([single, shift(values[3], e, overlap=1)]))
        for e in efforts
    ]
