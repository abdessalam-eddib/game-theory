"""New York workshops and the candle example."""

from dataclasses import replace
from itertools import product
from functools import lru_cache
from collections import Counter
from statistics import median
import csv
from .model import ROOT, Market, Contract, solve, save

TIMES = [(504, 360), (96, 72), (72, 24), (24, 12)]
PAIRS = [(2, 4), (5, 16), (9, 14), (3, 11), (3, 18), (11, 18)]
READINGS = ["lower", "midpoint", "upper"]
SPECS = [
    "base",
    "beta_minus",
    "uniform",
    "weak_signals",
    "costly_query",
    "low_effort",
    "broad",
]


def read(name):
    with (ROOT / "data" / name).open() as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def fee(cell, reading):
    vals = list(map(float, cell.split(":")))
    return dict(lower=min(vals), midpoint=sum(vals) / len(vals), upper=max(vals))[
        reading
    ]


def parameters(spec, s):
    m = Market(L=s, sigma=0.5 * s, V=3 * s, beta=0.5, kappa=0.02 * s, c=0, KE=0, KL=0)
    updates = dict(
        base={},
        beta_minus=dict(beta=-0.5),
        uniform=dict(beta=0),
        weak_signals=dict(aE=0.6, aL=0.7),
        costly_query=dict(kappa=0.06 * s),
        low_effort={},
        broad=dict(L=2 * s),
    )
    return replace(m, **updates[spec]), (
        (0.02 if spec == "low_effort" else 0.06) * s,
        0.005 * s,
    )


@lru_cache(None)
def comparison(m, a, b, q, efforts):
    h, t = solve(m, (a, b), q, efforts)

    def extra(when):
        return sum(t[when + j] - h[when + j] for j in "AB")

    return dict(
        human=h["overlap"],
        ai=t["overlap"],
        delta_cs=t["cs"] - h["cs"],
        delta_w=t["welfare"] - h["welfare"],
        delta_early=extra("early"),
        delta_late=extra("late"),
        ai_query=t["query"],
        ai_wait=t["wait"],
    )


def simulate():
    providers = read("providers.csv")
    fees = read("policies.csv")
    assert providers.keys() == fees.keys()
    audit = []
    for field in ("price_type", "cash"):
        for key, n in Counter(row[field] for row in providers.values()).items():
            audit.append(dict(field=field, category=key, count=n))
    for record in audit:
        record["source"] = "provider rows"
    with (ROOT / "data/noncash_reported.csv").open() as f:
        for record in csv.DictReader(f):
            audit.append(dict(field="noncash", **record, source="reported aggregate"))
    save("table3", audit)
    save("table7", providers.values())
    print(
        "Median fixed price",
        median(
            float(r["price"]) for r in providers.values() if r["price_type"] == "fixed"
        ),
    )
    for name, pairs in [
        ("schedules", [(i, i) for i in range(1, 21)]),
        ("pairs", PAIRS),
    ]:
        rows = []
        for (i, j), spec, (early, late), q, reading in product(
            pairs, SPECS, TIMES, [0, 0.5, 0.9, 1], READINGS
        ):
            ids = [f"NYC{k:02}" for k in (i, j)]

            def contract(key):
                p = 1 if i == j else float(providers[key]["price"])
                return Contract(
                    p,
                    *(p * fee(fees[key][str(hour)], reading) for hour in (early, late)),
                )

            a, b = map(contract, ids)
            m, effort = parameters(spec, (a.price + b.price) / 2)
            rows.append(
                dict(
                    a=ids[0],
                    b=ids[1],
                    spec=spec,
                    early=early,
                    late=late,
                    q=q,
                    reading=reading,
                    **comparison(m, a, b, q, effort),
                )
            )
        save(name, rows)
        base = [r for r in rows if r["reading"] == "midpoint" and r["spec"] == "base"]
        if name == "schedules":
            counts = []
            for (early, late), q in product(TIMES, [0, 0.9, 1]):
                active = [
                    r["a"]
                    for r in base
                    if r["early"] == early and r["q"] == q and r["ai"] > 1e-9
                ]
                counts.append(
                    dict(
                        early=early,
                        late=late,
                        q=q,
                        count=len(active),
                        ids=" ".join(active),
                    )
                )
            save("table4", counts)
            summary = []
            for spec, (early, late), q, reading in product(
                SPECS, TIMES, [0, 0.5, 0.9, 1], READINGS
            ):
                active = [
                    r["a"]
                    for r in rows
                    if (r["spec"], r["early"], r["q"], r["reading"])
                    == (spec, early, q, reading)
                    and r["ai"] > 1e-9
                ]
                summary.append(
                    dict(
                        spec=spec,
                        early=early,
                        late=late,
                        q=q,
                        reading=reading,
                        count=len(active),
                        direct_only=sum(
                            providers[key]["evidence"] != "I" for key in active
                        ),
                    )
                )
            save("sensitivity", summary)
        else:
            save(
                "table5",
                [
                    r
                    for r in base
                    if r["a"] in ("NYC02", "NYC03")
                    and r["b"] in ("NYC04", "NYC18")
                    and (r["early"], r["q"]) in [(96, 0), (96, 0.9), (72, 0.9)]
                ],
            )


def candles():
    # Appendix J, separate dollar scale. The grid is reconstructed.
    rows = []
    for beta, human, accuracy, kappa, L, q, timing in product(
        [0.5, 0, -0.5],
        [3, 1.5, 6],
        [(0.7, 0.9), (0.6, 0.7), (0.8, 0.95)],
        [1, 0.5, 2],
        [60, 45, 90],
        [0, 0.25, 0.5, 0.75, 0.9, 1],
        ["both", "early", "neither"],
    ):
        m = Market(L, 30, 120, beta, *accuracy, kappa, c=0, KE=0, KL=0)
        a, b = [
            Contract(p, p if timing == "neither" else 0, 0 if timing == "both" else p)
            for p in (45, 60)
        ]
        result = comparison(m, a, b, q, (human, 0.25))
        slope = result["delta_late"]
        rows.append(
            dict(
                beta=beta,
                human_cost=human,
                aE=m.aE,
                aL=m.aL,
                kappa=kappa,
                L=L,
                q=q,
                timing=timing,
                **result,
                critical_KL=result["delta_w"] / slope if slope > 1e-10 else None,
            )
        )
    save("candle_grid", rows)
    save("appendix_j", rows[:18])


if __name__ == "__main__":
    simulate()
    candles()
