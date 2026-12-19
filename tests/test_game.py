import csv
from fractions import Fraction
import unittest
import numpy as np
from game import advance, exact, theory
from game.model import Market, Contract, solve, moments, RESULTS
from game.menus import mix
from game.nyc import comparison


class ModelTests(unittest.TestCase):
    def test_width(self):
        cost = np.linspace(0, 0.25, 101)
        w = theory.width(cost)
        np.testing.assert_allclose(theory.h0(w), cost, atol=1e-12)
        self.assertTrue(np.all(np.diff(w) < 0))
        self.assertAlmostEqual(w[0], np.sqrt(5) - 2)
        efficient = theory.welfare(1 - 2 * np.sqrt(cost), cost)
        self.assertTrue(np.all(theory.welfare(w, cost) <= efficient + 1e-12))

    def test_moments(self):
        for beta in [-0.5, 0, 0.5]:
            p, u = moments(Market(L=3, beta=beta), -3, 3)
            self.assertAlmostEqual(p, 1)
            self.assertAlmostEqual(u, 0)

    def test_exact_deviation(self):
        self.assertEqual(len(list(exact.plans(Fraction(0)))), 38)
        before, x = exact.evaluate(Fraction(0))
        after, y = exact.evaluate(Fraction(1, 10))
        self.assertEqual(
            [r["right"] for r in after[:-1]],
            list(map(Fraction, ["-49/165", "-37/170", "14/85", "107/330"])),
        )
        self.assertEqual(y["profit"] - x["profit"], Fraction(2429, 149600))
        self.assertEqual(x["demand"], y["demand"])

    def test_solvers_agree(self):
        # q = 0 and everyone consumes, so this is the 38-plan game
        for beta in [-0.5, 0, 0.5]:
            m = Market(c=1, KE=0.01, KL=0.05, beta=beta)
            for p, f, r, b in [
                (2, 0.128, 2, 0.128),
                (2.05, 0.08, 1.97, 0.12),
                (1.8, 0.15, 2, 0.1),
            ]:
                contracts = Contract(p, f / 2, f), Contract(r, b / 2, b)
                result = solve(m, contracts, 0, (0.02, 0.005))
                for alpha, row in enumerate(result):
                    ref = advance.outcome(p, f, r, b, alpha, beta)
                    got = [row["profitA"], row["overlap"], row["cs"] - m.V]
                    np.testing.assert_allclose(got, ref, atol=1e-10)

    def test_adoption(self):
        original = advance.candidate((0, 0, 0.02))
        new = advance.candidate((1, 0, 0.02))
        base = advance.outcome(*original, *original, 0)[2]
        fixed = advance.outcome(*original, *original, 1)[2]
        adjusted = advance.outcome(*new, *new, 1)[2]
        self.assertAlmostEqual(
            1 - (adjusted - base) / (fixed - base), 0.7036561, places=6
        )

    def test_waiting(self):
        for row in solve(Market(), [Contract(1.5, 0, 0)] * 2, 1):
            self.assertAlmostEqual(row["wait"], 1)
            self.assertAlmostEqual(row["overlap"], 0)
        for row in solve(Market(), [Contract(20, 1, 1)] * 2, 0.7):
            self.assertAlmostEqual(row["cs"], 0)
            self.assertAlmostEqual(row["dA"] + row["dB"], 0)

    def test_resource_costs(self):
        contracts = (Contract(1.5, 0, 0),) * 2
        x = solve(Market(KE=0, KL=0), contracts, 0.75)[1]
        y = solve(Market(KE=0.1, KL=0.2), contracts, 0.75)[1]
        self.assertAlmostEqual(x["cs"], y["cs"])
        self.assertAlmostEqual(
            x["welfare"] - y["welfare"],
            0.1 * (y["earlyA"] + y["earlyB"]) + 0.2 * (y["lateA"] + y["lateB"]),
        )

    def test_break_even(self):
        change = comparison(
            Market(60, 30, 120, 0.5, kappa=1, c=0, KE=0, KL=0),
            Contract(45, 0, 0),
            Contract(60, 0, 0),
            0.9,
            (3, 0.25),
        )
        self.assertAlmostEqual(
            change["delta_w"] / change["delta_late"], 0.4305918, places=6
        )

    def test_menu_deviations(self):
        with (RESULTS / "menus.csv").open() as f:
            menus = list(csv.DictReader(f))
        with (RESULTS / "table2.csv").open() as f:
            cases = list(csv.DictReader(f))
        self.assertEqual(len(cases), 9)
        for row in cases:
            q, alpha = float(row["q"]), float(row["alpha"])
            a = float(row["price"]), float(row["late_fee"])
            choices = [
                (float(r["price"]), float(r["fee"]))
                for r in menus
                if float(r["q"]) == q
            ]
            self.assertIn(a, choices)
            for key in ("profitA", "profitB"):
                base = mix(q, a, a, alpha, key)
                for b in choices:
                    pair = (a, b) if key == "profitB" else (b, a)
                    self.assertLessEqual(mix(q, *pair, alpha, key) - base, 1e-9)


if __name__ == "__main__":
    unittest.main()
