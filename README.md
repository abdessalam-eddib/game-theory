# When AI Manages Reservations
### Competition, Learning, and the Option to Wait

Abdessalam Ed-dib · NYU Tandon · ECE-GY 6263 Game Theory · Fall 2026

Two workshops meet at the same time. You can book both today, find out later which one you prefer, and cancel the other. The report looks at what that option is worth, and how much of the saving from cheaper booking management the workshops can take back through cancellation fees.

This repo has the code for the figures and tables. Some inputs are reconstructed.

![Order of decisions](figures/timeline.png)

## Running it

Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. `reproduce.py` overwrites `results/` and `figures/`.

To run one part:

| Command | Output |
|---|---|
| `python reproduce.py figures` | Figures 1–7 in PDF and PNG |
| `python reproduce.py examples` | Table I, the fixed-contract calculation for Table II, Table VI, waiting bounds, belief errors and Monte Carlo checks |
| `python reproduce.py advance` | All 45 advance-booking cases, with and without a cap on fees |
| `python reproduce.py menus` | Table II, nine finite games, saved menus and a check at the paper's fees |
| `python reproduce.py nyc` | Tables III–V and VII, the policy sensitivity runs and the candle example |

## Results

[Table I](results/table1.csv): at full adoption, the gain per 1,000 consumers is 1.709 at the original contracts and 0.507 once contracts adjust, so about 70.4% is offset. These are candidate contracts in the continuous game.

[Table II](results/table2.csv): equilibria from the menu search. [reported_menu_check.csv](results/reported_menu_check.csv) adds the paper's rounded contracts to the menus and tests all unilateral deviations at full adoption.

[Table V](results/table5.csv): model predictions for two pairs of New York workshops. The `human` and `ai` columns are the shares booking twice.

## Trying other contracts

Overlap and consumer surplus gain when both refunds expire between the two decisions:

```python
from game.model import Contract, Market, solve

market = Market(L=52.5, sigma=26.25, V=157.5, beta=0.5,
                kappa=1.05, c=0, KE=0, KL=0)
offers = (Contract(45, 0, 45), Contract(60, 0, 60))
for q in (0, 0.9, 1):
    human, ai = solve(market, offers, q, efforts=(3.15, 0.2625))
    print(q, round(ai["overlap"], 4), round(ai["cs"] - human["cs"], 4))
```

`Contract` takes the price, early fee and late fee. With both late fees at zero the tickets are fully refundable.

## Code

- [theory.py](game/theory.py): equilibrium overlap width
- [advance.py](game/advance.py): advance-booking game (38 plans) and deviation search
- [model.py](game/model.py): waiting game, solved by backward induction
- [menus.py](game/menus.py): finite contract games
- [exact.py](game/exact.py): Appendix E in exact fractions
- [nyc.py](game/nyc.py): New York workshops
- [checks.py](game/checks.py): Monte Carlo checks
- [figures.py](game/figures.py): figures
