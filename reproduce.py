"""Run all experiments, or just one."""

import argparse

from game import advance, checks, exact, figures, menus, nyc, theory


def examples():
    theory.main()
    exact.main()
    advance.adoption()
    advance.beliefs()
    checks.main()


def policies():
    nyc.simulate()
    nyc.candles()


TASKS = {
    "figures": figures.main,
    "examples": examples,
    "advance": advance.grid,
    "menus": menus.main,
    "nyc": policies,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=["all", *TASKS], default="all")
    task = parser.parse_args().task
    for name, fn in TASKS.items():
        if task in ("all", name):
            print("Running", name, flush=True)
            fn()
