"""Regenerate the bundled validation and test results."""
from pathlib import Path

import pandas as pd

from study import GEOMETRIES, SIGNALS, run_classification, run_regression

if __name__ == "__main__":
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    classification = [
        run_classification(geometry, 160, prevalence, .05, 5)[0]
        for geometry in GEOMETRIES for prevalence in (.5, .1)
    ]
    pd.concat(classification).to_csv(out / "classification.csv", index=False)

    scores, degrees = [], []
    for signal in SIGNALS:
        for size in (24, 48, 120, 240):
            for noise in (.2, .5):
                runs, sweep, _ = run_regression(signal, size, noise, 14, 5)
                scores.append(runs)
                degrees.append(sweep)
    pd.concat(scores).to_csv(out / "regression.csv", index=False)
    pd.concat(degrees).to_csv(out / "degree-sweep.csv", index=False)
    print("Saved classification, regression and degree-sweep results.")
