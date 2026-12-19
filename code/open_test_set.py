"""
PAI final project: open the locked test set ONCE.

Models are fixed before this runs (see model3_practice.py):
  Model 1 (guess): theta_series = (months grew + 1) / (months + 2)
  Model 3 (main):  sigma(w0 + w_series + w_prev * grew_last_month),
                   fitted by climbing the score with a small pull toward 0.
Both are fitted on ALL training months (January 2024 to September 2025),
then scored on the locked test set (October 2025 to September 2026).
"grew last month" for each test month is the real result of the month
before (rolling one-step-ahead). October 2025 uses September 2025.

Needs: training_yoy.csv and test_yoy.csv in the same folder,
and model3_practice.py (for the shared functions).
"""

import numpy as np
import pandas as pd
import model3_practice as m


def main():
    train = pd.read_csv("training_yoy.csv")
    test = pd.read_csv("test_yoy.csv")
    both = pd.concat([train, test], ignore_index=True)
    both["series"] = both["port"] + " " + both["direction"]
    both = both.sort_values(["series", "year", "month"]).reset_index(drop=True)
    both["grew_prev"] = both.groupby("series")["grew"].shift(1)
    both["ym"] = list(zip(both["year"], both["month"]))

    is_test = both["ym"] >= (2025, 10)
    tr = both[~is_test].copy()
    te = both[is_test].copy()

    # Model 1: rates from all 21 training months
    rates = m.model1_rates(tr)

    # Model 3: fit on training rows that have "grew last month"
    tr3 = tr.dropna(subset=["grew_prev"])
    series_list = sorted(both["series"].unique())
    X_tr, names = m.make_inputs(tr3, series_list, list(range(1, 13)))
    w = m.fit_logistic(X_tr, tr3["grew"].to_numpy(dtype=float))

    X_te, _ = m.make_inputs(te, series_list, list(range(1, 13)))
    y = te["grew"].to_numpy(dtype=float)
    p1 = te["series"].map(rates).to_numpy()
    p3 = m.sigma(X_te @ w)
    p0 = np.full(len(y), 0.5)

    print(f"Locked test set: {len(y)} outcomes (October 2025 to September 2026)")
    print(f"Share that grew: {y.mean():.0%}")
    m.describe("Coin flip (50% for everything)", p0, y)
    m.describe("Model 1 (guess)", p1, y)
    m.describe("Model 3 (main model)", p3, y)

    te = te.assign(model1_chance=p1.round(3), model3_chance=p3.round(3))
    by_series = te.groupby("series").agg(
        months=("grew", "size"),
        grew=("grew", "sum"),
        model1=("model1_chance", "mean"),
        model3=("model3_chance", "mean"),
    )
    by_series["actual_rate"] = by_series["grew"] / by_series["months"]
    print("\nBy series (test set):")
    print(by_series.round(2).to_string())

    te[["port", "direction", "year", "month", "grew", "model1_chance",
        "model3_chance"]].to_csv("test_predictions.csv", index=False)
    print("\nSaved each test prediction to test_predictions.csv")


if __name__ == "__main__":
    main()
