"""
PAI final project: inter-island sea cargo at Indonesia's 5 main ports.

Step 3: build model 3 and compare it with model 1 on a practice exam.
Uses ONLY the training data (training_yoy.csv, January 2024 to September 2025).
The locked test set (October 2025 to September 2026) is not used here.

Model 1 (the guess): each series grows with chance theta_series.
    theta_series = (months grew + 1) / (months + 2)
    In plain words: one imagined month of growth and one imagined month of
    decline are added, so no chance can be 0% or 100%.

Model 3 (main model): each month, each series grows with chance
    sigma(w0 + w_series + w_prev * grew_last_month)
    (Calendar month was removed after the practice exam: with each month
    seen only once in the fit data, it made the model overconfident.)
    sigma is the logistic function. The weights w are the parameters.
    They are found by climbing the score (gradient ascent).

Score = log10 likelihood of what actually happened. Higher is better.

How to run:
    pip install pandas numpy
    python model3_practice.py
The file training_yoy.csv must be in the same folder as this script.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings (your decisions)
# ---------------------------------------------------------------------------
CSV_FILE = "training_yoy.csv"

# Fit on these months, then score on the practice months.
FIT_END = (2025, 3)          # fit: January 2024 to March 2025
PRACTICE_START = (2025, 4)   # practice: April 2025 to September 2025

# January 2024 has no "grew last month" (it would need December 2022 data).
# "drop": leave those 10 rows out.
# "fill": fill with each series' growth rate in the fit months.
FIRST_MONTH = "drop"

# Calendar month as an input. Removed (False) after the practice exam showed
# it made model 3 overconfident. Set to True to see the old version.
USE_MONTH = False

# Gradient ascent settings
STEP_SIZE = 0.1
STEPS = 5000
# A small pull toward 0 on every weight except w0. It stops weights from
# growing without limit when a category always grows or always shrinks.
# Set to 0 for plain gradient ascent.
PULL_TO_ZERO = 0.01


# ---------------------------------------------------------------------------
# 1. Load the data and add "grew last month"
# ---------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)
    df["series"] = df["port"] + " " + df["direction"]
    df["ym"] = list(zip(df["year"], df["month"]))
    df = df.sort_values(["series", "year", "month"]).reset_index(drop=True)
    df["grew_prev"] = df.groupby("series")["grew"].shift(1)
    return df


def is_fit(ym):
    return ym <= FIT_END


def is_practice(ym):
    return ym >= PRACTICE_START


# ---------------------------------------------------------------------------
# 2. Model 1: smoothed growth rate per series
# ---------------------------------------------------------------------------
def model1_rates(fit_rows):
    counts = fit_rows.groupby("series")["grew"].agg(["sum", "count"])
    return (counts["sum"] + 1) / (counts["count"] + 2)


# ---------------------------------------------------------------------------
# 3. Model 3: logistic regression, fitted by climbing the score
# ---------------------------------------------------------------------------
def make_inputs(rows, series_list, month_list):
    """Turn each row into numbers: 1 for w0, yes/no columns, grew_prev."""
    cols = {"w0": np.ones(len(rows))}
    # Drop the first category in each group; w0 stands in for it.
    for s in series_list[1:]:
        cols[f"series={s}"] = (rows["series"] == s).astype(float).to_numpy()
    if USE_MONTH:
        for m in month_list[1:]:
            cols[f"month={m}"] = (rows["month"] == m).astype(float).to_numpy()
    cols["grew_last_month"] = rows["grew_prev"].astype(float).to_numpy()
    X = np.column_stack(list(cols.values()))
    return X, list(cols.keys())


def sigma(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(X, y):
    w = np.zeros(X.shape[1])
    pull = np.full(X.shape[1], PULL_TO_ZERO)
    pull[0] = 0.0  # no pull on w0
    for _ in range(STEPS):
        p = sigma(X @ w)
        # Slope of the (natural log) likelihood, averaged per row
        slope = X.T @ (y - p) / len(y) - pull * w
        w = w + STEP_SIZE * slope
    return w


# ---------------------------------------------------------------------------
# 4. Scoring
# ---------------------------------------------------------------------------
def score_log10(p, y):
    """log10 likelihood of the outcomes. Higher is better."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log10(p) + (1 - y) * np.log10(1 - p)))


def average_gap(p, y, n_bins=5):
    """
    Calibration check. Group predictions into equal-width bins, then compare
    the average predicted chance with how often growth actually happened.
    Returns the average gap across bins, weighted by how many predictions
    fall in each bin. Check this matches the course's exact definition.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    rows, gaps, weights = [], [], []
    for b in range(n_bins):
        mask = which == b
        if mask.sum() == 0:
            continue
        pred = p[mask].mean()
        actual = y[mask].mean()
        gaps.append(abs(pred - actual))
        weights.append(mask.sum())
        rows.append((f"{edges[b]:.0%}-{edges[b+1]:.0%}", int(mask.sum()), pred, actual))
    return float(np.average(gaps, weights=weights)), rows


def describe(name, p, y):
    gap, rows = average_gap(p, y)
    print(f"\n{name}")
    print(f"  Score (log10 likelihood): {score_log10(p, y):.2f}")
    print(f"  Score per outcome:        {score_log10(p, y) / len(y):.3f}")
    print(f"  Average gap:              {gap:.1%}")
    print("  Bin        count  predicted  actual")
    for label, n, pred, actual in rows:
        print(f"  {label:9s}  {n:5d}  {pred:9.0%}  {actual:6.0%}")


# ---------------------------------------------------------------------------
# 5. Run the practice exam
# ---------------------------------------------------------------------------
def main():
    df = load_data(CSV_FILE)
    fit = df[df["ym"].apply(is_fit)].copy()
    practice = df[df["ym"].apply(is_practice)].copy()

    rates = model1_rates(fit)

    if FIRST_MONTH == "drop":
        fit = fit.dropna(subset=["grew_prev"])
    else:
        fit["grew_prev"] = fit["grew_prev"].fillna(fit["series"].map(rates))

    series_list = sorted(df["series"].unique())
    month_list = list(range(1, 13))

    X_fit, names = make_inputs(fit, series_list, month_list)
    y_fit = fit["grew"].to_numpy(dtype=float)
    w = fit_logistic(X_fit, y_fit)

    X_prac, _ = make_inputs(practice, series_list, month_list)
    y_prac = practice["grew"].to_numpy(dtype=float)

    p1 = practice["series"].map(rates).to_numpy()
    p3 = sigma(X_prac @ w)

    print(f"Fit months: {len(fit)} outcomes   Practice months: {len(practice)} outcomes")
    print(f"January 2024 handling: {FIRST_MONTH}")

    describe("Model 1 (guess: smoothed growth rate per series)", p1, y_prac)
    inputs = "series + month + grew last month" if USE_MONTH else "series + grew last month"
    describe(f"Model 3 (logistic regression: {inputs})", p3, y_prac)

    print("\nModel 3 parameters (weights):")
    for name, value in zip(names, w):
        print(f"  {name:32s} {value:+.2f}")

    out = practice[["port", "direction", "year", "month", "grew"]].copy()
    out["model1_chance"] = p1.round(3)
    out["model3_chance"] = p3.round(3)
    out.to_csv("practice_predictions.csv", index=False)
    print("\nSaved each practice prediction to practice_predictions.csv")


if __name__ == "__main__":
    main()
