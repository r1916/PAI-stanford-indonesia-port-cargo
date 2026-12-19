"""
PAI final project: try 3 improvements on the PRACTICE months only.

These ideas came from seeing the locked test set results, so the test set
is NOT used to judge them. They are compared on the practice months
(fit January 2024 to March 2025, practice April to September 2025).
The winner's real test is October 2026.

Improvement 1: "share of all 10 series that grew last month"
               (catches a strong or weak month across all ports)
Improvement 2: "share of this series' last 3 months that grew"
               (longer momentum than just last month)
Improvement 3: Normal model on the growth percentage. For each series,
               growth % ~ Normal(mu, sigma), with mu and sigma from the
               fit months (maximum likelihood). Chance of growth is the
               chance the Normal is above 0.

Needs: training_yoy.csv and model3_practice.py in the same folder.
"""

import math
import numpy as np
import pandas as pd
import model3_practice as m


def add_inputs(df):
    """Add the inputs the improvements need. Uses only earlier months."""
    df = df.sort_values(["series", "year", "month"]).reset_index(drop=True)
    g = df.groupby("series")["grew"]
    df["grew_prev"] = g.shift(1)
    # Improvement 2: share of the last 3 months that grew (needs 3 months)
    df["last3_share"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
    # Improvement 1: share of all series that grew last month
    month_share = df.groupby(["year", "month"])["grew"].mean()
    order = sorted(month_share.index)
    prev_share = {order[i]: month_share[order[i - 1]] for i in range(1, len(order))}
    df["all_share_prev"] = [prev_share.get((y, mo), np.nan)
                            for y, mo in zip(df["year"], df["month"])]
    return df


def inputs(rows, series_list, extra):
    cols = [np.ones(len(rows))]
    cols += [(rows["series"] == s).astype(float).to_numpy() for s in series_list[1:]]
    for name in extra:
        cols.append(rows[name].astype(float).to_numpy())
    return np.column_stack(cols)


def normal_chance(fit, rows):
    """Improvement 3: P(growth % > 0) under a Normal fitted per series."""
    stats = fit.groupby("series")["yoy_pct"].agg(["mean", "std"])
    out = []
    for s in rows["series"]:
        mu, sd = stats.loc[s, "mean"], stats.loc[s, "std"]
        z = (0 - mu) / sd
        out.append(1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))
    return np.clip(np.array(out), 0.001, 0.999)


def main():
    df = pd.read_csv("training_yoy.csv")
    df["series"] = df["port"] + " " + df["direction"]
    df = add_inputs(df)
    df["ym"] = list(zip(df["year"], df["month"]))
    fit = df[df["ym"].apply(m.is_fit)]
    prac = df[df["ym"].apply(m.is_practice)]
    y = prac["grew"].to_numpy(dtype=float)
    series_list = sorted(df["series"].unique())

    results = [("Coin flip", np.full(len(y), 0.5)),
               ("Model 1 (guess)", prac["series"].map(m.model1_rates(fit)).to_numpy())]

    versions = [
        ("Model 3 (current: grew last month)", ["grew_prev"]),
        ("Model 3 + improvement 1", ["grew_prev", "all_share_prev"]),
        ("Model 3 + improvement 2", ["last3_share"]),
        ("Model 3 + improvements 1 and 2", ["last3_share", "all_share_prev"]),
    ]
    for name, extra in versions:
        f = fit.dropna(subset=extra)
        w = m.fit_logistic(inputs(f, series_list, extra), f["grew"].to_numpy(dtype=float))
        p = m.sigma(inputs(prac, series_list, extra) @ w)
        results.append((f"{name} [fit rows {len(f)}]", p))

    results.append(("Improvement 3 (Normal model)", normal_chance(fit, prac)))

    print(f"Practice months: {len(y)} outcomes. Score = log10 likelihood, higher is better.\n")
    print(f"{'Model':58s} {'Score':>7s} {'Per outcome':>12s} {'Avg gap':>8s}")
    for name, p in results:
        s = m.score_log10(p, y)
        gap, _ = m.average_gap(p, y)
        print(f"{name:58s} {s:7.2f} {s / len(y):12.3f} {gap:8.1%}")


if __name__ == "__main__":
    main()
