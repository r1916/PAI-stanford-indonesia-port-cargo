"""
PAI final project: lock in the October to December 2026 forecast.

Chosen model (after the practice months): model 3 + improvement 2.
  Each month, each series grows with chance
      sigma(w0 + w_series + w_last3 * share of its last 3 months that grew)
  The weights are the parameters, found by climbing the score with a small
  pull toward 0 (same settings as model3_practice.py).

Fitted on ALL data: January 2024 to September 2026 (the first 3 months drop
out because they have no 3 earlier months).

October 2026 uses the real results of July to September 2026.
November and December depend on months we don't know yet, so they come from
simulation: draw October's outcome for each series from its chance, update
the 3-month share, draw November, then December. Repeat many times and
count how often each series grew.

Also shows model 1 (smoothed growth rate, refitted on all data) for
comparison.

Needs: training_yoy.csv, test_yoy.csv, model3_practice.py in the same folder.
"""

import datetime
import numpy as np
import pandas as pd
import model3_practice as m

N_SIMULATIONS = 100_000
SEED = 2026


def inputs(series_names, last3, series_list):
    cols = [np.ones(len(series_names))]
    cols += [(np.asarray(series_names) == s).astype(float) for s in series_list[1:]]
    cols.append(np.asarray(last3, dtype=float))
    return np.column_stack(cols)


def main():
    df = pd.concat([pd.read_csv("training_yoy.csv"), pd.read_csv("test_yoy.csv")],
                   ignore_index=True)
    df["series"] = df["port"] + " " + df["direction"]
    df = df.sort_values(["series", "year", "month"]).reset_index(drop=True)
    df["last3_share"] = df.groupby("series")["grew"].transform(
        lambda s: s.shift(1).rolling(3).mean())

    series_list = sorted(df["series"].unique())
    fit = df.dropna(subset=["last3_share"])
    X = inputs(fit["series"].to_numpy(), fit["last3_share"].to_numpy(), series_list)
    w = m.fit_logistic(X, fit["grew"].to_numpy(dtype=float))

    # Last 3 known months (July to September 2026) for each series
    last = df[(df["year"] == 2026) & (df["month"].isin([7, 8, 9]))]
    history = {s: list(last[last["series"] == s].sort_values("month")["grew"])
               for s in series_list}

    rng = np.random.default_rng(SEED)
    names = np.array(series_list)
    hist = np.array([history[s] for s in series_list], dtype=float)   # 10 x 3
    hist = np.repeat(hist[None, :, :], N_SIMULATIONS, axis=0)         # sims x 10 x 3
    grew_count = {}
    for label in ["October 2026", "November 2026", "December 2026"]:
        share = hist[:, :, -3:].mean(axis=2)                           # sims x 10
        X_now = inputs(np.tile(names, N_SIMULATIONS), share.ravel(), series_list)
        p = m.sigma(X_now @ w).reshape(N_SIMULATIONS, len(names))
        draw = (rng.random(p.shape) < p).astype(float)
        grew_count[label] = draw.mean(axis=0)
        hist = np.concatenate([hist, draw[:, :, None]], axis=2)

    rates = (df.groupby("series")["grew"].sum() + 1) / (df.groupby("series")["grew"].count() + 2)

    out = pd.DataFrame({"series": series_list})
    for label, chances in grew_count.items():
        out[f"model3b {label}"] = chances.round(3)
    out["model1 (any month)"] = out["series"].map(rates).round(3)
    out["last 3 known (Jul,Aug,Sep 2026)"] = [",".join(str(int(v)) for v in history[s])
                                             for s in series_list]

    stamp = datetime.date.today().isoformat()
    print(f"Forecast locked on {stamp}. Chance each series grows year on year:\n")
    print(out.to_string(index=False))
    print("\nModel 3b parameters (weights):")
    print(f"  w0 {w[0]:+.2f}")
    for s, v in zip(series_list[1:], w[1:-1]):
        print(f"  series={s:24s} {v:+.2f}")
    print(f"  last3_share {w[-1]:+.2f}")

    out.insert(0, "locked_on", stamp)
    out.to_csv("forecast_oct_dec_2026.csv", index=False)
    print("\nSaved to forecast_oct_dec_2026.csv")


if __name__ == "__main__":
    main()
