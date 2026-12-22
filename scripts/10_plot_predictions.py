"""Time series of actual vs predicted Saudi burn, and leave-one-year-out residuals.

  python scripts/10_plot_predictions.py

For each target (SA crude; SA crude + fuel oil) one figure, 3 panels:
  1. SPLIT: train 2009-2018 (dotted = fit), test 2019-2025 (solid, shaded)
  2. LOYO: every year predicted by a model fit on the other 16 years
  3. LOYO residual (actual - predicted) per month, with a 12-month running mean
Models: SEASON (no weather) and season + CDD (base picked on training data only).
Figures: figures/pred_<target>.png"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PRJ = Path(__file__).resolve().parents[1]
FIG = PRJ / "figures"
START, END, SPLIT_LAST_TRAIN = "2009-01-01", "2025-12-01", 2018

j = pd.read_csv(PRJ / "data" / "processed" / "jodi_gulf.csv", parse_dates=["TIME_PERIOD"])


def jodi(tab, prod, flow):
    return (j[(j.REF_AREA == "SA") & (j.TABLE == tab) & (j.ENERGY_PRODUCT == prod) &
              (j.FLOW_BREAKDOWN == flow) & (j.UNIT_MEASURE == "KBD")]
            .set_index("TIME_PERIOD")["OBS_VALUE"].sort_index())


crude = jodi("primary", "CRUDEOIL", "DIRECUSE")
fo = jodi("secondary", "RESFUEL", "TOTDEMO")
TARGETS = {"crude": crude, "crude+fueloil": crude + fo}

h = pd.read_csv(PRJ / "data" / "processed" / "humidity_indices_monthly.csv", parse_dates=["month"])
h = h[(h.country == "SA") & (h["index"] == "cdd_T")].copy()
h["value"] = h["value"] / h.month.dt.days_in_month                     # CDD per day
X_all = h.pivot(index="month", columns="base", values="value")
X_all.columns = [f"cdd_b{int(b)}" for b in X_all.columns]
CDD_SETTINGS = [[c] for c in X_all.columns]

MODELS = {"SEASON (no weather)": ("tab:blue", []),
          "season + CDD": ("tab:red", CDD_SETTINGS)}


def design(d, cols):
    parts = [pd.get_dummies(d["mon"]).reindex(columns=range(1, 13), fill_value=0).astype(float).values,
             d[["t"]].values]
    if cols:
        parts.append(d[cols].values)
    return np.hstack(parts)


def fit(tr, cols):
    coef, *_ = np.linalg.lstsq(design(tr, cols), tr["y"].values, rcond=None)
    return coef


def pick(tr, settings):
    if not settings:
        return []

    def r2(c):
        X = design(tr, c)
        res = tr["y"].values - X @ fit(tr, c)
        return 1 - res.var() / tr["y"].values.var()
    return max(settings, key=r2)


for tname, y in TARGETS.items():
    df = X_all.join(y.rename("y"), how="inner").loc[START:END].dropna()
    df["year"], df["mon"] = df.index.year, df.index.month
    df["t"] = (df.index.year - 2009) + (df.index.month - 1) / 12

    fig, axs = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
    for ax in axs[:2]:
        ax.plot(df.index, df.y, color="k", lw=1.6, label="JODI actual")

    for name, (color, settings) in MODELS.items():
        # split
        tr, te = df[df.year <= SPLIT_LAST_TRAIN], df[df.year > SPLIT_LAST_TRAIN]
        c = pick(tr, settings)
        coef = fit(tr, c)
        p_tr = pd.Series(design(tr, c) @ coef, index=tr.index)
        p_te = pd.Series(design(te, c) @ coef, index=te.index)
        mae = np.mean(np.abs(te.y - p_te))
        axs[0].plot(p_tr.index, p_tr, color=color, lw=1, ls=":")
        axs[0].plot(p_te.index, p_te, color=color, lw=1.6,
                    label=f"{name} {','.join(c)}  test MAE {mae:.0f}")
        # loyo
        pred = pd.Series(index=df.index, dtype=float)
        for yr in sorted(df.year.unique()):
            tr, te = df[df.year != yr], df[df.year == yr]
            c = pick(tr, settings)
            pred[te.index] = design(te, c) @ fit(tr, c)
        res = df.y - pred
        axs[1].plot(pred.index, pred, color=color, lw=1.2,
                    label=f"{name}  LOYO MAE {np.mean(np.abs(res)):.0f}")
        axs[2].plot(res.index, res, color=color, lw=0.8, alpha=0.6)
        axs[2].plot(res.index, res.rolling(12, center=True).mean(), color=color, lw=2.2,
                    label=f"{name}: monthly (thin), 12-month mean (thick)")

    axs[0].axvspan(pd.Timestamp(f"{SPLIT_LAST_TRAIN + 1}-01-01"), df.index[-1], color="gray", alpha=0.12)
    axs[0].set_title(f"SA {tname}: train 2009-2018 (dotted), test 2019-2025 (solid, shaded)")
    axs[1].set_title("Leave-one-year-out: each year predicted from the other 16 years")
    axs[2].axhline(0, color="k", lw=0.8)
    axs[2].set_title("Leave-one-year-out residual (actual - predicted); positive = burned more than predicted")
    for ax in axs:
        ax.set_ylabel("kb/d")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    out = FIG / f"pred_{tname.replace('+', '_')}.png"
    fig.savefig(out, dpi=150)
    print("saved", out)

plt.show()
