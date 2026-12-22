"""Baseline model for Saudi crude burn (JODI crude direct use, kb/d) from CDD.
Method step 3. 2009-01 to 2025-12 (2026 left out: war).

  python scripts/07_baseline_model.py

Models (all least squares, all with a linear time trend):
  CLIM        burn ~ month-of-year means only (no trend, no weather): the naive benchmark
  SEASON      burn ~ month-of-year + trend               (seasonality, no weather)
  CDD_b       burn ~ CDD per day (base b) + trend          (weather only explains the season)
  SEASON+CDD  burn ~ month-of-year + CDD per day + trend   (weather explains departures
                                                            from the usual month)
CDD is used per day (monthly CDD / days in month) because burn is a rate in kb/d.

Two out-of-sample tests, errors in kb/d:
  LOYO    leave one year out: fit on all other years, predict the held-out year (17 folds)
  SPLIT   train 2009-2018, test 2019-2025 (what a model built in 2018 would have done)
Figures: figures/baseline_split.png, figures/baseline_loyo_residuals.png"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRJ = Path(__file__).resolve().parents[1]
FIG = PRJ / "figures"
FIG.mkdir(exist_ok=True)
START, END = "2009-01-01", "2025-12-01"
SPLIT_LAST_TRAIN = 2018

# ---- data ----
jodi = pd.read_csv(PRJ / "data" / "processed" / "jodi_gulf.csv", parse_dates=["TIME_PERIOD"])
burn = (jodi[(jodi.REF_AREA == "SA") & (jodi.ENERGY_PRODUCT == "CRUDEOIL") &
             (jodi.FLOW_BREAKDOWN == "DIRECUSE") & (jodi.UNIT_MEASURE == "KBD")]
        .set_index("TIME_PERIOD")["OBS_VALUE"].sort_index())
cdd = pd.read_csv(PRJ / "data" / "processed" / "cdd_monthly.csv", parse_dates=["month"])
cdd = cdd[cdd.country == "SA"].pivot(index="month", columns="base_C", values="cdd")
cdd = cdd.div(cdd.index.days_in_month, axis=0)                     # CDD per day
BASES = list(cdd.columns)

df = pd.DataFrame({"burn": burn}).join(cdd.add_prefix("cdd")).loc[START:END].dropna()
df["year"] = df.index.year
df["mon"] = df.index.month
df["t"] = (df.index.year - 2009) + (df.index.month - 1) / 12
print(f"{len(df)} months, {df.index[0]:%Y-%m} to {df.index[-1]:%Y-%m}, bases {BASES}")


def design(d, model):
    cols = []
    if model == "CLIM" or model.startswith("SEASON"):
        cols.append(pd.get_dummies(d["mon"], prefix="m").reindex(
            columns=[f"m_{i}" for i in range(1, 13)], fill_value=0).astype(float))
    else:
        cols.append(pd.DataFrame({"const": 1.0}, index=d.index))
    if model != "CLIM":
        cols.append(d[["t"]])
    if "CDD" in model:
        b = model.split("_")[-1]
        cols.append(d[[f"cdd{b}"]])
    return pd.concat(cols, axis=1).values


def fit_predict(train, test, model):
    X, y = design(train, model), train["burn"].values
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return design(test, model) @ coef


MODELS = ["CLIM", "SEASON"] + [f"CDD_{b}" for b in BASES] + [f"SEASON+CDD_{b}" for b in BASES]


def scores(err, idx):
    summer = idx.month.isin([6, 7, 8])
    return {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAE_JJA": np.mean(np.abs(err[summer]))}


rows, loyo_pred, split_pred = [], {}, {}
for model in MODELS:
    # leave one year out
    pred = pd.Series(index=df.index, dtype=float)
    for y in sorted(df.year.unique()):
        tr, te = df[df.year != y], df[df.year == y]
        pred[te.index] = fit_predict(tr, te, model)
    loyo_pred[model] = pred
    s1 = scores((df.burn - pred).values, df.index)
    # time split
    tr, te = df[df.year <= SPLIT_LAST_TRAIN], df[df.year > SPLIT_LAST_TRAIN]
    p2 = pd.Series(fit_predict(tr, te, model), index=te.index)
    split_pred[model] = (pd.Series(fit_predict(tr, tr, model), index=tr.index), p2)
    s2 = scores((te.burn - p2).values, te.index)
    rows.append({"model": model, **{f"LOYO_{k}": v for k, v in s1.items()},
                 **{f"SPLIT_{k}": v for k, v in s2.items()}})

res = pd.DataFrame(rows).set_index("model")
print("\nOut-of-sample error (kb/d). Burn std over 2009-2025:", f"{df.burn.std():.0f}")
print(res.round(0).to_string())

best = res["LOYO_MAE"].idxmin()
print(f"\nBest by LOYO MAE: {best}")
for name in ["CLIM", "SEASON", best]:
    gain = 1 - res.loc[best, "LOYO_MAE"] / res.loc[name, "LOYO_MAE"]
    if name != best:
        print(f"  {best} vs {name}: LOYO MAE {gain:+.0%}")

# in-sample coefficients of the best model on all data
X = design(df, best)
coef, *_ = np.linalg.lstsq(X, df.burn.values, rcond=None)
print(f"\n{best} fit on all 2009-2025 data: trend {coef[-2 if 'CDD' in best else -1]:+.1f} kb/d per year"
      + (f", CDD {coef[-1]:+.1f} kb/d per (degree-day per day)" if "CDD" in best else ""))

# per-year LOYO errors for SEASON vs best
yr = pd.DataFrame({
    "SEASON": (df.burn - loyo_pred["SEASON"]).groupby(df.year).mean(),
    best: (df.burn - loyo_pred[best]).groupby(df.year).mean(),
})
print("\nMean LOYO residual by year (actual - predicted, kb/d):")
print(yr.round(0).T.to_string())

# ---- figures ----
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(df.index, df.burn, color="k", lw=1.5, label="JODI actual")
for name, c in [("SEASON", "tab:blue"), (best, "tab:red")]:
    fit_tr, fit_te = split_pred[name]
    ax.plot(fit_tr.index, fit_tr, color=c, lw=1, ls=":")
    ax.plot(fit_te.index, fit_te, color=c, lw=1.5,
            label=f"{name} (test MAE {res.loc[name, 'SPLIT_MAE']:.0f} kb/d)")
ax.axvspan(pd.Timestamp(f"{SPLIT_LAST_TRAIN + 1}-01-01"), df.index[-1], color="gray", alpha=0.12)
ax.text(pd.Timestamp(f"{SPLIT_LAST_TRAIN + 1}-03-01"), df.burn.max(), "test (not used in fit)", fontsize=9)
ax.set_ylabel("Crude direct use (kb/d)")
ax.set_title("Saudi crude burn: train 2009-2018, test 2019-2025")
ax.legend()
plt.tight_layout()
fig.savefig(FIG / "baseline_split.png", dpi=150)

fig, ax = plt.subplots(figsize=(12, 4))
yr.plot.bar(ax=ax, width=0.8)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("Mean residual (kb/d)")
ax.set_title("Leave-one-year-out residual by year (positive = burned more than predicted)")
plt.tight_layout()
fig.savefig(FIG / "baseline_loyo_residuals.png", dpi=150)
print(f"\nfigures saved: {FIG / 'baseline_split.png'}, {FIG / 'baseline_loyo_residuals.png'}")

# ---- diagnostic: is there a weather signal once the year level and season are removed? ----
# burn ~ year fixed effects + month fixed effects + CDD per day. The fixed effects soak up
# fuel-mix and policy shifts (year) and the normal season (month), so the CDD coefficient
# measures only "hotter or cooler than usual for that month, within that year".
# In-sample only: year fixed effects cannot forecast; this tests whether the signal exists.
import statsmodels.formula.api as smf
print("\nDiagnostic (in-sample): burn ~ C(year) + C(mon) + CDD per day")
for b in BASES:
    m = smf.ols(f"burn ~ C(year) + C(mon) + cdd{b}", data=df).fit()
    lo, hi = m.conf_int().loc[f"cdd{b}"]
    print(f"  base {b}: CDD coef {m.params[f'cdd{b}']:+6.1f} kb/d per (degree-day/day), "
          f"95% CI [{lo:+.1f}, {hi:+.1f}], p={m.pvalues[f'cdd{b}']:.3f}, R2 {m.rsquared:.2f}")
anom = df[f"cdd{BASES[-1]}"] - df.groupby("mon")[f"cdd{BASES[-1]}"].transform("mean")
print(f"  for scale: std of CDD-per-day anomaly (base {BASES[-1]}) "
      f"all months {anom.std():.2f}, JJA {anom[df.mon.isin([6, 7, 8])].std():.2f}")
