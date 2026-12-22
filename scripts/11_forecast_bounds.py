"""Step 5a: how much could a weather forecast help? Bounds and a persistence forecast,
using only ERA5. 2009-2025, Saudi Arabia.

  python scripts/11_forecast_bounds.py

The burn model is the best one so far: burn ~ month-of-year + trend + CDD per day,
fit with OBSERVED ERA5 CDD on the training years (base picked on training data only).
At prediction time the CDD input is swapped for:
  PERFECT      observed ERA5 CDD of the target month (ceiling: no forecast can beat it)
  CLIMATOLOGY  normal CDD for that calendar month: per-month linear trend fitted on
               1991 up to the year before the target month (floor: no weather information)
  PERSIST_L    climatology + damped anomaly of the last observed month.
               Lead L: forecast for month m issued at the start of month m-L+1, so the
               last observed month is m-L. Damping factor fitted on training years.
               (L=1: same month, L=2: month-ahead, L=3: two months ahead)
Also SEASON (no weather term at all) for reference.

Tests: LOYO and SPLIT (train 2009-2018, test 2019-2025), MAE in kb/d, all months and JJA.
'gap closed' = (MAE_climatology - MAE_x) / (MAE_climatology - MAE_perfect)."""
from pathlib import Path
import numpy as np
import pandas as pd

PRJ = Path(__file__).resolve().parents[1]
START, END, SPLIT_LAST_TRAIN = "2009-01-01", "2025-12-01", 2018
LEADS = [1, 2, 3]

# ---------------- targets ----------------
j = pd.read_csv(PRJ / "data" / "processed" / "jodi_gulf.csv", parse_dates=["TIME_PERIOD"])


def jodi(tab, prod, flow):
    return (j[(j.REF_AREA == "SA") & (j.TABLE == tab) & (j.ENERGY_PRODUCT == prod) &
              (j.FLOW_BREAKDOWN == flow) & (j.UNIT_MEASURE == "KBD")]
            .set_index("TIME_PERIOD")["OBS_VALUE"].sort_index())


crude = jodi("primary", "CRUDEOIL", "DIRECUSE")
fo = jodi("secondary", "RESFUEL", "TOTDEMO")
TARGETS = {"crude": crude, "crude+fueloil": crude + fo}

# ---------------- observed CDD per day, all bases, 1991 onward ----------------
h = pd.read_csv(PRJ / "data" / "processed" / "humidity_indices_monthly.csv", parse_dates=["month"])
h = h[(h.country == "SA") & (h["index"] == "cdd_T")].copy()
h["value"] = h["value"] / h.month.dt.days_in_month
OBS = h.pivot(index="month", columns="base", values="value")
OBS.columns = [int(b) for b in OBS.columns]
BASES = list(OBS.columns)


def climatology(series):
    """Real-time normal: for each month, linear trend over the same calendar month,
    fitted on 1991 .. year before. Returns a Series on the same index."""
    out = pd.Series(index=series.index, dtype=float)
    for ts in series.index:
        past = series[(series.index.month == ts.month) & (series.index.year < ts.year)]
        if len(past) < 10:
            continue
        a, b = np.polyfit(past.index.year, past.values, 1)
        out[ts] = a * ts.year + b
    return out


print("building real-time climatology for each base ...", flush=True)
CLIM = pd.DataFrame({b: climatology(OBS[b]) for b in BASES})
ANOM = OBS - CLIM


def persistence(base, lead, months_train):
    """damped persistence forecast of CDD for every month; damping fitted on months_train"""
    a = ANOM[base]
    lagged = a.shift(lead)                                     # anomaly of month m-L
    pair = pd.DataFrame({"a": a, "lag": lagged}).loc[months_train].dropna()
    r = (pair.a * pair.lag).sum() / (pair.lag ** 2).sum()      # least squares, no intercept
    return CLIM[base] + r * lagged, r


# ---------------- burn model ----------------
def design(d, cdd):
    parts = [pd.get_dummies(d.index.month).reindex(columns=range(1, 13), fill_value=0).astype(float).values,
             d[["t"]].values]
    if cdd is not None:
        parts.append(cdd.loc[d.index].values[:, None])
    return np.hstack(parts)


def fit(tr, cdd):
    coef, *_ = np.linalg.lstsq(design(tr, cdd), tr["y"].values, rcond=None)
    return coef


def pick_base(tr):
    def r2(b):
        X = design(tr, OBS[b])
        res = tr["y"].values - X @ fit(tr, OBS[b])
        return 1 - res.var() / tr["y"].values.var()
    return max(BASES, key=r2)


SOURCES = ["SEASON", "CLIMATOLOGY"] + [f"PERSIST_{L}" for L in LEADS] + ["PERFECT"]


def predict(tr, te):
    """predictions on te for every CDD source; all fitting on tr only"""
    out, info = {}, {}
    out["SEASON"] = design(te, None) @ fit(tr, None)
    b = pick_base(tr)
    coef = fit(tr, OBS[b])
    info["base"] = b
    out["PERFECT"] = design(te, OBS[b]) @ coef
    out["CLIMATOLOGY"] = design(te, CLIM[b]) @ coef
    for L in LEADS:
        fc, r = persistence(b, L, tr.index)
        out[f"PERSIST_{L}"] = design(te, fc) @ coef
        info[f"r{L}"] = r
    return out, info


for tname, y in TARGETS.items():
    df = pd.DataFrame({"y": y}).loc[START:END].dropna()
    df["t"] = (df.index.year - 2009) + (df.index.month - 1) / 12
    print(f"\n=== target: SA {tname} ({len(df)} months) ===")

    results = {}
    # LOYO
    pred = {s: pd.Series(index=df.index, dtype=float) for s in SOURCES}
    infos = []
    for yr in sorted(df.index.year.unique()):
        tr, te = df[df.index.year != yr], df[df.index.year == yr]
        p, info = predict(tr, te)
        infos.append(info)
        for s in SOURCES:
            pred[s][te.index] = p[s]
    results["LOYO"] = pred
    # SPLIT
    tr, te = df[df.index.year <= SPLIT_LAST_TRAIN], df[df.index.year > SPLIT_LAST_TRAIN]
    p, info_split = predict(tr, te)
    results["SPLIT"] = {s: pd.Series(p[s], index=te.index) for s in SOURCES}

    inf = pd.DataFrame(infos)
    print(f"  base picked (LOYO folds): {inf.base.value_counts().to_dict()}, split: {info_split['base']}")
    print("  persistence damping r (LOYO mean): " +
          ", ".join(f"lead {L}: {inf[f'r{L}'].mean():.2f}" for L in LEADS))

    for test, pr in results.items():
        idx = next(iter(pr.values())).index
        act = df.y.loc[idx]
        jja = idx.month.isin([6, 7, 8])
        tab = pd.DataFrame({s: {"MAE": np.mean(np.abs(act - pr[s])),
                                "MAE_JJA": np.mean(np.abs((act - pr[s])[jja]))} for s in SOURCES}).T
        gap = tab.loc["CLIMATOLOGY", "MAE"] - tab.loc["PERFECT", "MAE"]
        tab["gap_closed"] = (tab.loc["CLIMATOLOGY", "MAE"] - tab["MAE"]) / gap if gap != 0 else np.nan
        print(f"\n  {test}  (climatology - perfect = {gap:+.1f} kb/d)")
        print(tab.round(2).to_string())
