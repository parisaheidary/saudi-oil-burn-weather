"""Compare cooling indices (plain CDD, heat index CDD, enthalpy degree days, fitted
effective temperature, CDD + humidity) as predictors of Saudi burn. 2009-2025.

  python scripts/09_compare_indices.py

Targets (JODI, kb/d): SA crude direct use; SA crude + fuel oil demand.
Each index family has settings (base, setpoint, k). The setting is picked inside each
training set by best in-sample R2, never on the test year, so the test stays honest.

Models per family:  X + trend          (the index explains the season)
                    season + X + trend (the index explains departures from a normal month)
Tests: LOYO (leave one year out) and SPLIT (train 2009-2018, test 2019-2025). MAE in kb/d.
Diagnostic: burn ~ year FE + month FE + X on all data (is there a weather signal at all)."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

PRJ = Path(__file__).resolve().parents[1]
START, END, SPLIT_LAST_TRAIN = "2009-01-01", "2025-12-01", 2018

# ---------------- targets ----------------
j = pd.read_csv(PRJ / "data" / "processed" / "jodi_gulf.csv", parse_dates=["TIME_PERIOD"])


def jodi(tab, prod, flow):
    return (j[(j.REF_AREA == "SA") & (j.TABLE == tab) & (j.ENERGY_PRODUCT == prod) &
              (j.FLOW_BREAKDOWN == flow) & (j.UNIT_MEASURE == "KBD")]
            .set_index("TIME_PERIOD")["OBS_VALUE"].sort_index())


crude = jodi("primary", "CRUDEOIL", "DIRECUSE")
fo = jodi("secondary", "RESFUEL", "TOTDEMO")
TARGETS = {"crude": crude, "crude+fueloil": crude + fo}

# ---------------- features ----------------
h = pd.read_csv(PRJ / "data" / "processed" / "humidity_indices_monthly.csv", parse_dates=["month"])
h = h[h.country == "SA"].copy()
h["days"] = h.month.dt.days_in_month
dd = ~h["index"].str.startswith("mean_")
h.loc[dd, "value"] = h.loc[dd, "value"] / h.loc[dd, "days"]          # degree-days -> per day


def col(r):
    if r["index"].startswith("mean_"):
        return r["index"]
    if r["index"] == "cdd_eff":
        return f"cdd_eff_k{r['k']:.1f}_b{int(r['base'])}"
    return f"{r['index']}_b{int(r['base'])}"


h["col"] = h.apply(col, axis=1)
X_all = h.pivot(index="month", columns="col", values="value")

FAMILIES = {   # family -> list of settings; each setting is a list of feature columns
    "cdd_T":   [[c] for c in X_all if c.startswith("cdd_T_b")],
    "cdd_HI":  [[c] for c in X_all if c.startswith("cdd_HI_b")],
    "edd":     [[c] for c in X_all if c.startswith("edd_b")],
    "cdd_eff": [[c] for c in X_all if c.startswith("cdd_eff_")],
    "cdd_T+q": [[c, "mean_q"] for c in X_all if c.startswith("cdd_T_b")],
}


def design(d, cols, season):
    parts = []
    if season:
        parts.append(pd.get_dummies(d["mon"]).reindex(columns=range(1, 13), fill_value=0).astype(float).values)
    else:
        parts.append(np.ones((len(d), 1)))
    parts.append(d[["t"]].values)
    if cols:
        parts.append(d[cols].values)
    return np.hstack(parts)


def fit(tr, cols, season):
    coef, *_ = np.linalg.lstsq(design(tr, cols, season), tr["y"].values, rcond=None)
    return coef


def r2(tr, cols, season):
    X = design(tr, cols, season)
    coef, *_ = np.linalg.lstsq(X, tr["y"].values, rcond=None)
    res = tr["y"].values - X @ coef
    return 1 - res.var() / tr["y"].values.var()


def pick(tr, settings, season):
    return max(settings, key=lambda c: r2(tr, c, season))


def run(df, settings, season):
    """returns LOYO MAE, SPLIT MAE, settings picked"""
    err, chosen = [], []
    for y in sorted(df.year.unique()):
        tr, te = df[df.year != y], df[df.year == y]
        c = pick(tr, settings, season) if settings else []
        chosen.append(tuple(c))
        err.append(te["y"].values - design(te, c, season) @ fit(tr, c, season))
    loyo = np.mean(np.abs(np.concatenate(err)))
    tr, te = df[df.year <= SPLIT_LAST_TRAIN], df[df.year > SPLIT_LAST_TRAIN]
    c = pick(tr, settings, season) if settings else []
    split = np.mean(np.abs(te["y"].values - design(te, c, season) @ fit(tr, c, season)))
    common = pd.Series(chosen).value_counts().index[0] if settings else ()
    return loyo, split, common


for tname, y in TARGETS.items():
    df = X_all.join(y.rename("y"), how="inner").loc[START:END].dropna()
    df["year"], df["mon"] = df.index.year, df.index.month
    df["t"] = (df.index.year - 2009) + (df.index.month - 1) / 12
    print(f"\n=== target: SA {tname}  ({len(df)} months, mean {df.y.mean():.0f}, std {df.y.std():.0f} kb/d) ===")

    rows = []
    lo, sp, _ = run(df, [], True)
    rows.append({"model": "SEASON (no weather)", "LOYO_MAE": lo, "SPLIT_MAE": sp, "setting": ""})
    for fam, settings in FAMILIES.items():
        for season in [False, True]:
            lo, sp, c = run(df, settings, season)
            rows.append({"model": ("season+" if season else "") + fam, "LOYO_MAE": lo,
                         "SPLIT_MAE": sp, "setting": ",".join(c)})
    res = pd.DataFrame(rows).set_index("model")
    print(res.round({"LOYO_MAE": 1, "SPLIT_MAE": 1}).to_string())

    print("\n  Diagnostic: y ~ C(year) + C(mon) + X  (best setting on all data; p for each X)")
    for fam, settings in FAMILIES.items():
        best = pick(df, settings, True)
        f = "y ~ C(year) + C(mon) + " + " + ".join(f"Q('{c}')" for c in best)
        m = smf.ols(f, data=df).fit()
        n = len(best)
        terms = ", ".join(f"{c}: coef {m.params.iloc[-n + i]:+.1f} p={m.pvalues.iloc[-n + i]:.3f}"
                          for i, c in enumerate(best))
        print(f"    {fam:8s} R2 {m.rsquared:.3f} | {terms}")
