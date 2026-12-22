"""Does Saudi crude production, a stand-in for gas supply, help predict burn?

  python scripts/14_gas_proxy.py

Saudi Arabia does not report to JODI-Gas, so gas used for power is not available monthly
(its NGL output in JODI-Oil, another possible stand-in, is reported as 0 every month).
Crude production is a stand-in because part of Saudi gas comes up with the oil: OPEC+ cuts
reduce that gas, and power plants then burn more oil. Expected sign: negative.

Caution: Saudi crude burn in JODI equals production + imports - exports - refinery intake
- stock change almost exactly (within 2 kb/d in 202 of 204 months), so it may be worked out
as the leftover. Any error in production then goes straight into burn with a POSITIVE sign.
So the same-month version is not a clean test. Rely on the 'known' version.

Model: burn ~ month-of-year + trend + CDD [+ stand-in], fitted on training years with
observed CDD, predicted with the normal (real-time climatology) CDD, as in script 12.
Stand-in versions:
  known      mean of months m-9 .. m-4, already published at forecast time (honest)
  samemonth  value of month m itself (not known in time, and see the caution above)
Each is run without and with the level term from script 12 (lag 4, 6-month window).

Tests: LOYO and SPLIT (train 2009-2018, test 2019-2025), MAE in kb/d.
yrs_better: number of LOYO years (of 17) with a lower error than the same model with no
stand-in. A real gain should show in most years and in both tests.
Last part: burn ~ C(year) + C(month) + CDD + stand-in. Standard errors allow
for residuals that are correlated over 6 months."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

PRJ = Path(__file__).resolve().parents[1]
START, END, SPLIT_LAST_TRAIN = "2009-01-01", "2025-12-01", 2018
LAG, WIN = 4, 6

j = pd.read_csv(PRJ / "data" / "processed" / "jodi_gulf.csv", parse_dates=["TIME_PERIOD"])


def jodi(tab, prod, flow):
    return (j[(j.REF_AREA == "SA") & (j.TABLE == tab) & (j.ENERGY_PRODUCT == prod) &
              (j.FLOW_BREAKDOWN == flow) & (j.UNIT_MEASURE == "KBD")]
            .set_index("TIME_PERIOD")["OBS_VALUE"].sort_index())


burn = jodi("primary", "CRUDEOIL", "DIRECUSE")
fo = jodi("secondary", "RESFUEL", "TOTDEMO")
TARGETS = {"crude+fueloil": burn + fo, "crude": burn}
RAWX = {"production": jodi("primary", "CRUDEOIL", "INDPROD")}
X = {}
for k, s in RAWX.items():
    s = s.asfreq("MS")
    X[f"{k} known"] = s.shift(LAG).rolling(WIN, min_periods=1).mean()
    X[f"{k} samemonth"] = s
X = pd.DataFrame(X)

h = pd.read_csv(PRJ / "data" / "processed" / "humidity_indices_monthly.csv", parse_dates=["month"])
h = h[(h.country == "SA") & (h["index"] == "cdd_T")].copy()
h["value"] = h["value"] / h.month.dt.days_in_month
OBS = h.pivot(index="month", columns="base", values="value")
OBS.columns = [int(b) for b in OBS.columns]


def climatology(s):
    out = pd.Series(index=s.index, dtype=float)
    for ts in s.index:
        past = s[(s.index.month == ts.month) & (s.index.year < ts.year)]
        if len(past) >= 10:
            a, b = np.polyfit(past.index.year, past.values, 1)
            out[ts] = a * ts.year + b
    return out


print("building real-time climatology ...", flush=True)
CLIM = pd.DataFrame({b: climatology(OBS[b]) for b in OBS})


def design(d, cdd, x):
    parts = [pd.get_dummies(d.index.month).reindex(columns=range(1, 13), fill_value=0).astype(float).values,
             d[["t"]].values, cdd.loc[d.index].values[:, None]]
    if x:
        parts.append(d[[x]].values / 1000)              # stand-in in million b/d
    return np.hstack(parts)


def ols(A, y):
    return np.linalg.lstsq(A, y, rcond=None)[0]


def predict(d, train, test, x):
    tr = d[train]
    sse = {b: ((tr.y.values - (A := design(tr, OBS[b], x)) @ ols(A, tr.y.values)) ** 2).sum() for b in OBS}
    b = min(sse, key=sse.get)
    coef = ols(design(tr, OBS[b], x), tr.y.values)
    resid = d.y - design(d, OBS[b], x) @ coef
    fc = pd.Series(design(d, CLIM[b], x) @ coef, index=d.index)
    level = resid.shift(LAG).rolling(WIN).mean().fillna(0)
    phi = (level[train] * resid[train]).sum() / (level[train] ** 2).sum()
    return {"no level": fc[test], "level": (fc + phi * level)[test]}, (coef[-1] if x else np.nan)


for tname, y in TARGETS.items():
    d = pd.DataFrame({"y": y}).join(X).loc[START:END]
    miss = d.isna().sum()
    if miss.any():
        print("missing months:", miss[miss > 0].to_dict())
    d = d.dropna()
    if len(d) != 204:
        raise SystemExit(f"expected 204 months, got {len(d)}: the level term needs a series without gaps")
    yr = d.index.year
    d["t"] = (yr - 2009) + (d.index.month - 1) / 12

    err = {}
    coefs = {}
    for x in [None] + list(X.columns):
        parts = {"no level": [], "level": []}
        cs = []
        for v in sorted(set(yr)):
            p, c = predict(d, yr != v, yr == v, x)
            cs.append(c)
            for k in parts:
                parts[k].append(p[k])
        sp, c_split = predict(d, yr <= SPLIT_LAST_TRAIN, yr > SPLIT_LAST_TRAIN, x)
        coefs[x] = (np.min(cs), np.max(cs), c_split)
        for k in parts:
            err[(k, x)] = ((d.y - pd.concat(parts[k])).abs(), (d.y.loc[sp[k].index] - sp[k]).abs())

    rows = []
    for k in ["no level", "level"]:
        ref = err[(k, None)][0].groupby(yr).mean()
        for x in [None] + list(X.columns):
            lo, s = err[(k, x)]
            rows.append({"level term": k, "stand-in": x or "none", "LOYO_MAE": lo.mean(), "SPLIT_MAE": s.mean(),
                         "yrs_better": "" if x is None else int((lo.groupby(yr).mean() < ref).sum()),
                         "coef LOYO range": "" if x is None else f"{coefs[x][0]:+.0f} to {coefs[x][1]:+.0f}",
                         "coef SPLIT": "" if x is None else f"{coefs[x][2]:+.0f}"})
    print(f"\n=== target: SA {tname} (204 months, mean {d.y.mean():.0f} kb/d) ===")
    print("coef = kb/d of burn per +1 million b/d of the stand-in")
    print(pd.DataFrame(rows).set_index(["level term", "stand-in"]).round(1).to_string())

    dd = pd.DataFrame({"y": d.y, "cdd": OBS[21].loc[d.index], "year": yr, "mon": d.index.month,
                       "known": d["production known"] / 1000, "samemonth": d["production samemonth"] / 1000})
    print("\n  within-year check (year and month effects removed):")
    for x in ["known", "samemonth"]:
        m = smf.ols(f"y ~ C(year) + C(mon) + cdd + {x}", dd).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        print(f"    {x:9s} coef {m.params[x]:+.0f} kb/d per million b/d, p={m.pvalues[x]:.3f}"
              f"   (CDD coef {m.params['cdd']:+.0f}, p={m.pvalues['cdd']:.3f})")
