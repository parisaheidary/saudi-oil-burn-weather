"""Add the 'latest known level' to the burn model, respecting the JODI publication lag.

  python scripts/12_level_model.py

Base model (fit on training years): burn ~ month-of-year + trend [+ CDD per day]
CDD input at prediction time: NONE, CLIMATOLOGY (real-time normal) or PERFECT (observed).

Level term: at forecast time for month m, the newest published JODI month is m-LAG.
  level(m)    = mean residual (actual - base model) over months m-LAG-W+1 .. m-LAG
  forecast(m) = base(m) + phi * level(m)
phi is fitted on the training months only. LAG = 3 or 4 months, window W = 1, 3 or 6.
Residuals use actual burn only from months already published at forecast time, and
model coefficients from the training years only.

Tests: LOYO and SPLIT (train 2009-2018, test 2019-2025), MAE kb/d, all months and JJA.
Figure: figures/level_<target>.png (SPLIT, best level setting, with and without level)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PRJ = Path(__file__).resolve().parents[1]
FIG = PRJ / "figures"
START, END, SPLIT_LAST_TRAIN = "2009-01-01", "2025-12-01", 2018
LAGS, WINDOWS = [3, 4], [1, 3, 6]

# ---------------- data ----------------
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
h["value"] = h["value"] / h.month.dt.days_in_month
OBS = h.pivot(index="month", columns="base", values="value")
OBS.columns = [int(b) for b in OBS.columns]
BASES = list(OBS.columns)


def climatology(series):
    out = pd.Series(index=series.index, dtype=float)
    for ts in series.index:
        past = series[(series.index.month == ts.month) & (series.index.year < ts.year)]
        if len(past) >= 10:
            a, b = np.polyfit(past.index.year, past.values, 1)
            out[ts] = a * ts.year + b
    return out


print("building real-time climatology ...", flush=True)
CLIM = pd.DataFrame({b: climatology(OBS[b]) for b in BASES})


# ---------------- model pieces ----------------
def design(idx, t, cdd):
    parts = [pd.get_dummies(idx.month).reindex(columns=range(1, 13), fill_value=0).astype(float).values,
             t[:, None]]
    if cdd is not None:
        parts.append(cdd.loc[idx].values[:, None])
    return np.hstack(parts)


def tcol(idx):
    return ((idx.year - 2009) + (idx.month - 1) / 12).values.astype(float)


def pick_base(tr):
    def r2(b):
        X = design(tr.index, tcol(tr.index), OBS[b])
        coef, *_ = np.linalg.lstsq(X, tr.y.values, rcond=None)
        res = tr.y.values - X @ coef
        return 1 - res.var() / tr.y.values.var()
    return max(BASES, key=r2)


def run_fold(df, train_mask, test_mask):
    """returns dict (cdd_source, level_setting) -> predictions on test months"""
    tr = df[train_mask]
    b = pick_base(tr)
    out = {}
    for src in ["NONE", "CLIMATOLOGY", "PERFECT"]:
        fit_cdd = None if src == "NONE" else OBS[b]            # always fit on observed CDD
        use_cdd = {"NONE": None, "CLIMATOLOGY": CLIM[b], "PERFECT": OBS[b]}[src]
        X_tr = design(tr.index, tcol(tr.index), fit_cdd)
        coef, *_ = np.linalg.lstsq(X_tr, tr.y.values, rcond=None)
        # base predictions for all months: observed CDD for residuals (past, published),
        # forecast-time CDD for the target month
        base_resid = pd.Series(df.y.values - design(df.index, tcol(df.index), fit_cdd) @ coef, index=df.index)
        base_fc = pd.Series(design(df.index, tcol(df.index), use_cdd) @ coef, index=df.index)
        out[(src, "no level")] = base_fc[test_mask]
        for L in LAGS:
            for W in WINDOWS:
                level = base_resid.shift(L).rolling(W).mean().fillna(0)
                lv_tr, rs_tr = level[train_mask], base_resid[train_mask]
                phi = (lv_tr * rs_tr).sum() / (lv_tr ** 2).sum()
                out[(src, f"lag{L} w{W}")] = (base_fc + phi * level)[test_mask]
    return out, b


for tname, y in TARGETS.items():
    df = pd.DataFrame({"y": y}).loc[START:END].dropna()
    assert len(pd.date_range(df.index[0], df.index[-1], freq="MS")) == len(df), "gap in target series"
    print(f"\n=== target: SA {tname} ({len(df)} months) ===")
    res = {}
    # LOYO
    loyo = {}
    for yr in sorted(df.index.year.unique()):
        p, _ = run_fold(df, df.index.year != yr, df.index.year == yr)
        for k, v in p.items():
            loyo.setdefault(k, []).append(v)
    loyo = {k: pd.concat(v) for k, v in loyo.items()}
    # SPLIT
    split, b = run_fold(df, df.index.year <= SPLIT_LAST_TRAIN, df.index.year > SPLIT_LAST_TRAIN)

    rows = []
    for k in loyo:
        r = {"cdd": k[0], "level": k[1]}
        for test, pr in [("LOYO", loyo[k]), ("SPLIT", split[k])]:
            e = df.y.loc[pr.index] - pr
            r[f"{test}_MAE"] = np.mean(np.abs(e))
            r[f"{test}_JJA"] = np.mean(np.abs(e[pr.index.month.isin([6, 7, 8])]))
        rows.append(r)
    tab = pd.DataFrame(rows).set_index(["cdd", "level"])
    print(tab.round(1).to_string())

    # weather window with and without the best level setting
    best = tab.xs("CLIMATOLOGY", level="cdd")["SPLIT_MAE"].drop("no level").idxmin()
    print(f"\n  best level setting (SPLIT, climatology CDD): {best}")
    for lv in ["no level", best]:
        for test in ["LOYO", "SPLIT"]:
            g = tab.loc[("CLIMATOLOGY", lv), f"{test}_MAE"] - tab.loc[("PERFECT", lv), f"{test}_MAE"]
            print(f"    {lv:10s} {test:5s}: climatology - perfect = {g:+.1f} kb/d")

    # figure
    fig, ax = plt.subplots(figsize=(14, 5))
    te_idx = split[("NONE", "no level")].index
    ax.plot(df.index, df.y, color="k", lw=1.5, label="JODI actual")
    for k, c, lab in [(("CLIMATOLOGY", "no level"), "tab:blue", "normal weather"),
                      (("CLIMATOLOGY", best), "tab:red", "normal weather + latest JODI months"),
                      (("PERFECT", best), "tab:orange", "perfect weather + latest JODI months")]:
        mae = tab.loc[k, "SPLIT_MAE"]
        ax.plot(te_idx, split[k], color=c, lw=1.5, label=f"{lab} (mean error {mae:.0f})")
    ax.axvspan(te_idx[0], te_idx[-1], color="gray", alpha=0.12)
    ax.set_ylabel("kb/d")
    ax.set_title(f"Saudi {tname.replace('crude+fueloil', 'crude + fuel oil')}: model fitted on 2009-2018, tested on 2019-2025 (shaded)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = FIG / f"level_{tname.replace('+', '_')}.png"
    fig.savefig(out, dpi=150)
    print("  saved", out)
plt.show()
