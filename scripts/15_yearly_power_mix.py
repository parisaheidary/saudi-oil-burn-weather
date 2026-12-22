"""Yearly Saudi power by fuel: how much gas has replaced oil, and what weather does.

  python scripts/15_yearly_power_mix.py

Source: Our World in Data energy dataset (Ember + Energy Institute), electricity by fuel in
TWh. Downloaded once to data/raw/power/ (rerun with --refresh for the latest version).
Unit is electricity produced (TWh), not fuel burned, so no power plant efficiency is assumed.

Years 2009 to the last year in the file. That is only about 16 points: this describes and
explains, it is not a forecast model.

Parts
1. Table: TWh by fuel, gas share, JODI crude + fuel oil (kb/d), yearly CDD.
2. Check: JODI liquids vs oil-fired TWh. Different sources, so they should move together.
   JODI fuel oil also covers uses other than power, so the match is not exact.
3. What-if: oil-fired power if the gas share had stayed at its REF_YEAR value. The gap,
   turned into kb/d, is the oil replaced. Two versions of kb/d per oil TWh: the REF_YEAR
   ratio (low) and each year's own ratio (high). The ratio rises over time, probably
   because JODI fuel oil includes growing uses other than power, so high is likely too high.
4. Weather: year-to-year change in total power vs change in CDD. Changes are used
   because both rise over time, and two rising lines always look related.
Figure: figures/yearly_power_mix.png"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

URL = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
FIRST, REF_YEAR, BASE = 2009, 2015, 21

PRJ = Path(__file__).resolve().parents[1]
RAW = PRJ / "data" / "raw" / "power" / "owid-energy-data.csv"
PROC = PRJ / "data" / "processed"
RAW.parent.mkdir(parents=True, exist_ok=True)
if "--refresh" in sys.argv or not RAW.exists():
    r = requests.get(URL, timeout=300)
    r.raise_for_status()
    RAW.write_bytes(r.content)
    print(f"saved {RAW} ({len(r.content) / 1e6:.1f} MB)")

# ---------------- yearly table ----------------
o = pd.read_csv(RAW)
o = o[o.country == "Saudi Arabia"].set_index("year")
d = pd.DataFrame({"gas": o.gas_electricity, "oil": o.oil_electricity,
                  "solar_wind": o.solar_electricity.fillna(0) + o.wind_electricity.fillna(0),
                  "total": o.electricity_generation}).loc[FIRST:].dropna()
left = (d.total - d.gas - d.oil - d.solar_wind).abs().max()
print(f"{len(d)} years, {d.index[0]}-{d.index[-1]}; largest gap between total and the sum of fuels: {left:.1f} TWh")
d["gas_share"] = 100 * d.gas / d.total

j = pd.read_csv(PROC / "jodi_gulf.csv", parse_dates=["TIME_PERIOD"])
j = j[(j.REF_AREA == "SA") & (j.UNIT_MEASURE == "KBD")]


def yearly(prod, flow):
    s = j[(j.ENERGY_PRODUCT == prod) & (j.FLOW_BREAKDOWN == flow)].set_index("TIME_PERIOD")["OBS_VALUE"].dropna()
    n = s.index.days_in_month
    g = s.groupby(s.index.year)
    out = (s * n).groupby(s.index.year).sum() / pd.Series(n, index=s.index).groupby(s.index.year).sum()
    return out[g.count() == 12]


d["crude"] = yearly("CRUDEOIL", "DIRECUSE")
d["fuel_oil"] = yearly("RESFUEL", "TOTDEMO")
d["liquids"] = d.crude + d.fuel_oil
c = pd.read_csv(PROC / "cdd_monthly.csv", parse_dates=["month"])
c = c[(c.country == "SA") & (c.base_C == BASE)]
d["cdd"] = c.groupby(c.month.dt.year)["cdd"].sum()
print(f"\nTWh by fuel, gas share (%), JODI liquids (kb/d), CDD (base {BASE} C):")
print(d.round(0).astype("Int64").to_string())

# ---------------- 2. do the two sources agree ----------------
x = d.dropna()
print(f"\nJODI liquids vs oil-fired TWh: correlation {x.liquids.corr(x.oil):.2f}, "
      f"of year-to-year changes {x.liquids.diff().corr(x.oil.diff()):.2f}")

# ---------------- 3. what-if ----------------
share0 = d.gas_share[REF_YEAR] / 100
d["oil_whatif"] = d.total - d.solar_wind - share0 * d.total
d["kbd_per_twh"] = d.liquids / d.oil
d["replaced_low"] = (d.oil_whatif - d.oil) * d.kbd_per_twh[REF_YEAR]
d["replaced_high"] = (d.oil_whatif - d.oil) * d.kbd_per_twh
print(f"\nOil replaced by gas compared with the {REF_YEAR} gas share ({100 * share0:.0f}%):")
w = d.loc[REF_YEAR:, ["oil", "oil_whatif", "replaced_low", "replaced_high"]]
print(w.round(0).astype("Int64").rename(columns={"oil": "oil TWh", "oil_whatif": "what-if oil TWh",
                                                "replaced_low": "replaced kb/d low",
                                                "replaced_high": "replaced kb/d high"}).to_string())
print("JODI liquids per oil-fired TWh (kb/d per TWh):",
      ", ".join(f"{y}: {d.kbd_per_twh[y]:.1f}" for y in [d.index[0], REF_YEAR, d.index[-1]]))

# ---------------- 4. weather, year-to-year changes ----------------
dx = pd.DataFrame({"power": 100 * np.log(x.total).diff(), "liquids": x.liquids.diff(),
                   "cdd": x.cdd.diff() / 100, "gas_share": x.gas_share.diff()}).dropna()


def ols(y, cols):
    A = np.column_stack([np.ones(len(dx))] + [dx[k] for k in cols])
    b, *_ = np.linalg.lstsq(A, dx[y], rcond=None)
    e = dx[y] - A @ b
    dof = len(dx) - A.shape[1]
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (e @ e) / dof)
    r2 = 1 - (e @ e) / ((dx[y] - dx[y].mean()) ** 2).sum()
    return b, se, r2, dof


print(f"\nYear-to-year changes ({len(dx)} points). +/- is one standard error; an effect needs "
      "to be more than about 2 standard errors from 0:")
b, se, r2, dof = ols("power", ["cdd"])
print(f"  total power: {b[1]:+.1f} +/- {se[1]:.1f} % per +100 CDD (R2 {r2:.2f})")
b, se, r2, dof = ols("liquids", ["cdd", "gas_share"])
print(f"  liquids:     {b[1]:+.0f} +/- {se[1]:.0f} kb/d per +100 CDD, "
      f"{b[2]:+.0f} +/- {se[2]:.0f} kb/d per +1 point of gas share (R2 {r2:.2f})")
print(f"  for scale: a typical year-to-year change in CDD is {100 * dx.cdd.std():.0f}")

# ---------------- figure ----------------
fig, ax = plt.subplots(2, 2, figsize=(14, 9))
a = ax[0, 0]
a.stackplot(d.index, d.oil, d.gas, d.solar_wind, labels=["oil", "gas", "solar + wind"],
            colors=["#5b3a29", "#e08e45", "#f2cf63"])
a.set_title("Electricity by fuel")
a.set_ylabel("TWh")
a.legend(loc="upper left")
a = ax[0, 1]
a.plot(d.index, d.gas_share, marker="o", color="#e08e45")
a.set_title("Gas share of electricity")
a.set_ylabel("%")
a = ax[1, 0]
a.plot(d.index, d.liquids, marker="o", color="k", label="crude + fuel oil")
a.plot(d.index, d.crude, marker="o", ms=3, lw=1, color="#5b3a29", label="crude")
a.plot(d.index, d.fuel_oil, marker="o", ms=3, lw=1, color="gray", label="fuel oil")
a.set_ylim(0)
a.set_title("JODI oil burn, yearly mean")
a.set_ylabel("kb/d")
a.legend()
a = ax[1, 1]
k = d.loc[REF_YEAR:]
a.plot(k.index, k.oil_whatif, marker="o", ls="--", color="#5b3a29", label=f"if gas share stayed at {REF_YEAR} level")
a.plot(k.index, k.oil, marker="o", color="#5b3a29", label="actual")
a.fill_between(k.index, k.oil, k.oil_whatif, color="#e08e45", alpha=0.3, label="replaced by gas")
a.set_title("Oil-fired electricity: actual and what-if")
a.set_ylabel("TWh")
a.legend(loc="upper left")
for a in ax.flat:
    a.grid(alpha=0.3)
    a.xaxis.get_major_locator().set_params(integer=True)
fig.suptitle("Saudi Arabia: gas covered the growth in power, oil-fired power stayed about flat")
plt.tight_layout()
fig.savefig(PRJ / "figures" / "yearly_power_mix.png", dpi=150)
d.to_csv(PROC / "yearly_power_mix.csv", float_format="%.3f")
print(f"\nsaved {PRJ / 'figures' / 'yearly_power_mix.png'} and {PROC / 'yearly_power_mix.csv'}")
plt.show()
