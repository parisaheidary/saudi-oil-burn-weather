# -*- coding: utf-8 -*-
"""Explore ERA5 daily temperature over Saudi Arabia, and find the CDD base from the
JODI crude burn data. Run cell by cell in Spyder (Ctrl+Enter runs the current cell).
Data is loaded once in cell 1; later cells only use what is in memory."""

# %% 1. Load data (run once, about a minute)
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import regionmask

PRJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PRJ / "src"))
from gulfgrid import LAT, LON

files = sorted((PRJ / "data" / "raw" / "era5_gee").glob("era5_t2m_dailymean_*.nc"))
t = (xr.open_mfdataset(files, combine="by_coords")["t2m"].load() - 273.15).rename({"valid_time": "time"})
pop = xr.open_dataset(PRJ / "data" / "raw" / "population" / "gpw_v411_unwpp_2020_pop_0p25.nc")["pop"].load()
jodi = pd.read_csv(PRJ / "data" / "processed" / "jodi_gulf.csv", parse_dates=["TIME_PERIOD"])
print(t.sizes, str(t.time.values[0])[:10], "to", str(t.time.values[-1])[:10])

# Regions: (lat_min, lat_max, lon_min, lon_max). Cities are about 0.5 x 0.5 deg boxes.
# Edit or add boxes here; nothing else needs to change.
REGIONS = {
    "Riyadh":        (24.50, 25.00, 46.50, 47.00),
    "Jeddah":        (21.25, 21.75, 39.00, 39.50),
    "Dammam/Khobar": (26.25, 26.50, 49.75, 50.25),
    "Mecca":         (21.25, 21.50, 39.75, 40.00),
    "Medina":        (24.25, 24.75, 39.50, 39.75),
    "Abha (highlands)": (18.00, 18.50, 42.25, 42.75),
    "Tabuk (NW)":    (28.25, 28.50, 36.50, 36.75),
    "Jizan (SW coast)": (16.75, 17.00, 42.50, 42.75),
    "Empty Quarter": (19.00, 21.00, 48.00, 52.00),
}


def box_mean(lat0, lat1, lon0, lon1):
    """Daily mean over a box. Latitude runs north to south in the files."""
    return t.sel(latitude=slice(lat1, lat0), longitude=slice(lon0, lon1)).mean(("latitude", "longitude"))


reg = xr.concat([box_mean(*b) for b in REGIONS.values()], dim=pd.Index(list(REGIONS), name="region"))
print(reg.sizes)

# Saudi population-weighted daily mean temperature (same weights as scripts/06_cdd_index.py)
ne = regionmask.defined_regions.natural_earth_v5_1_2
frac_sa = ne.countries_50[["Saudi Arabia"]].mask_3D_frac_approx(pop.longitude, pop.latitude).squeeze(drop=True)
frac_land = ne.land_50.mask_3D_frac_approx(pop.longitude, pop.latitude).max("region")
w_sa = pop * (frac_sa / frac_land.where(frac_land > 0)).clip(max=1).fillna(0)
t_sa = (t * w_sa).sum(("latitude", "longitude")) / w_sa.sum()
print(f"SA population weight: {float(w_sa.sum()) / 1e6:.1f} M")

# %% 2. Map: mean August temperature, population, and the region boxes
aug = t.sel(time=t.time.dt.month == 8).mean("time")
fig, axs = plt.subplots(1, 2, figsize=(14, 6), subplot_kw={"projection": ccrs.PlateCarree()})
aug.plot(ax=axs[0], cmap="inferno_r", vmin=20, vmax=45, cbar_kwargs={"label": "Mean Aug T2m (C), 1991-2026"})
np.log10(pop.where(pop > 0)).plot(ax=axs[1], cmap="viridis_r", vmin=2, vmax=6.5,
                                  cbar_kwargs={"label": "log10 people per 0.25 deg cell"})
for ax in axs:
    ax.add_feature(cfeature.BORDERS, linewidth=0.6)
    ax.coastlines(linewidth=0.6)
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        ax.add_patch(plt.Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, ec="cyan", lw=1.5))
        ax.text(lo1 + 0.2, la1, name, fontsize=7, color="cyan" if ax is axs[0] else "k")
axs[0].set_title("Mean August temperature")
axs[1].set_title("Population (GPW 2020)")
plt.tight_layout()
plt.show()

# %% 3. Daily time series for selected regions and one period
SHOW = ["Riyadh", "Jeddah", "Dammam/Khobar", "Abha (highlands)"]   # pick from REGIONS
START, END = "2021-01-01", "2023-12-31"

fig, ax = plt.subplots(figsize=(14, 5))
for r in SHOW:
    reg.sel(region=r, time=slice(START, END)).plot(ax=ax, lw=0.8, label=r)
t_sa.sel(time=slice(START, END)).plot(ax=ax, color="k", lw=1.2, label="Saudi pop-weighted")
for b in [18, 21, 24]:
    ax.axhline(b, color="gray", ls="--", lw=0.7)
    ax.text(ax.get_xlim()[0], b + 0.3, f"{b} C", fontsize=8, color="gray")
ax.set_ylabel("Daily mean T2m (C)")
ax.set_title(f"Daily mean temperature, {START[:4]}-{END[:4]}")
ax.legend(ncol=3, fontsize=8)
plt.tight_layout()
plt.show()

# %% 4. Seasonal cycle: day-of-year climatology 1991-2020 with 10-90 percentile band
fig, ax = plt.subplots(figsize=(12, 5))
base_period = slice("1991-01-01", "2020-12-31")
series = {r: reg.sel(region=r) for r in SHOW}
series["Saudi pop-weighted"] = t_sa
for name, s in series.items():
    s = s.sel(time=base_period)
    g = s.groupby("time.dayofyear")
    mean, p10, p90 = g.mean(), g.quantile(0.1), g.quantile(0.9)
    line, = ax.plot(mean.dayofyear, mean, lw=1.5 if name != "Saudi pop-weighted" else 2.5,
                    color="k" if name == "Saudi pop-weighted" else None, label=name)
    ax.fill_between(mean.dayofyear, p10, p90, color=line.get_color(), alpha=0.12)
for b in [18, 21, 24]:
    ax.axhline(b, color="gray", ls="--", lw=0.7)
ax.set_xlabel("Day of year")
ax.set_ylabel("T2m (C)")
ax.set_title("Seasonal cycle 1991-2020 (line = mean, band = 10-90 percentile)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% 5. Year to year: annual mean and summer (JJA) mean, with linear trend
def yearly(s):
    full = s.sel(time=slice("1991-01-01", "2025-12-31"))
    ann = full.groupby("time.year").mean()
    jja = full.sel(time=full.time.dt.season == "JJA").groupby("time.year").mean()
    return ann, jja

fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
for name, s in series.items():
    for ax, y in zip(axs, yearly(s)):
        coef = np.polyfit(y.year, y.values, 1)
        line, = ax.plot(y.year, y, marker="o", ms=3, lw=1,
                        color="k" if name == "Saudi pop-weighted" else None,
                        label=f"{name} ({coef[0] * 10:+.2f} C/decade)")
        ax.plot(y.year, np.polyval(coef, y.year), ls="--", lw=1, color=line.get_color())
axs[0].set_title("Annual mean T2m")
axs[1].set_title("Summer (JJA) mean T2m")
for ax in axs:
    ax.set_xlabel("Year")
    ax.set_ylabel("C")
    ax.legend(fontsize=7)
plt.tight_layout()
plt.show()

# %% 6. Finding the base: JODI crude burn vs Saudi pop-weighted temperature
burn = (jodi[(jodi.REF_AREA == "SA") & (jodi.ENERGY_PRODUCT == "CRUDEOIL") &
             (jodi.FLOW_BREAKDOWN == "DIRECUSE") & (jodi.UNIT_MEASURE == "KBD")]
        .set_index("TIME_PERIOD")["OBS_VALUE"].dropna().sort_index())
burn = burn["2009-01-01":"2025-12-01"]                      # leave 2026 (war) out
tm = t_sa.resample(time="MS").mean().to_series()
df = pd.DataFrame({"burn": burn, "tmean": tm}).dropna()
df["year"] = df.index.year

# (a) scatter: the kink where burn starts rising is the base
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
sc = axs[0].scatter(df.tmean, df.burn, c=df.year, cmap="viridis_r", s=18)
plt.colorbar(sc, ax=axs[0], label="year")
axs[0].set_xlabel("Monthly mean T2m, Saudi pop-weighted (C)")
axs[0].set_ylabel("Crude direct use (kb/d)")
axs[0].set_title("Saudi crude burn vs temperature, 2009-2025")

# (b) fit burn = a + c*CDD(base) + trend for many bases; best base = highest R2
daily = t_sa.to_series()
bases = np.arange(12, 30.5, 0.5)
r2 = []
for b in bases:
    cdd = np.maximum(daily - b, 0).resample("MS").sum().reindex(df.index)
    X = np.column_stack([np.ones(len(df)), cdd.values, df.year.values - 2009])
    coef, *_ = np.linalg.lstsq(X, df.burn.values, rcond=None)
    resid = df.burn.values - X @ coef
    r2.append(1 - resid.var() / df.burn.values.var())
r2 = np.array(r2)
best = bases[r2.argmax()]
axs[1].plot(bases, r2, marker="o", ms=3)
axs[1].axvline(best, color="r", ls="--")
axs[1].set_xlabel("CDD base temperature (C)")
axs[1].set_ylabel("R2 of burn ~ CDD + trend")
axs[1].set_title(f"Best base {best:.1f} C (R2 {r2.max():.2f}), all 2009-2025 data")
plt.tight_layout()
plt.show()
print("R2 by base:", dict(zip(bases[::4], np.round(r2[::4], 3))))
