"""Population-weighted cooling degree days (CDD) per country and month.

  python scripts/06_cdd_index.py

Steps
1. ERA5 daily mean T2m on the 0.25 deg grid (data/raw/era5_gee), 1991-01 onward.
2. Daily CDD per cell for each base: max(0, T - base).
3. Country weights per cell: population x (country share of the cell's land).
   Share of land, not share of the cell: a coastal cell that is 40% land still holds
   all its people on land, so it should count fully, not at 40%.
4. Daily country CDD = weighted mean over cells. Monthly CDD = sum over the days.
   Also saves the population-weighted monthly mean temperature.

Output: data/processed/cdd_monthly.csv  (month, country, base_C, cdd, tmean_C)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import regionmask

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gulfgrid import LAT, LON

COUNTRIES = {"SA": "Saudi Arabia", "IQ": "Iraq", "KW": "Kuwait"}
BASES_C = [18, 21, 24, 25]   # 24.5 C was the best fit in explore_temperature.py cell 6; 18 and 24 from the brief

PRJ = Path(__file__).resolve().parents[1]
ERA = PRJ / "data" / "raw" / "era5_gee"
POP = PRJ / "data" / "raw" / "population" / "gpw_v411_unwpp_2020_pop_0p25.nc"
OUT = PRJ / "data" / "processed" / "cdd_monthly.csv"

# ---- weights ----
pop = xr.open_dataset(POP)["pop"].load()
assert np.allclose(pop.latitude, LAT) and np.allclose(pop.longitude, LON), "population grid mismatch"

ne = regionmask.defined_regions.natural_earth_v5_1_2
ctry = ne.countries_50[list(COUNTRIES.values())]
frac_c = ctry.mask_3D_frac_approx(pop.longitude, pop.latitude)          # (region, lat, lon)
frac_land = ne.land_50.mask_3D_frac_approx(pop.longitude, pop.latitude).max("region")
codes = {v: k for k, v in COUNTRIES.items()}
region_codes = [codes[str(n)] for n in frac_c["names"].values]
share = (frac_c / frac_land.where(frac_land > 0)).clip(max=1).fillna(0)
share = share.drop_vars([c for c in ["names", "abbrevs"] if c in share.coords])
share = share.assign_coords(region=region_codes)
w = (pop * share).rename("weight")                                     # people per cell per country

print("Population weight per country (M):")
for k in w.region.values:
    print(f"  {k}: {float(w.sel(region=k).sum()) / 1e6:5.1f}  "
          f"(center-point mask gave SA 32.7, IQ 41.5, KW 4.1)")

# ---- temperature ----
files = sorted(ERA.glob("era5_t2m_dailymean_*.nc"))
print(f"\nreading {len(files)} ERA5 files ...", flush=True)
t = xr.open_mfdataset(files, combine="by_coords")["t2m"].load() - 273.15
t = t.rename({"valid_time": "time"})
assert np.allclose(t.latitude, LAT) and np.allclose(t.longitude, LON), "ERA5 grid mismatch"
print(f"  {str(t.time.values[0])[:10]} to {str(t.time.values[-1])[:10]}, {t.sizes['time']} days")

wn = w / w.sum(("latitude", "longitude"))                               # normalized weights

rows = []
tmean_d = (t * wn).sum(("latitude", "longitude"))                       # (time, region)
tmean_m = tmean_d.resample(time="MS").mean()
for base in BASES_C:
    cdd_d = (np.maximum(t - base, 0) * wn).sum(("latitude", "longitude"))
    cdd_m = cdd_d.resample(time="MS").sum()
    df = cdd_m.to_dataframe("cdd").reset_index()
    df["base_C"] = base
    rows.append(df)
out = pd.concat(rows, ignore_index=True)
out = out.merge(tmean_m.to_dataframe("tmean_C").reset_index(), on=["time", "region"])
out = out.rename(columns={"time": "month", "region": "country"})
out = out[["month", "country", "base_C", "cdd", "tmean_C"]].sort_values(["country", "base_C", "month"])
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT, index=False, float_format="%.3f")
print(f"saved {OUT} ({len(out)} rows)")

# ---- checks ----
m = out[out["base_C"] == 21].copy()
m["mon"] = m["month"].dt.month
print("\nMonthly climatology 1991-2020, base 21 C: CDD (degree-days per month) / tmean C")
clim = m[m["month"].dt.year.between(1991, 2020)].groupby(["country", "mon"])[["cdd", "tmean_C"]].mean()
print(clim.unstack("country").round(0).to_string())

print("\nHottest summers (JJA CDD, base 21 C), top 6 per country, with anomaly vs 1991-2020:")
jja = m[m["mon"].isin([6, 7, 8])].groupby(["country", m["month"].dt.year])["cdd"].sum()
for k in COUNTRIES:
    s = jja.loc[k]
    base = s.loc[1991:2020].mean()
    top = s.sort_values(ascending=False).head(6)
    print(f"  {k}: " + ", ".join(f"{y} ({v - base:+.0f})" for y, v in top.items())
          + f"   | 1991-2020 mean {base:.0f}")
