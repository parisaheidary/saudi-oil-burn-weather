"""Humidity-aware cooling demand indices, population weighted, per country and month.

  python scripts/08_humidity_indices.py

Inputs: data/raw/era5_gee (t2m), data/raw/era5_gee_d2m (d2m), population grid.
First run also fetches mean elevation on the 0.25 deg grid from Earth Engine
(USGS/GMTED2010_FULL) to get surface pressure for the moisture calculation.

Indices, computed per cell per day, then population weighted per country, then summed
(degree-day style) or averaged (means) per month:
  cdd_T     base b      max(0, T - b)                         b = 18..30 C
  cdd_HI    base b      max(0, HI - b), NWS heat index           b = 18..34 C
  edd       setpoint s  max(0, h - h_in(s, 50% RH)), enthalpy    s = 22, 24, 26 C
                        degree days in kJ/kg x day
  cdd_eff   k, base b   max(0, T + k*(Td - 10) - b)             k = 0..1 step 0.1, b = 18..30
                        (k = 0 is plain CDD; k is fitted later on held-out years)
  means: T, Td, RH (%), q (g/kg), HI, h (kJ/kg)

Output: data/processed/humidity_indices_monthly.csv
        columns: month, country, index, k, base, value"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import regionmask

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gulfgrid import LAT, LON, NY, NX, GEE_GRID

COUNTRIES = {"SA": "Saudi Arabia", "IQ": "Iraq", "KW": "Kuwait"}
BASES_T = list(range(18, 31))
BASES_HI = list(range(18, 35))
SETPOINTS = [22, 24, 26]
KS = [round(0.1 * i, 1) for i in range(11)]
TD_REF = 10.0

PRJ = Path(__file__).resolve().parents[1]
RAW = PRJ / "data" / "raw"
ELEV = RAW / "population" / "gmted2010_mean_elev_0p25.nc"
OUT = PRJ / "data" / "processed" / "humidity_indices_monthly.csv"

# ---------------- elevation -> surface pressure ----------------
if not ELEV.exists():
    import ee
    ee.Initialize(project=os.environ.get("EE_PROJECT"), opt_url="https://earthengine-highvolume.googleapis.com")
    img = (ee.Image("USGS/GMTED2010_FULL").select("mea").unmask(0)
           .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=65535).rename("elev"))
    arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": GEE_GRID})
    xr.Dataset({"elev": (("latitude", "longitude"), np.asarray(arr["elev"], dtype="float64"),
                         {"units": "m"})},
               coords={"latitude": LAT, "longitude": LON},
               attrs={"source": "GEE USGS/GMTED2010_FULL band mea, mean to 0.25 deg"}).to_netcdf(ELEV)
    print("saved", ELEV)
elev = xr.open_dataset(ELEV)["elev"].values
p_kpa = 101.325 * (1 - 2.25577e-5 * np.clip(elev, 0, None)) ** 5.25588      # standard atmosphere
print(f"elevation range {elev.min():.0f} to {elev.max():.0f} m, pressure {p_kpa.min():.1f} to {p_kpa.max():.1f} kPa")

# ---------------- population weights (same as 06_cdd_index.py) ----------------
pop = xr.open_dataset(RAW / "population" / "gpw_v411_unwpp_2020_pop_0p25.nc")["pop"].load()
ne = regionmask.defined_regions.natural_earth_v5_1_2
ctry = ne.countries_50[list(COUNTRIES.values())]
frac_c = ctry.mask_3D_frac_approx(pop.longitude, pop.latitude)
frac_land = ne.land_50.mask_3D_frac_approx(pop.longitude, pop.latitude).max("region")
codes = {v: k for k, v in COUNTRIES.items()}
region_codes = [codes[str(n)] for n in frac_c["names"].values]
share = (frac_c / frac_land.where(frac_land > 0)).clip(max=1).fillna(0)
w = (pop * share).transpose("region", "latitude", "longitude").values      # (region, lat, lon)
wn = w / w.sum(axis=(1, 2), keepdims=True)
print("weights (M):", {c: round(float(w[i].sum()) / 1e6, 1) for i, c in enumerate(region_codes)})


# ---------------- physics ----------------
def vapour_pressure(td_c):
    return 0.61094 * np.exp(17.625 * td_c / (td_c + 243.04))           # kPa, Magnus


def enthalpy(t_c, e_kpa, p):
    wmix = 0.622 * e_kpa / (p - e_kpa)                                    # kg/kg
    return 1.006 * t_c + wmix * (2501.0 + 1.86 * t_c), wmix                # kJ/kg dry air


def heat_index_c(t_c, rh):
    """NWS heat index (Rothfusz regression with Steadman simple form and adjustments)."""
    t = t_c * 9 / 5 + 32
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + rh * 0.094)
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
          - 0.00683783 * t ** 2 - 0.05481717 * rh ** 2 + 0.00122874 * t ** 2 * rh
          + 0.00085282 * t * rh ** 2 - 0.00000199 * t ** 2 * rh ** 2)
    low = (rh < 13) & (t >= 80) & (t <= 112)
    hi = np.where(low, hi - ((13 - rh) / 4) * np.sqrt(np.clip(17 - np.abs(t - 95), 0, None) / 17), hi)
    high = (rh > 85) & (t >= 80) & (t <= 87)
    hi = np.where(high, hi + ((rh - 85) / 10) * ((87 - t) / 5), hi)
    hi = np.where(0.5 * (simple + t) < 80, 0.5 * (simple + t), hi)
    return (hi - 32) * 5 / 9


# indoor setpoint enthalpy: s C at 50% RH, at each cell's surface pressure (lat, lon)
h_in = {s: enthalpy(np.float64(s), 0.5 * vapour_pressure(np.float64(s)), p_kpa)[0] for s in SETPOINTS}


def wmean(field):
    """field (day, lat, lon) -> (day, region) population-weighted mean."""
    return np.einsum("tyx,ryx->tr", field, wn)


# ---------------- loop over years ----------------
tfiles = sorted((RAW / "era5_gee").glob("era5_t2m_dailymean_*.nc"))
dfiles = sorted((RAW / "era5_gee_d2m").glob("era5_d2m_dailymean_*.nc"))
assert [f.name[-10:] for f in tfiles] == [f.name[-10:] for f in dfiles], "t2m and d2m months differ"
years = sorted({int(f.name[-10:-6]) for f in tfiles})
print(f"{len(tfiles)} months, {years[0]}-{years[-1]}", flush=True)

keys = ["month", "country", "index", "k", "base"]
monthly_parts = []
for y in years:
    tf = [f for f in tfiles if int(f.name[-10:-6]) == y]
    df_ = [f for f in dfiles if int(f.name[-10:-6]) == y]
    T = xr.open_mfdataset(tf, combine="by_coords")["t2m"].load()
    Td = xr.open_mfdataset(df_, combine="by_coords")["d2m"].load()
    assert np.array_equal(T.valid_time, Td.valid_time)
    time = pd.DatetimeIndex(T.valid_time.values)
    t = T.values.astype("float64") - 273.15
    td = np.minimum(Td.values.astype("float64") - 273.15, t)              # dewpoint cannot exceed T
    e = vapour_pressure(td)
    rh = np.clip(100 * e / vapour_pressure(t), 0, 100)
    h, wmix = enthalpy(t, e, p_kpa)
    hi = heat_index_c(t, rh)

    cols = {}
    for name, f in [("mean_T", t), ("mean_Td", td), ("mean_RH", rh), ("mean_q", 1000 * wmix / (1 + wmix)),
                    ("mean_HI", hi), ("mean_h", h)]:
        cols[(name, np.nan, np.nan)] = wmean(f)
    for b in BASES_T:
        cols[("cdd_T", np.nan, b)] = wmean(np.maximum(t - b, 0))
    for b in BASES_HI:
        cols[("cdd_HI", np.nan, b)] = wmean(np.maximum(hi - b, 0))
    for s in SETPOINTS:
        cols[("edd", np.nan, s)] = wmean(np.maximum(h - h_in[s], 0))
    for k in KS:
        teff = t + k * (td - TD_REF)
        for b in BASES_T:
            cols[("cdd_eff", k, b)] = wmean(np.maximum(teff - b, 0))

    month = time.to_period("M").to_timestamp()
    parts = []
    for (idx, k, b), arr in cols.items():
        for i, c in enumerate(region_codes):
            s_ = pd.Series(arr[:, i], index=month)
            agg = s_.groupby(level=0).mean() if idx.startswith("mean_") else s_.groupby(level=0).sum()
            parts.append(pd.DataFrame({"month": agg.index, "country": c, "index": idx,
                                       "k": k, "base": b, "value": agg.values}))
    monthly_parts.append(pd.concat(parts, ignore_index=True))
    print(f"  {y} done", flush=True)

monthly = pd.concat(monthly_parts, ignore_index=True).sort_values(keys)
monthly.to_csv(OUT, index=False, float_format="%.4f")
print(f"saved {OUT} ({len(monthly)} rows)")

# ---------------- checks ----------------
sa = monthly[(monthly.country == "SA") & monthly["index"].str.startswith("mean_")]
clim = sa[sa.month.dt.year.between(1991, 2020)].assign(mon=lambda x: x.month.dt.month) \
    .pivot_table(index="mon", columns="index", values="value", aggfunc="mean")
print("\nSaudi pop-weighted monthly climatology 1991-2020:")
print(clim[["mean_T", "mean_Td", "mean_RH", "mean_q", "mean_HI", "mean_h"]].round(1).to_string())
