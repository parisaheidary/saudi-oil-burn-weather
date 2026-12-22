"""Population count on the ERA5 0.25 deg grid, from GPW v4.11 (UN WPP-adjusted, 2020)
via Google Earth Engine. GEE sums the native ~1 km pixels into each 0.25 deg cell on
its servers, so no NASA Earthdata login and no large download.

  python scripts/04_gee_population.py

Output: data/raw/population/gpw_v411_unwpp_2020_pop_0p25.nc  (people per 0.25 deg cell, grid from src/gulfgrid.py)
Check: total population inside Saudi Arabia and Iraq (country masks from Natural Earth)."""
from pathlib import Path
import numpy as np
import xarray as xr
import regionmask
import os
import sys
import ee

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gulfgrid import NY, NX, LAT, LON, GEE_GRID

PROJECT = os.environ.get("EE_PROJECT")   # your Earth Engine project; None uses the one saved by "earthengine set_project"
COLLECTION = "CIESIN/GPWv411/GPW_UNWPP-Adjusted_Population_Count"
YEAR = 2020

PRJ = Path(__file__).resolve().parents[1]
OUT = PRJ / "data" / "raw" / "population" / f"gpw_v411_unwpp_{YEAR}_pop_0p25.nc"

ee.Initialize(project=PROJECT, opt_url="https://earthengine-highvolume.googleapis.com")
col = ee.ImageCollection(COLLECTION).filter(ee.Filter.calendarRange(YEAR, YEAR, "year"))
img = ee.Image(col.first())
bands = img.bandNames().getInfo()
print("bands:", bands)
band = bands[0]
native = img.select(band).projection()
print("native scale (m):", native.nominalScale().getInfo())

# Sum native pixels into 0.25 deg cells. Ocean pixels are masked in GPW: count them as 0.
pop = (img.select(band).unmask(0)
       .reduceResolution(reducer=ee.Reducer.sum().unweighted(), maxPixels=65535)
       .rename("pop"))
grid = GEE_GRID
arr = ee.data.computePixels({"expression": pop, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
data = np.asarray(arr["pop"], dtype="float64")

lat, lon = LAT, LON
ds = xr.Dataset(
    {"pop": (("latitude", "longitude"), data,
             {"units": "people per cell", "long_name": f"population count {YEAR}"})},
    coords={"latitude": lat, "longitude": lon},
    attrs={"source": f"GEE {COLLECTION}, band {band}, year {YEAR}, "
                     "native pixels summed to 0.25 deg (reduceResolution, unweighted sum)"},
)
OUT.parent.mkdir(parents=True, exist_ok=True)
ds.to_netcdf(OUT)
print("saved", OUT)

# Checks
print(f"\nbox total: {data.sum() / 1e6:.1f} M people, max cell {data.max() / 1e6:.2f} M, "
      f"cells with > 0 people: {(data > 0).sum()} of {data.size}")
countries = regionmask.defined_regions.natural_earth_v5_1_2.countries_50
mask = countries.mask(ds.longitude, ds.latitude)
for name in ["Saudi Arabia", "Iraq", "Kuwait", "United Arab Emirates"]:
    num = countries.map_keys(name)
    p = ds["pop"].where(mask == num)
    print(f"{name}: {float(p.sum()) / 1e6:.1f} M people in {int((mask == num).sum())} cells")
    v = np.nan_to_num(p.values, nan=-1).ravel()
    for i, k in enumerate(np.argsort(v)[::-1][:3]):
        iy, ix = np.unravel_index(k, p.shape)
        print(f"   top cell {i + 1}: {v[k] / 1e6:.2f} M at {lat[iy]:.2f}N {lon[ix]:.2f}E")
