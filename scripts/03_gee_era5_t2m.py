"""Full ERA5 (land + sea, 0.25 deg) daily mean 2 m temperature from Google Earth Engine.
Source: ECMWF/ERA5/HOURLY. Daily means are computed on the GEE servers over UTC+3
local days (21 UTC previous day to 21 UTC), matching the CDS request.

  python scripts/03_gee_era5_t2m.py --test             # 1991-01 only, prints timing and checks
  python scripts/03_gee_era5_t2m.py                    # all months, 2 m temperature (t2m)
  python scripts/03_gee_era5_t2m.py --var d2m [--test] # same for 2 m dewpoint temperature

Resume: months already on disk are skipped. Failed months are retried once at the end;
rerun the script to retry again.
Output: data/raw/era5_gee/era5_t2m_dailymean_YYYY_MM.nc      (t2m, same layout as the CDS files)
        data/raw/era5_gee_d2m/era5_d2m_dailymean_YYYY_MM.nc  (d2m)"""
import os
import sys
import time
import calendar
import threading
from pathlib import Path
from datetime import date, datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import xarray as xr
import ee

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gulfgrid import NY, NX, LAT, LON, GEE_GRID

PROJECT = os.environ.get("EE_PROJECT")   # your Earth Engine project; None uses the one saved by "earthengine set_project"
COLLECTION = "ECMWF/ERA5/HOURLY"
VARS = {   # short name: (GEE band, output folder, long name)
    "t2m": ("temperature_2m", "era5_gee", "2 metre temperature, daily mean"),
    "d2m": ("dewpoint_temperature_2m", "era5_gee_d2m", "2 metre dewpoint temperature, daily mean"),
}
VAR = sys.argv[sys.argv.index("--var") + 1] if "--var" in sys.argv else "t2m"
if VAR not in VARS:
    raise SystemExit(f"--var must be one of {list(VARS)}")
BAND, OUT_DIR, LONG_NAME = VARS[VAR]
START_YEAR = 1991
UTC_OFFSET_H = 3
N_PARALLEL = 6
TIMEOUT_S = 300   # GEE calls can hang; a month averages ~720 hourly images

WRITE_LOCK = threading.Lock()   # HDF5/netCDF4 is not thread-safe: one write at a time

PRJ = Path(__file__).resolve().parents[1]
OUT = PRJ / "data" / "raw" / OUT_DIR
OUT.mkdir(parents=True, exist_ok=True)

ee.Initialize(project=PROJECT, opt_url="https://earthengine-highvolume.googleapis.com")
HOURLY = ee.ImageCollection(COLLECTION).select(BAND)
GRID = GEE_GRID


def all_months():
    t = date.today()
    last = (t.year, t.month - 1) if t.month > 1 else (t.year - 1, 12)
    return [(y, m) for y in range(START_YEAR, last[0] + 1) for m in range(1, 13) if (y, m) <= last]


def fname(y, m):
    return OUT / f"era5_{VAR}_dailymean_{y}_{m:02d}.nc"


def day_window(y, m, d):
    start = datetime(y, m, d) - timedelta(hours=UTC_OFFSET_H)   # local midnight in UTC
    return start, start + timedelta(hours=24)


def month_image(y, m):
    nd = calendar.monthrange(y, m)[1]
    imgs, names = [], []
    for d in range(1, nd + 1):
        s, e = day_window(y, m, d)
        imgs.append(HOURLY.filterDate(s.isoformat(), e.isoformat()).mean())
        names.append(f"d{d:02d}")
    return ee.ImageCollection.fromImages(imgs).toBands().rename(names), names


def download_month(y, m):
    img, names = month_image(y, m)
    arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": GRID})
    data = np.stack([arr[n] for n in names]).astype("float32")      # (day, lat, lon), K
    lat, lon = LAT, LON
    t = pd.date_range(f"{y}-{m:02d}-01", periods=len(names), freq="D")
    ds = xr.Dataset(
        {VAR: (("valid_time", "latitude", "longitude"), data,
                 {"units": "K", "long_name": LONG_NAME})},
        coords={"valid_time": t, "latitude": lat, "longitude": lon},
        attrs={"source": f"GEE {COLLECTION}, mean of 24 hourly fields per UTC+{UTC_OFFSET_H} local day",
               "created": datetime.now().isoformat(timespec="seconds")},
    )
    out = fname(y, m)
    tmp = out.with_suffix(".nc.part")
    with WRITE_LOCK:
        ds.to_netcdf(tmp)
        tmp.replace(out)


def fetch_with_timeout(ym):
    """Run one month in a daemon thread so a hung GEE call cannot block the run."""
    result = {}

    def work():
        try:
            download_month(*ym)
            result["ok"] = True
        except Exception as e:
            result["err"] = str(e).splitlines()[0][:200]

    th = threading.Thread(target=work, daemon=True)
    t0 = time.time()
    th.start()
    th.join(TIMEOUT_S)
    if th.is_alive():
        return False, f"timeout after {TIMEOUT_S} s"
    if "ok" in result:
        return True, f"{time.time() - t0:.0f} s"
    return False, result.get("err", "unknown error")


def run(months):
    todo = [ym for ym in months if not fname(*ym).exists()]
    print(f"{len(months)} months, {len(todo)} to download, {N_PARALLEL} parallel", flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=N_PARALLEL) as ex:
        futs = {ex.submit(fetch_with_timeout, ym): ym for ym in todo}
        for i, f in enumerate(as_completed(futs), 1):
            (y, m), (ok, msg) = futs[f], f.result()
            print(f"{time.strftime('%H:%M:%S')}  {y}-{m:02d}: {'ok' if ok else 'FAILED'} {msg}"
                  f"  ({i}/{len(todo)})", flush=True)
            if not ok:
                failed.append((y, m))
    return failed


if "--test" in sys.argv:
    y, m = 1991, 1
    s, _ = day_window(y, m, 1)
    _, e = day_window(y, m, calendar.monthrange(y, m)[1])
    n = HOURLY.filterDate(s.isoformat(), e.isoformat()).size().getInfo()
    print(f"hourly images in window: {n} (expected {24 * calendar.monthrange(y, m)[1]})")
    if fname(y, m).exists():
        fname(y, m).unlink()
    ok, msg = fetch_with_timeout((y, m))
    print("1991-01:", "ok" if ok else "FAILED", msg)
    if ok:
        ds = xr.open_dataset(fname(y, m))
        print(ds)
        t = ds[VAR] - 273.15
        print(f"{VAR} (C): min {float(t.min()):.1f}, mean {float(t.mean()):.1f}, "
              f"max {float(t.max()):.1f}, NaN count {int(t.isnull().sum())}")
    sys.exit(0)

def verify(months):
    """Delete files that are unreadable or incomplete so the run fetches them again."""
    bad = []
    for y, m in months:
        fp = fname(y, m)
        if not fp.exists():
            continue
        try:
            with xr.open_dataset(fp) as ds:
                t = ds[VAR]
                ok = (t.shape == (calendar.monthrange(y, m)[1], NY, NX)
                      and int(t.isnull().sum()) == 0
                      and 180 < float(t.min()) and float(t.max()) < 340)
        except Exception:
            ok = False
        if not ok:
            bad.append(f"{y}-{m:02d}")
            fp.unlink()
    for p in OUT.glob("*.part"):
        p.unlink()
    print(f"verify: {len(bad)} bad files removed {bad if bad else ''}", flush=True)


months = all_months()
verify(months)
failed = run(months)
if failed:
    print(f"\nRetrying {len(failed)} failed months once", flush=True)
    failed = run(failed)
verify(months)
done = sum(fname(*ym).exists() for ym in months)
print(f"\nFinished: {done} of {len(months)} months on disk. Still failed: {failed or 'none'}")
