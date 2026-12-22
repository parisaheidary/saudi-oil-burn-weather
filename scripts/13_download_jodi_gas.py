"""Download the JODI-Gas World Database (CSV) and check what Saudi Arabia reports.

  python scripts/13_download_jodi_gas.py

The CSV link comes from the public file list behind the JODI-Gas download page. If that
stops working, download the csv by hand from
  https://www.jodidata.org/gas/database/data-downloads.aspx
put the .csv or .zip in data/raw/jodi_gas/ and run this script again.
To force a fresh download, run with --refresh.

Raw:    data/raw/jodi_gas/
Subset: data/processed/jodi_gas_sa.csv   (Saudi Arabia, all flows and units)
Figure: figures/gas_sa_check.png

Flows: INDPROD production, TOTDEMO gross inland deliveries (all uses),
       MAINTOT the part of TOTDEMO used for electricity and heat.
Checks: coverage, months reported per year, summer peak, and repeated values
(an annual number spread evenly over 12 months has no monthly information)."""
import io
import re
import sys
import zipfile
from pathlib import Path
import pandas as pd
import requests
import matplotlib.pyplot as plt

# the JODI-Gas download page builds its links from this public file list
FILE_LIST = "https://api.publisher.jodidata.org/web/files/gas"
FILE_BASE = "https://www.jodidata.org/jodi-publisher/gas"
FLOWS = {"INDPROD": "production", "TOTDEMO": "total deliveries", "MAINTOT": "power and heat"}
KBOE_PER_MCM = 6.1      # approx: 1 million m3 of gas is about 6.1 thousand boe

PRJ = Path(__file__).resolve().parents[1]
RAW = PRJ / "data" / "raw" / "jodi_gas"
PROC = PRJ / "data" / "processed"
FIG = PRJ / "figures"
RAW.mkdir(parents=True, exist_ok=True)
HEAD = {"User-Agent": "Mozilla/5.0"}


def local_files():
    return sorted([f for f in RAW.iterdir() if f.suffix.lower() in (".csv", ".zip")],
                  key=lambda f: f.stat().st_mtime)


def download():
    r = requests.get(FILE_LIST, headers=HEAD, timeout=60)
    r.raise_for_status()
    info = r.json()
    pub = info["publicationId"]
    csv = [f["filename"] for f in info["files"] if f["format"] == "CSV"]
    print(f"  JODI-Gas publication {pub}, csv files: {csv}")
    u = f"{FILE_BASE}/{pub}/{csv[0]}"
    d = requests.get(u, headers=HEAD, timeout=300)
    d.raise_for_status()
    if d.content[:2] != b"PK":
        raise SystemExit(f"{u} did not return a zip file. First bytes: {d.content[:80]}")
    out = RAW / "jodi_gas.zip"
    out.write_bytes(d.content)
    print(f"  saved {out} ({len(d.content) / 1e6:.1f} MB)")


if "--refresh" in sys.argv or not local_files():
    download()
files = local_files()
if not files:
    raise SystemExit("\nNo gas data file. Download the csv by hand "
                     "(see the top of this script).")
src = files[-1]
print("reading", src)
if src.suffix.lower() == ".zip":
    with zipfile.ZipFile(src) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        print("  in zip:", names)
        gas = pd.concat([pd.read_csv(io.BytesIO(z.read(n)), dtype=str) for n in names], ignore_index=True)
else:
    gas = pd.read_csv(src, dtype=str)
gas.columns = [c.strip().upper() for c in gas.columns]
print("columns:", list(gas.columns))
need = {"REF_AREA", "TIME_PERIOD", "FLOW_BREAKDOWN", "UNIT_MEASURE", "OBS_VALUE"}
if not need <= set(gas.columns):
    raise SystemExit(f"missing columns: {need - set(gas.columns)}\n{gas.head()}")

sa = gas[gas["REF_AREA"] == "SA"].drop_duplicates().copy()
if sa.empty:
    raise SystemExit("Saudi Arabia is not in the file.")
sa["OBS_VALUE"] = pd.to_numeric(sa["OBS_VALUE"], errors="coerce")
sa["TIME_PERIOD"] = pd.to_datetime(sa["TIME_PERIOD"], format="%Y-%m")
sa.to_csv(PROC / "jodi_gas_sa.csv", index=False)
print(f"saved {PROC / 'jodi_gas_sa.csv'} ({len(sa)} rows)")

print("\nSaudi rows with a value, by flow and unit:")
print(sa.dropna(subset=["OBS_VALUE"]).groupby(["FLOW_BREAKDOWN", "UNIT_MEASURE"]).size().unstack(fill_value=0).to_string())

m3 = sa[(sa["UNIT_MEASURE"] == "M3") & sa["FLOW_BREAKDOWN"].isin(FLOWS)]
dup = m3.duplicated(["FLOW_BREAKDOWN", "TIME_PERIOD"]).sum()
if dup:
    print(f"WARNING: {dup} duplicate month/flow rows, using the first")
w = m3.pivot_table(index="TIME_PERIOD", columns="FLOW_BREAKDOWN", values="OBS_VALUE", aggfunc="first")
if w.empty:
    raise SystemExit("\nSaudi Arabia reports no M3 values for production, deliveries or power.")
w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="MS"))
perday = w.div(w.index.days_in_month, axis=0)          # million m3 per day

print("\nCoverage (million m3 per day):")
for f in FLOWS:
    if f not in perday or perday[f].dropna().empty:
        print(f"  {f:8s} {FLOWS[f]:16s}: NOT REPORTED")
        continue
    s = perday[f].dropna()
    print(f"  {f:8s} {FLOWS[f]:16s}: {s.index[0]:%Y-%m} to {s.index[-1]:%Y-%m}, {len(s)} values, "
          f"{perday[f].loc[s.index[0]:s.index[-1]].isna().sum()} gaps, {(s == 0).sum()} zeros, "
          f"mean {s.mean():.0f}, Aug {s[s.index.month == 8].mean():.0f} vs Jan {s[s.index.month == 1].mean():.0f}")

yr = w.index.year
print("\nPer year: months reported / different daily rates (few different = annual number spread out)")
tab = pd.DataFrame({f: perday[f].groupby(yr).count().astype(str) + " / " +
                    perday[f].round(1).groupby(yr).nunique().astype(str) for f in FLOWS if f in perday})
print(tab.to_string())
print("\nYearly mean (million m3 per day):")
print(perday.groupby(yr).mean().round(0).to_string())
if "ASSESSMENT_CODE" in m3.columns:
    print("\nJODI assessment codes (1 = comparable, 2 = use with caution, 3 = not assessed):")
    print(m3.dropna(subset=["OBS_VALUE"]).groupby(["FLOW_BREAKDOWN", "ASSESSMENT_CODE"]).size()
          .unstack(fill_value=0).to_string())

# gas next to power liquids, same unit
j = pd.read_csv(PROC / "jodi_gulf.csv", parse_dates=["TIME_PERIOD"])
j = j[(j.REF_AREA == "SA") & (j.UNIT_MEASURE == "KBD")]
crude = j[(j.ENERGY_PRODUCT == "CRUDEOIL") & (j.FLOW_BREAKDOWN == "DIRECUSE")].set_index("TIME_PERIOD")["OBS_VALUE"]
fo = j[(j.ENERGY_PRODUCT == "RESFUEL") & (j.FLOW_BREAKDOWN == "TOTDEMO")].set_index("TIME_PERIOD")["OBS_VALUE"]
fig, ax = plt.subplots(figsize=(14, 5))
(crude + fo).dropna().plot(ax=ax, color="k", lw=1.5, label="crude + fuel oil")
for f in FLOWS:
    if f in perday and perday[f].notna().any():
        (perday[f] * KBOE_PER_MCM).plot(ax=ax, lw=1.3, label=f"gas: {FLOWS[f]}")
ax.set_ylabel("thousand boe per day (gas approx.)")
ax.set_xlabel("")
ax.set_title("Saudi Arabia: gas (JODI-Gas) and power liquids (JODI-Oil)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(FIG / "gas_sa_check.png", dpi=150)
print(f"\nsaved {FIG / 'gas_sa_check.png'}")
plt.show()
