"""Download the JODI-Oil World Database annual CSVs (primary and secondary) and pull out
Saudi Arabia, Iraq and the other Gulf countries (KW, AE, QA, BH, OM, IR).

  python scripts/05_download_jodi.py

Raw files:  data/raw/jodi/primary_YYYY.csv, secondary_YYYY.csv  (all countries, as published)
Subset:     data/processed/jodi_gulf.csv  (Gulf countries, all products, flows and units)
The current year is always re-downloaded (JODI updates around the 20th of each month);
past years are skipped if already on disk. Rerun with --refresh to re-download everything
(JODI revises past months)."""
import sys
from pathlib import Path
from datetime import date
import requests
import pandas as pd

BASE = "https://www.jodidata.org/_resources/files/downloads/oil-data/annual-csv"
FIRST_YEAR = 2002
COUNTRIES = ["SA", "IQ", "KW", "AE", "QA", "BH", "OM", "IR"]

PRJ = Path(__file__).resolve().parents[1]
RAW = PRJ / "data" / "raw" / "jodi"
PROC = PRJ / "data" / "processed"
RAW.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)
this_year = date.today().year
refresh = "--refresh" in sys.argv


def url(table, year):
    # the current-year file has a different name on the JODI site
    name = f"{table}year{year}.csv" if year == this_year else f"{year}.csv"
    return f"{BASE}/{table}/{name}"


frames = []
for table in ["primary", "secondary"]:
    for year in range(FIRST_YEAR, this_year + 1):
        out = RAW / f"{table}_{year}.csv"
        if refresh or year == this_year or not out.exists():
            r = requests.get(url(table, year), timeout=120)
            if r.status_code != 200:
                print(f"  {table} {year}: HTTP {r.status_code}, skipped")
                continue
            out.write_bytes(r.content)
            print(f"  {table} {year}: downloaded {len(r.content) / 1e6:.1f} MB")
        df = pd.read_csv(out, dtype=str)
        df.columns = [c.strip().upper() for c in df.columns]
        if "REF_AREA" not in df.columns:
            raise SystemExit(f"Unexpected columns in {out.name}: {list(df.columns)}")
        df = df[df["REF_AREA"].isin(COUNTRIES)].copy()
        df["TABLE"] = table
        frames.append(df)

jodi = pd.concat(frames, ignore_index=True)
print("\ncolumns:", list(jodi.columns))
jodi["OBS_VALUE"] = pd.to_numeric(jodi["OBS_VALUE"], errors="coerce")
jodi["TIME_PERIOD"] = pd.to_datetime(jodi["TIME_PERIOD"], format="%Y-%m")
jodi = jodi.drop_duplicates().sort_values(["REF_AREA", "TABLE", "ENERGY_PRODUCT",
                                           "FLOW_BREAKDOWN", "UNIT_MEASURE", "TIME_PERIOD"])
out = PROC / "jodi_gulf.csv"
jodi.to_csv(out, index=False)
print(f"saved {out}  ({len(jodi)} rows)")

# Summary of the series we need, in thousand barrels per day (KBD)
print("\nUnits present:", sorted(jodi["UNIT_MEASURE"].dropna().unique()))
targets = [("primary", "CRUDEOIL", "DIRECUSE"),     # crude burned directly (mostly power)
           ("secondary", "RESFUEL", "TOTDEMO"),     # fuel oil demand
           ("primary", "CRUDEOIL", "INDPROD"),      # crude production (context)
           ("primary", "CRUDEOIL", "TOTEXPSB")]     # crude exports (context)
for ctry in COUNTRIES:
    print(f"\n=== {ctry} ===")
    for table, prod, flow in targets:
        s = jodi[(jodi["REF_AREA"] == ctry) & (jodi["TABLE"] == table) &
                 (jodi["ENERGY_PRODUCT"] == prod) & (jodi["FLOW_BREAKDOWN"] == flow) &
                 (jodi["UNIT_MEASURE"] == "KBD")].set_index("TIME_PERIOD")["OBS_VALUE"]
        if s.empty:
            print(f"  {prod} {flow}: no KBD data")
            continue
        full = pd.date_range(s.index.min(), s.index.max(), freq="MS")
        n_missing = full.difference(s.dropna().index).size
        aug = s[s.index.month == 8].mean()
        jan = s[s.index.month == 1].mean()
        s = s.dropna()
        if s.empty:
            print(f"  {prod} {flow}: only empty values")
            continue
        print(f"  {prod:8s} {flow:8s}: {s.index.min():%Y-%m} to {s.index.max():%Y-%m}, "
              f"{s.notna().sum()} values, {n_missing} missing months, "
              f"mean Aug {aug:.0f} vs Jan {jan:.0f} kb/d, last 3: "
              f"{', '.join(f'{v:.0f}' for v in s.tail(3).values)}")

# Crude direct use: reported months per year, to see where the gaps are
cd = jodi[(jodi["TABLE"] == "primary") & (jodi["ENERGY_PRODUCT"] == "CRUDEOIL") &
          (jodi["FLOW_BREAKDOWN"] == "DIRECUSE") & (jodi["UNIT_MEASURE"] == "KBD")].dropna(subset=["OBS_VALUE"])
tab = (cd.assign(year=cd["TIME_PERIOD"].dt.year)
         .pivot_table(index="year", columns="REF_AREA", values="OBS_VALUE", aggfunc="count")
         .reindex(columns=COUNTRIES).fillna(0).astype(int))
print("\nCrude direct use (KBD): months reported per year")
print(tab.to_string())
