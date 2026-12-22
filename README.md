# Does weather help forecast Saudi oil burn?

Saudi Arabia burns crude and fuel oil to make electricity, mostly for air conditioning. Oil
burned at home is oil not exported, so traders follow it. I tested how much temperature, and a
weather forecast, can improve a monthly estimate of that burn.

**Short answer: very little.** Even a perfect weather forecast lowers the monthly error by at
most about 5 thousand barrels per day (kb/d), on errors of 65 to 112 kb/d. The latest published
oil data lowers it by about 20 kb/d.

![Saudi crude + fuel oil, tested on 2019-2025](figures/level_crude_fueloil.png)

## Findings

1. **Temperature does not beat the calendar for crude burn.** Burn has a strong summer peak, but
   the month of the year already explains it.
2. **The value of a weather forecast has a low ceiling.** Replacing normal weather with the
   weather that really happened improves the error by 0.6 to 5.4 kb/d. No forecast can do better
   than that with this model.
3. **Recent data is worth more than weather.** Correcting the model with the latest JODI months
   (respecting the publication delay) cuts the 2019-2025 error for crude + fuel oil from 112 to
   90 kb/d.
4. **There is a weather signal, but it is in crude + fuel oil together, not in crude alone.** A
   very hot summer adds roughly 55 kb/d.
5. **Humidity adds nothing beyond temperature** at this scale. I tested four ways to include it.
6. **Gas covered the growth in power.** Its share of electricity went from 43% in 2009 to 63% in
   2024. Hotter years use more power, but oil follows the season and the fuel mix more than it
   follows the weather.

## Results

Mean absolute error in kb/d. "Leave one year out" predicts each year of 2009-2025 from the other
16. "2019-2025" is predicted by a model fitted only on 2009-2018. 2026 is left out because of the
Hormuz disruption.

**Crude + fuel oil** (mean 933 kb/d)

| Model | Leave one year out | 2019-2025 |
|---|---|---|
| Month + trend | 86.2 | 113.4 |
| + temperature, normal weather | 87.2 | 112.1 |
| + temperature, perfect weather | 85.2 | 106.7 |
| + normal weather and latest JODI months | **82.4** | **90.0** |
| + perfect weather and latest JODI months | 80.5 | 85.6 |

**Crude only** (mean 477 kb/d)

| Model | Leave one year out | 2019-2025 |
|---|---|---|
| Month + trend | 65.3 | 66.7 |
| + temperature, normal weather | 65.4 | 68.6 |
| + temperature, perfect weather | 64.9 | 67.1 |
| + normal weather and latest JODI months | 65.0 | 74.9 |

**Is there any weather signal?** Extra burn when a month is hotter than usual, after removing the
level of each year and the normal season (per +1 cooling degree day per day):

| Series | Effect (kb/d) | p |
|---|---|---|
| Crude | +14 | 0.20 |
| Fuel oil | +29 | 0.01 |
| Crude + fuel oil | +42 | 0.002 |

**Humidity.** Month + trend + index, crude + fuel oil, using observed weather:

| Index | Leave one year out | 2019-2025 |
|---|---|---|
| Temperature only (CDD) | 85.2 | 106.7 |
| Heat index | 85.1 | 104.5 |
| Enthalpy | 86.6 | 109.2 |
| Temperature + fitted dewpoint weight | 85.6 | 106.7 |
| Temperature and specific humidity | 85.7 | 109.5 |

![Saudi electricity by fuel](figures/yearly_power_mix.png)

## Method

1. Daily mean 2 m temperature from ERA5 (0.25 degree, local days, 1991-2026).
2. Cooling degree days (CDD) in each grid cell: how far the daily mean is above a base
   temperature. The base is picked on the training years only.
3. Weighted by population and summed to one number per month for the country.
4. Linear model of monthly burn: month of the year + trend + CDD.
5. Correction with the latest published data: the mean model error over months 4 to 9 before the
   target month.
6. "Normal weather" uses only years before the target year, so it could be known in advance.

## Limits

- **Small sample.** 204 months, one country.
- **Crude burn may not be measured directly.** In JODI it equals production + imports - exports -
  refinery intake - stock change within 2 kb/d in 202 of 204 months, so it may be calculated as
  the remainder. Errors in the other numbers would then end up in burn.
- **Fuel oil is total demand, not only power.** From 2015 to 2024 JODI crude + fuel oil rose 13%
  while oil-fired electricity fell 15%.
- **No monthly gas data.** Saudi Arabia is not in the JODI-Gas database. Crude production as a
  stand-in for gas supply did not help.
- **The 4-month delay and 6-month window were chosen on the 2019-2025 test,** so 90 kb/d is a bit
  optimistic. All six settings I tried improved that test.
- **No real weather forecast was tested,** only the ceiling (perfect weather) and persistence.

## Run it

You need a free Google Earth Engine account.

```bash
conda env create -f environment.yml
conda activate gulfburn
earthengine authenticate
earthengine set_project YOUR_PROJECT_ID
```

Then run the scripts in order. Raw data is downloaded by the scripts and is not in this repo.

| Script | What it does |
|---|---|
| `03_gee_era5_t2m.py` | ERA5 daily temperature. Run again with `--var d2m` for dewpoint |
| `04_gee_population.py` | Population on the ERA5 grid |
| `05_download_jodi.py` | JODI oil data |
| `06_cdd_index.py` | Population-weighted monthly CDD |
| `07_baseline_model.py` | Season and temperature models for crude |
| `08_humidity_indices.py` | Heat index, enthalpy and other humidity indices |
| `09_compare_indices.py` | Compares all indices |
| `10_plot_predictions.py` | Actual vs predicted, and errors |
| `11_forecast_bounds.py` | Most a weather forecast could add |
| `12_level_model.py` | Correction with the latest published data |
| `13_download_jodi_gas.py` | Checks JODI-Gas for Saudi Arabia |
| `14_gas_proxy.py` | Crude production as a stand-in for gas |
| `15_yearly_power_mix.py` | Yearly electricity by fuel |
| `explore_temperature.py` | Maps and plots, run cell by cell in Spyder |

## Data

- ERA5: Copernicus Climate Change Service (C3S), through Google Earth Engine. Contains modified
  Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is
  responsible for any use of it.
- Oil data: Joint Organisations Data Initiative (JODI), www.jodidata.org, accessed December 2026.
- Population: CIESIN, Gridded Population of the World v4.11, through Google Earth Engine.
- Electricity by fuel: Our World in Data, based on Ember and the Energy Institute.
- Elevation: USGS GMTED2010. Country borders: Natural Earth.

## About

Independent project by Parisa Heidary, done on my own time. It is not connected to my employer
and is not investment advice.
