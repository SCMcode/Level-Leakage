"""
Data, regressors and settings of the study for the four markets DK1, DE-LU, FR and ES.

The scripts are in the project folder, the data in data/, the cached forecasts in mk/, and the tables
(results_out.txt) and figures are written to the project folder.

  data.py        data, regressors and settings (this file)
  decisions.py   the three decisions and their daily costs
  models.py      the forecasting models
  run_models.py  runs all forecasts and caches them in mk/
  tables.py      Tables 3 to 8 of the paper, written to results_out.txt
  figures.py     Figures 1 to 3 of the paper

Sources, in data/:
  entsoe_{zone}.csv   hourly day-ahead prices and day-ahead forecasts of load, onshore wind, offshore
                      wind and solar generation, UTC, October 2018 to September 2025, from the File
                      Library of the ENTSO-E Transparency Platform
  fuels.csv           daily closing prices of TTF gas, Rotterdam coal, Brent oil and EUA futures,
                      common to the four markets

build_panel(zone) returns one row per delivery day and hour on local days (Europe/Brussels, the same
clock as Copenhagen, Paris and Madrid). As in Lago et al. (2021), the two prices of the duplicated
autumn hour are averaged and the missing spring hour is interpolated from its neighbours. A gap of
at most one hour in the prices and of at most 6 hours in a forecast is interpolated linearly, and days
with a longer gap are dropped. A wind or solar series is zero before it starts (offshore
wind in FR before 2022 and in ES), and later gaps stay missing. Two data errors are corrected.
The French solar forecast is published one hour late from 28 March to 31 October 2021 and is shifted
back by one hour, and a solar forecast in an hour and calendar month in which it is zero on at least
90% of the days is set to zero, which removes isolated night-time values.

features(panel) adds the regressors available before the noon auction on day d-1: prices of d-1,
d-2 and d-7, daily summaries of the prices of d-1, and the fuel and carbon prices of the last close
on or before d-2 (weekends and holidays carry the previous close). model_frame adds the within-day
deviations of the hour-specific regressors and the level and shape targets.
"""
import os

import pandas as pd

ZONES = ["DK1", "DE_LU", "FR", "ES"]
NAMES = {"DK1": "DK1", "DE_LU": "DE-LU", "FR": "FR", "ES": "ES"}
TEST_START, TEST_END = "2021-01-01", "2025-09-30"  # hourly day-ahead market until 30 September 2025
WINDOW = 730  # days in the rolling estimation window, re-estimated monthly
CRISIS = ("2021-07-01", "2022-12-31")  # energy crisis, shaded in the figures
PERIODS = {"2021H1": ("2021-01-01", "2021-06-30"), "2021H2-2022": ("2021-07-01", "2022-12-31"),
           "2023-2024": ("2023-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-09-30")}
ROOT = os.path.dirname(os.path.abspath(__file__))  # scripts, results_out.txt and figures
DATA = os.path.join(ROOT, "data")  # entsoe_{zone}.csv and fuels.csv
MK = os.path.join(ROOT, "mk")  # forecasts of run_models.py
TZ = "Europe/Brussels"
FUELS = ["gas", "coal", "oil", "eua"]

# regressors: hour-specific, daily, and the information groups of the forecast pool
BASE = ["hour", "dow", "p_lag1", "p_lag2", "p_lag7", "p_mean1", "p_min1", "p_max1", "p_last1", "p_mean7"]
GROUP_FEATS = [FUELS, ["on_da", "off_da", "sol_da", "wind_day", "sol_day"], ["load_da", "load_day"]]
DEV = ["dev_lag1", "dev_lag7", "dev_on", "dev_off", "dev_sol", "dev_load"]
DAILY = ["p_mean1", "p_min1", "p_max1", "p_last1", "p_mean7"] + FUELS + ["wind_day", "sol_day", "load_day"]
RENEW = ["on_da", "off_da", "sol_da", "wind_day", "sol_day", "dev_on", "dev_off", "dev_sol"]
HOURLY = ["p_lag1", "p_lag2", "p_lag7", "on_da", "off_da", "sol_da", "load_da"] + DEV

# the four designs of hour-by-hour ridge: (cache tag, hour-specific regressors, daily regressors)
DESIGNS = {
    "full": ("full", HOURLY, DAILY),
    "no renewables": ("no_renewables", [c for c in HOURLY if c not in RENEW], [c for c in DAILY if c not in RENEW]),
    "daily + own-price lags": ("daily_plus_own-price_lags", ["p_lag1", "p_lag2", "p_lag7", "dev_lag1", "dev_lag7"],
                               DAILY),
    "common daily features": ("common_daily_features", [], DAILY),
}


def feats_of(mask):
    """Regressors of information set mask (bit 0 fuels, bit 1 renewables, bit 2 load) for the pool."""
    return BASE + sum((GROUP_FEATS[g] for g in range(3) if mask >> g & 1), [])


FULL = feats_of(7) + DEV  # regressors of gradient boosting and pooled ridge, with the hour as a feature


def fill_gaps(s, n):
    """Linear interpolation of the gaps of at most n consecutive missing values, longer gaps stay missing."""
    miss = s.isna()
    run = miss.groupby((~miss).cumsum()).transform("sum")
    return s.interpolate(limit_area="inside").where(~miss | (run <= n))


def build_panel(zone):
    x = pd.read_csv(f"{DATA}/entsoe_{zone}.csv", parse_dates=["time_utc"], index_col=0)
    for c in ["wind_onshore_forecast", "wind_offshore_forecast", "solar_forecast"]:
        if c not in x or x[c].isna().all():
            x[c] = 0.0
        else:  # zero before the series starts, later gaps stay missing
            x.loc[x.index < x[c].first_valid_index(), c] = 0.0
    t = x.index.tz_convert(TZ).tz_localize(None)
    df = pd.DataFrame({"date": t.normalize(), "hour": t.hour, "price": x["price"].values,
                       "load_da": x["load_forecast"].values, "on_da": x["wind_onshore_forecast"].values,
                       "off_da": x["wind_offshore_forecast"].values, "sol_da": x["solar_forecast"].values})
    df = df.groupby(["date", "hour"]).mean()  # the two prices of the duplicated autumn hour are averaged
    df = df.reindex(pd.MultiIndex.from_product([df.index.get_level_values(0).unique(), range(24)],
                                               names=["date", "hour"]))
    df["price"] = fill_gaps(df["price"], 1)  # the missing spring hour
    for c in ["load_da", "on_da", "off_da", "sol_da"]:
        df[c] = fill_gaps(df[c], 6)
    df = df.reset_index()
    df = df[df.groupby("date")["price"].transform("count") == 24].reset_index(drop=True)
    if zone == "FR":  # the published solar forecast is one hour late in summer time 2021
        w = df.pivot(index="date", columns="hour", values="sol_da")
        bad = (w.index >= "2021-03-28") & (w.index <= "2021-10-31")
        w.loc[bad] = w.loc[bad].shift(-1, axis=1).fillna(0.0).values
        df["sol_da"] = w.stack().reindex(pd.MultiIndex.from_frame(df[["date", "hour"]])).values
    zero = (df["sol_da"] == 0).groupby([df["date"].dt.month, df["hour"]]).transform("mean")
    df.loc[zero >= 0.9, "sol_da"] = 0.0  # isolated non-zero night-time solar forecasts
    return df


def features(panel):
    P = panel.pivot(index="date", columns="hour", values="price")
    P = P.reindex(pd.date_range(P.index.min(), P.index.max(), freq="D"))
    lag = lambda k: P.shift(k)
    day = pd.DataFrame(index=P.index)
    day["p_mean1"], day["p_min1"], day["p_max1"] = lag(1).mean(axis=1), lag(1).min(axis=1), lag(1).max(axis=1)
    day["p_last1"] = lag(1)[23]
    day["p_mean7"] = P.shift(1).mean(axis=1).rolling(7).mean()
    fuels = pd.read_csv(f"{DATA}/fuels.csv", parse_dates=["date"], index_col="date")[FUELS]
    fuels = fuels.reindex(fuels.index.union(P.index)).ffill().reindex(P.index)
    for c in FUELS:
        day[c] = fuels[c].shift(2)  # last close on or before d-2
    df = panel[["date", "hour", "price", "load_da", "on_da", "off_da", "sol_da"]].copy()
    for k in [1, 2, 7]:
        df[f"p_lag{k}"] = lag(k).stack().reindex(pd.MultiIndex.from_frame(df[["date", "hour"]])).values
    df = df.merge(day, left_on="date", right_index=True, how="left")
    g = df.groupby("date")
    df["wind_day"] = g["on_da"].transform("sum") + g["off_da"].transform("sum")
    df["sol_day"] = g["sol_da"].transform("sum")
    df["load_day"] = g["load_da"].transform("mean")
    df["dow"] = df["date"].dt.dayofweek
    return df


def model_frame(panel):
    df = features(panel)
    g = df.groupby("date")
    df["dev_lag1"] = df["p_lag1"] - df["p_mean1"]
    df["dev_lag7"] = df["p_lag7"] - g["p_lag7"].transform("mean")
    for c, d in [("on_da", "dev_on"), ("off_da", "dev_off"), ("sol_da", "dev_sol"), ("load_da", "dev_load")]:
        df[d] = df[c] - g[c].transform("mean")
    df["level"] = g["price"].transform("mean")
    df["shape"] = df["price"] - df["level"]
    df = df.dropna(subset=FULL + ["price"])
    return df[df.groupby("date")["hour"].transform("count") == 24].reset_index(drop=True)


def design_tables(df, hv, daily_cols):
    """Prices (days x 24), hour-specific regressors (one days x 24 table each), daily regressors and
    weekday dummies of a ridge design."""
    Y = df.pivot(index="date", columns="hour", values="price")
    days = df.drop_duplicates("date").set_index("date").reindex(Y.index)
    dm = pd.get_dummies(days["dow"]).reindex(columns=range(7), fill_value=0).astype(float)
    hourly = {c: df.pivot(index="date", columns="hour", values=c).reindex(Y.index) for c in hv}
    return Y, hourly, days[daily_cols], dm


def cache(name):
    """Forecasts cached by run_models.py as mk/{name}.pkl."""
    return pd.read_pickle(os.path.join(MK, f"{name}.pkl"))


def fuel_cost(panel):
    """Gas and EUA prices of the last close on or before d-2 by delivery day, for the fuel option of
    the decisions."""
    return features(panel).drop_duplicates("date").set_index("date")[["gas", "eua"]]