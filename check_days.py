"""
Data checks for Section 4.1. Run from the project folder: python check_days.py

For each market: the missing hourly prices on local days other than the hour skipped at the spring change
to summer time, and the test days that are dropped, with the reason.
"""
import pandas as pd

import data

cal = pd.date_range(data.TEST_START, data.TEST_END)
fc = ["load_da", "on_da", "off_da", "sol_da"]
for z in data.ZONES:
    # missing local hours of the raw prices, before any interpolation
    x = pd.read_csv(f"{data.DATA}/entsoe_{z}.csv", parse_dates=["time_utc"], index_col=0)
    t = x.index.tz_convert(data.TZ).tz_localize(None)
    p = pd.Series(x["price"].values, index=pd.MultiIndex.from_arrays([t.normalize(), t.hour], names=["date", "hour"]))
    p = p.groupby(level=[0, 1]).mean()
    p = p.reindex(pd.MultiIndex.from_product([p.index.get_level_values(0).unique(), range(24)], names=["date", "hour"]))
    miss = p[p.isna()].index.to_frame(index=False)
    spring = (miss.date.dt.month == 3) & (miss.date.dt.dayofweek == 6) & (miss.date.dt.day >= 25) & (miss.hour == 2)
    other = miss[~spring]
    test = other[other.date.isin(cal)]
    print(f"\n{data.NAMES[z]}: {spring.sum()} spring-change hours, {len(other)} other missing price hours "
          f"in the whole sample, {len(test)} in the test period")
    for d, g in test.groupby("date"):
        print(f"  {d:%Y-%m-%d}  hours {', '.join(str(h) for h in g.hour)}")

    # dropped test days
    panel = data.build_panel(z)
    price_ok = pd.DatetimeIndex(panel["date"].unique())
    fc_gap = pd.DatetimeIndex(panel.loc[panel[fc].isna().any(axis=1), "date"].unique())
    kept = pd.DatetimeIndex(data.model_frame(panel)["date"].unique())
    lost = cal.difference(kept)
    print(f"{len(cal) - len(lost)} of {len(cal)} test days kept, {len(lost)} dropped")
    for d in lost:
        if d not in price_ok:
            why = "price gap of more than one hour"
        elif d in fc_gap:
            why = "forecast gap of more than six hours: " + ", ".join(
                c for c in fc if panel.loc[panel["date"] == d, c].isna().any())
        else:
            before = [b for b in pd.date_range(d - pd.Timedelta(days=7), d - pd.Timedelta(days=1)) if b not in price_ok]
            why = "lagged features of the dropped day " + ", ".join(f"{b:%Y-%m-%d}" for b in before)
        print(f"  {d:%Y-%m-%d}  {why}")