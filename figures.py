"""
Figures of the paper, saved as PDF in the project folder.

  mechanism  Figure 1, fig_mechanism.pdf: level leakage on one delivery day, DK1, hour-by-hour ridge
             with full information. Among the days of 2023-2024 whose leakage share lies between the
             25th and the 75th percentile, the day is the one on which removing the leakage lowers
             the flexible-load regret most. Hours are numbered 1 to 24.
  prices     Figure 2, fig_prices.pdf: day-ahead prices of the four markets, weekly averages of the
             daily mean, minimum and maximum hourly price.
  leakage    Figure 3, fig_leakage.pdf: monthly leakage share of hour-by-hour ridge and dispersion of
             the training levels.

The numbers quoted with the figures in the text are printed.

Usage: python figures.py [figure ...]      (default: all figures)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from scipy.stats import spearmanr

import data
import decisions as dec
from tables import Market, shp

COLORS = {"DK1": "#0072B2", "DE_LU": "#D55E00", "FR": "#009E73", "ES": "#CC79A7"}
LINES = {"DK1": "-", "DE_LU": "--", "FR": "-.", "ES": ":"}  # markets stay apart in greyscale print
CRISIS = tuple(pd.Timestamp(t) for t in data.CRISIS)

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def save(fig, name):
    path = os.path.join(data.ROOT, f"{name}.pdf")
    fig.savefig(path)
    print(f"saved {path}")


def shade_crisis(axes, label_ax):
    for ax in axes:
        ax.axvspan(*CRISIS, color="#f3e3d3", lw=0, zorder=0)
    label_ax.text(CRISIS[0] + (CRISIS[1] - CRISIS[0]) / 2, 1.0, "Energy crisis", transform=label_ax.get_xaxis_transform(),
                  ha="center", va="top", fontsize=8, color="#8a5a2b")


# ---------------------------------------------------------------- Figure 1
def plan(prices):
    """Hours (0 to 23) bought by the flexible load, the rule of decisions.flex_cost."""
    return np.sort(np.argsort(prices, kind="stable")[:4])


def flex_regret(y, F):
    y, F = np.atleast_2d(y), np.atleast_2d(F)
    return dec.flex_cost(F, y) - dec.flex_cost(y, y)


def fig_mechanism(zone="DK1", start="2023-01-01", end="2024-12-31"):
    m = Market(zone)
    keep = (m.days >= start) & (m.days <= end)
    days, (H, S) = m.days[keep], (x[keep] for x in m.src["ridge"])
    y = m.Y[keep]
    share = ((shp(H) - S) ** 2).sum(1) / (shp(y) ** 2).sum(1)
    gain = flex_regret(y, H) - flex_regret(y, S)
    lo, hi = np.percentile(share, [25, 75])
    i = int(np.argmax(np.where((share >= lo) & (share <= hi), gain, -np.inf)))
    y, H, S = y[i], H[i], S[i]
    sd, u = shp(H), shp(H) - S

    hours = np.arange(1, 25)
    col = {"realised": "#0072B2", "direct": "#D55E00", "shape": "#009E73"}
    fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, sharex=True, figsize=(7.5, 6.6),
                                           gridspec_kw={"height_ratios": [4, 1.7, 1], "hspace": 0.32})
    ax_a.axhline(0, color="black", lw=0.6)
    ax_a.plot(hours, shp(y), "-", color=col["realised"], lw=1.6, label="Realised")
    ax_a.plot(hours, S, "-.", color=col["shape"], lw=1.6, label=f"Shape-target forecast, regret {flex_regret(y, S)[0]:.1f} EUR")
    ax_a.plot(hours, sd, "--", color=col["direct"], lw=1.6, label=f"Direct forecast, regret {flex_regret(y, H)[0]:.1f} EUR")
    ax_a.set_ylabel("Shape, EUR/MWh")
    ax_a.set_title("(a) Shapes: direct forecast = shape-target forecast + leakage", loc="left")
    ax_b.axhline(0, color="black", lw=0.6)
    ax_b.bar(hours, u, width=0.7, color=col["direct"], alpha=0.75)
    ax_b.set_ylabel("EUR/MWh")
    ax_b.set_title("(b) Leakage: direct minus shape-target forecast", loc="left")
    for row, (prices, key) in enumerate([(y, "realised"), (S, "shape"), (H, "direct")]):
        ax_c.plot(hours[plan(prices)], np.full(4, row), "s", markersize=5, color=col[key])
    ax_c.set_ylim(2.6, -0.6)
    ax_c.set_yticks([0, 1, 2], ["Realised", "Shape-target", "Direct"])
    ax_c.tick_params(axis="y", length=0)
    ax_c.grid(axis="y", visible=False)
    ax_c.spines["left"].set_visible(False)
    ax_c.set_title("(c) Hours bought by the flexible load", loc="left")
    ax_c.set_xlabel("Hour")
    ax_c.set_xlim(0.3, 24.7)
    ax_c.set_xticks([1, 6, 12, 18, 24])
    fig.legend(*ax_a.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.95, bottom=0.12)
    save(fig, "fig_mechanism")

    hrs = lambda idx: ", ".join(str(h + 1) for h in idx)
    print(f"{data.NAMES[zone]}, delivery day {days[i]:%Y-%m-%d}")
    print(f"leakage on the day: largest absolute value {np.abs(u).max():.1f} EUR/MWh, "
          f"most negative in hours {hrs(np.argsort(u)[:3])}, most positive in hours {hrs(np.argsort(u)[::-1][:3])}")
    print(f"hours bought: realised {hrs(plan(y))}, shape-target {hrs(plan(S))}, direct {hrs(plan(H))}")
    print(f"flexible-load regret: shape-target {flex_regret(y, S)[0]:.1f} EUR, direct {flex_regret(y, H)[0]:.1f} EUR")


# ---------------------------------------------------------------- Figure 2
def fig_prices():
    fig, axes = plt.subplots(len(data.ZONES), 1, figsize=(7.5, 8.0), sharex=True, sharey=True)
    for i, (ax, z) in enumerate(zip(axes, data.ZONES)):
        P = data.build_panel(z).pivot(index="date", columns="hour", values="price")
        w = pd.DataFrame({"mean": P.mean(axis=1), "min": P.min(axis=1), "max": P.max(axis=1)}).resample("W").mean()
        ax.axvline(pd.Timestamp(data.TEST_START), color="0.35", ls="--", lw=0.8)
        ax.axhline(0, color="0.5", lw=0.5)
        ax.fill_between(w.index, w["min"], w["max"], color=COLORS[z], alpha=0.25, lw=0)
        ax.plot(w.index, w["mean"], color=COLORS[z], lw=1.1)
        ax.set_title(f"({'abcd'[i]}) {data.NAMES[z]}", loc="left")
        ax.set_ylabel("EUR/MWh")
        ax.set_xlim(w.index[0], w.index[-1])
    shade_crisis(axes, axes[0])
    axes[0].text(pd.Timestamp(data.TEST_START), 1.0, " Test period", transform=axes[0].get_xaxis_transform(),
                 ha="left", va="top", fontsize=8, color="0.35")
    handles = [plt.Line2D([], [], color="0.3", lw=1.1, label="Daily mean price"),
               Patch(color="0.3", alpha=0.25, lw=0, label="Daily minimum to maximum hourly price")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save(fig, "fig_prices")


# ---------------------------------------------------------------- Figure 3
def fig_leakage():
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 5.4), sharex=True)
    for z in data.ZONES:
        m = Market(z)
        H, S = m.src["ridge"]
        months = pd.PeriodIndex(m.days, freq="M")
        share = (pd.Series(((shp(H) - S) ** 2).sum(1), index=months).groupby(level=0).mean()
                 / pd.Series((m.Ys ** 2).sum(1), index=months).groupby(level=0).mean())
        lvl = m.P.mean(axis=1)
        disp = pd.Series({mo: lvl[(lvl.index < mo.to_timestamp())
                                  & (lvl.index >= mo.to_timestamp() - pd.Timedelta(days=data.WINDOW))].std()
                          for mo in share.index})
        x = share.index.to_timestamp()
        ax[0].plot(x, share.rolling(3, min_periods=1).mean().values, color=COLORS[z], ls=LINES[z], lw=1.8, label=data.NAMES[z])
        ax[1].plot(x, disp.values, color=COLORS[z], ls=LINES[z], lw=1.8)
        print(f"{data.NAMES[z]}: Spearman(monthly leakage share, training level std) {spearmanr(share.values, disp.values)[0]:.2f}, "
              "training level std " + ", ".join(f"{mo} {disp[pd.Period(mo, 'M')]:.1f}" for mo in ["2024-07", "2025-01"]
                                                 if pd.Period(mo, "M") in disp.index) + " EUR/MWh")
    shade_crisis(ax, ax[0])
    ax[0].set_title("(a) Monthly leakage share of hour-by-hour ridge, three-month moving average", loc="left")
    ax[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    ax[1].set_title(f"(b) Standard deviation of the daily mean price in the {data.WINDOW}-day estimation window", loc="left")
    ax[1].set_ylabel("EUR/MWh")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_leakage")


FIGURES = {"mechanism": fig_mechanism, "prices": fig_prices, "leakage": fig_leakage}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        print(f"\n==== {name}")
        FIGURES[name]()
