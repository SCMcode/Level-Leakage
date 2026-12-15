"""
Tables 3 to 8 of the paper for DK1, DE-LU, FR and ES, from the forecasts of run_models.py. Test period
January 2021 to September 2025, shrinkage from January 2022 with the retention chosen on the previous
12 months.

  metrics    rank correlation across the 32-forecast pool between error metrics and mean regret (Table 3)
  cross      leakage share, optimal retention and reduction of regret from removing the leakage, by
             market and class, with pooled ridge as the control without leakage (Table 4), the
             regret levels of the benchmarks in the text, the share of the gap to pooled ridge that
             the assembled forecast closes and the tuned penalties of the benchmarks
  shrink     leakage shrinkage with the retention chosen by shape MSE or by regret, lossless battery (Table 5)
  direction  amplitude and direction components of the shape error, leakage-only experiment (Table 6)
  thief      temporal hierarchies on the own-hour and the common design, ridge (Table 7)
  dose       leakage share, mean squared leakage and lossless battery gains by design and period
             (Table 7, Spearman correlations)
  lags       robustness of the tests of Table 3 to the number of Newey-West lags

Reductions are in percent of the mean daily regret of the reference forecast. Stars give the
two-sided p-value of a Diebold-Mariano test of the daily regret difference with Newey-West standard
errors (Bartlett kernel, 7 lags): *** p < 0.01, ** p < 0.05, * p < 0.10. Statements across several
markets and classes use one-sided p-values adjusted by the method of Holm, printed below the tables.

The parts run in parallel, one process each, and their output is written in the order above to
results_out.txt in the project folder.

Usage: python tables.py [part ...]      (default: all parts)
"""
import os

for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import contextlib
import io
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

import data
import decisions as dec

NAMES = data.NAMES
DEC = ["flex", "bat_1.0", "bat_0.8", "eboiler"]
ALPHAS = np.round(np.linspace(0, 1, 11), 2)
ALL = ("2021-2025", (data.TEST_START, data.TEST_END))
LAST_MONTH = "2025-09"
SHRINK = "2022-01"
shp = lambda Z: Z - Z.mean(axis=-1, keepdims=True)


# ---------------------------------------------------------------- tests
def nw_se(x, lags=7):
    """Newey-West standard error of the mean of a daily series."""
    x = x - x.mean()
    n = len(x)
    v = (x @ x) / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (x[l:] @ x[:-l]) / n
    return np.sqrt(v / n)


def dm(a, b, lags=7):
    """Diebold-Mariano statistic of the daily regrets a and b (positive: b lower) and its two-sided p-value."""
    d = a - b
    t = d.mean() / nw_se(d, lags)
    return t, 2 * norm.sf(abs(t))


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def red(a, b):
    """Reduction of mean regret from a to b in percent with stars, and the DM statistic."""
    t, p = dm(a, b)
    return f"{100 * (1 - b.mean() / a.mean()):.1f}{stars(p)}", t


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1.0)
    return out


def print_holm(label, tests):
    """Holm-adjusted one-sided p-values of a list of (name, DM statistic)."""
    p = holm(norm.sf([t for _, t in tests]))
    print(f"Holm one-sided p, {label}: max {p.max():.4f}; " + ", ".join(f"{n} {x:.4f}" for (n, _), x in zip(tests, p)))


def split(e, s):
    """Amplitude part of e along the realised shape s on days with kappa > 0, and the remainder."""
    ns = np.sqrt((s ** 2).sum(1, keepdims=True))
    sn = s / ns
    c = (e * sn).sum(1, keepdims=True)
    par = np.where((1 + c / ns) > 0, c * sn, 0.0)
    return (par ** 2).sum(1).mean(), ((e - par) ** 2).sum(1).mean()


# ---------------------------------------------------------------- forecasts of one market
class Market:
    """Realised prices, fuel prices and cached forecasts of one market on the common test days of the
    four model classes."""

    def __init__(self, zone):
        self.zone = zone
        self.panel = data.build_panel(zone)
        self.P = self.panel.pivot(index="date", columns="hour", values="price")
        self.fuel_all = data.fuel_cost(self.panel)
        self.ridge = {d: data.cache(f"mk_ridge_{zone}_{data.DESIGNS[d][0]}") for d in data.DESIGNS}
        self.lear, self.boosting, self.pooled = (data.cache(f"mk_{k}_{zone}") for k in ["lear", "boosting", "pooled"])
        days = self.ridge["full"]["direct"].index
        for x in [self.lear, self.boosting, self.pooled]:
            days = days.intersection(x["direct"].index)
        self.days = days
        g = lambda x: x.reindex(days).values
        self.g = g
        self.Y = self.P.reindex(days).values
        self.Ys = shp(self.Y)
        self.fuel = self.fuel_all.reindex(days)
        self.oracle = dec.daily_costs(self.Y, self.Y, self.fuel)
        # (direct forecast, centred shape-target forecast) of each class and of their equal-weight mean
        src = {"ridge": self.ridge["full"], "LEAR": self.lear, "boosting": self.boosting}
        src = {k: (g(v["direct"]), g(v["shape"])) for k, v in src.items()}
        src["combination"] = (np.mean([v[0] for v in src.values()], axis=0), np.mean([v[1] for v in src.values()], axis=0))
        self.src = src
        self._reg = {}

    def regret(self, key, G):
        if key not in self._reg:
            c = dec.daily_costs(G, self.Y, self.fuel)
            self._reg[key] = {k: c[k] - self.oracle[k] for k in DEC}
        return self._reg[key]

    def moments(self, H, S):
        """E|u|^2, 2E[v'u], the shape-MSE optimal retention and the leakage share, per hour."""
        u, v = shp(H) - S, S - self.Ys
        eu, cr = (u ** 2).mean(), 2 * (v * u).mean()
        return eu, cr, (np.clip(-cr / 2 / eu, 0, 1) if eu > 1e-12 else np.nan), eu / (self.Ys ** 2).mean()

    def shrink(self, cls):
        """Daily lossless battery regret of the leakage-shrinkage forecast for every retention, and of the
        retention chosen each month on the previous 12 months by shape MSE or by regret (NaN before SHRINK)."""
        H, S = self.src[cls]
        L, u = H.mean(1, keepdims=True), shp(H) - S
        bat = lambda G: (dec.battery_plan(G, 1.0) * self.Y).sum(1) - self.oracle["bat_1.0"]
        reg = {a: bat(L + S + a * u) for a in ALPHAS}
        mse = {a: ((S + a * u - self.Ys) ** 2).mean(1) for a in ALPHAS}
        months = pd.PeriodIndex(self.days, freq="M")
        out = {}
        for rule, crit in [("shape MSE", mse), ("regret", reg)]:
            x = np.full(len(self.days), np.nan)
            for mo in pd.period_range(SHRINK, LAST_MONTH, freq="M"):
                past, now = (months >= mo - 12) & (months < mo), months == mo
                a = min(ALPHAS, key=lambda al: crit[al][past].mean())
                x[now] = reg[a][now]
            out[rule] = x
        return reg, out


# ---------------------------------------------------------------- Table 3
def daily_metrics(F, Y):
    """Daily MSE, MAE, level MSE, shape MSE and one minus the within-day correlation."""
    e = F - Y
    eL = e.mean(1)
    eS = e - eL[:, None]
    cF, cY = shp(F), shp(Y)
    cos = (cF * cY).sum(1) / np.sqrt((cF ** 2).sum(1) * (cY ** 2).sum(1))
    return np.vstack([(e ** 2).mean(1), np.abs(e).mean(1), eL ** 2, (eS ** 2).mean(1), 1 - cos])


METRICS = ["MSE", "MAE", "Level MSE", "Shape MSE", "Within-day correlation"]


def pool(m):
    """The 32 forecasts of the pool, realised prices and fuel prices on their common test days."""
    fc = [data.cache(f"mk_pool_{m.zone}_{model}_{w}") for model in ["ridge", "boosting"] for w in [365, 730]]
    F = [f[k] for f in fc for k in range(8)]
    days = F[0].dropna().index
    for f in F:
        days = days.intersection(f.dropna().index)
    return [f.reindex(days).values for f in F], m.P.reindex(days).values, m.fuel_all.reindex(days)


def part_metrics(M):
    print("\n==== metrics (Table 3): Spearman across the 32-forecast pool between metric and mean regret, 2021-2025")
    tab = {}
    for z, m in M.items():
        F, Y, fuel = pool(m)
        oracle = dec.daily_costs(Y, Y, fuel)
        met, reg = [], []
        for G in F:
            met.append(daily_metrics(G, Y).mean(1))
            c = dec.daily_costs(G, Y, fuel)
            reg.append([(c[k] - oracle[k]).mean() for k in DEC])
        met, reg = np.array(met), np.array(reg)
        for i, name in enumerate(METRICS):
            for j, k in enumerate(DEC):
                tab.setdefault(name, {})[(NAMES[z], k)] = spearmanr(met[:, i], reg[:, j])[0]
    print(pd.DataFrame(tab).to_string(float_format=lambda x: f"{x:5.2f}"))


# ---------------------------------------------------------------- Table 4
def part_cross(M):
    print("\n==== cross (Table 4): leakage and reduction of regret from removing it (%), 2021-2025")
    rows, levels, tests = [], {}, {"flex": [], "bat_1.0": []}
    for z, m in M.items():
        # pooled ridge, whose hourly forecasts share one coefficient vector, is the control without leakage
        src = {k: m.src[k] for k in ["ridge", "LEAR", "boosting"]}
        src["pooled ridge"] = (m.g(m.pooled["direct"]), m.g(m.pooled["shape"]))
        src["combination"] = m.src["combination"]
        for cls, (H, S) in src.items():
            eu, cr, a, share = m.moments(H, S)
            d = m.regret((cls, 1.0), H)
            A = m.regret((cls, 0.0), H.mean(1, keepdims=True) + S)
            row = {"market": NAMES[z], "class": cls, "share (%)": f"{100 * share:.1f}", "alpha*": f"{a:.2f}",
                   "E|u|^2": f"{eu:.1f}", "2E[v'u]": f"{cr:.1f}"}
            for k in DEC:
                row[k], t = red(d[k], A[k])
                if cls in ("ridge", "LEAR", "boosting") and k in tests:
                    tests[k].append((f"{NAMES[z]} {cls}", t))
            rows.append(row)
        # Table 4: direct and assembled ridge against the level-deviation model and pooled ridge
        Hr, Sr = m.src["ridge"]
        Ld, Hp = m.g(m.pooled["level"]), m.g(m.pooled["direct"])
        for name, key, G in [("ridge, direct", ("ridge", 1.0), Hr),
                             ("ridge, assembled", ("ridge", 0.0), Hr.mean(1, keepdims=True) + Sr),
                             ("level-deviation", "levdev", Ld + Sr), ("pooled ridge", "pooled", Hp)]:
            r = m.regret(key, G)
            levels[(NAMES[z], name)] = {"level MSE": ((G - m.Y).mean(1) ** 2).mean(),
                                         "shape MSE": (shp(G - m.Y) ** 2).mean(), **{k: r[k].mean() for k in DEC}}
        levels[(NAMES[z], "pooled ridge")]["leakage share"] = m.moments(Hp, m.g(m.pooled["shape"]))[3]
        d, a, p = (levels[(NAMES[z], n)]["bat_1.0"] for n in ["ridge, direct", "ridge, assembled", "pooled ridge"])
        pen = m.pooled["penalty"]
        print(f"{NAMES[z]}: {len(m.days)} test days, assembled ridge closes {100 * (d - a) / (d - p):.0f}% of the "
              f"lossless battery gap between direct and pooled ridge, median penalty pooled ridge "
              f"{pen['pooled'].median():g}, daily mean {pen['level'].median():g}")
    print(pd.DataFrame(rows).to_string(index=False))
    print_holm("removal, flexible load", tests["flex"])
    print_holm("removal, lossless battery", tests["bat_1.0"])
    print("\nregret levels (EUR per day), level MSE and shape MSE of the benchmarks")
    print(pd.DataFrame(levels).T.to_string(float_format=lambda x: f"{x:8.4f}" if x < 0.01 else f"{x:8.2f}"))


# ---------------------------------------------------------------- Table 5
def part_shrink(M):
    print(f"\n==== shrink (Table 5): lossless battery, {SHRINK} to {LAST_MONTH}, reduction relative to the direct forecast (%)")
    rows, tests = [], []
    for z, m in M.items():
        sh = m.days >= pd.Period(SHRINK, "M").to_timestamp()
        for cls in m.src:
            reg, out = m.shrink(cls)
            d = reg[1.0][sh]
            row = {"market": NAMES[z], "class": cls, "direct (EUR)": f"{d.mean():.2f}",
                   "assembled": red(d, reg[0.0][sh])[0]}
            for rule, x in out.items():
                row[rule], t = red(d, x[sh])
                if rule == "shape MSE" and cls != "combination":
                    tests.append((f"{NAMES[z]} {cls}", t))
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print_holm("shrinkage with the shape-MSE rule against the direct forecast, lossless battery", tests)


# ---------------------------------------------------------------- Table 6
def part_direction(M):
    print("\n==== direction (Table 6): amplitude and direction components, full information, 2021-2025")
    rows = []
    for z, m in M.items():
        for cls in ["ridge", "LEAR", "boosting"]:
            H, S = m.src[cls]
            u, v = shp(H) - S, S - m.Ys
            pu, ou = split(u, m.Ys)
            pv, ov = split(v, m.Ys)
            pt, ot = split(v + u, m.Ys)
            kneg = ((shp(H) * m.Ys).sum(1) <= 0).mean()
            c = np.sqrt((u ** 2).mean() / (v ** 2).mean())
            b = lambda G: ((dec.battery_plan(G, 1.0) * m.Y).sum(1) - m.oracle["bat_1.0"]).mean()
            ru, rv = b(m.Y + u), b(m.Y + c * v)
            d = m.regret((cls, 1.0), H)["bat_1.0"].mean()
            A = m.regret((cls, 0.0), H.mean(1, keepdims=True) + S)["bat_1.0"].mean()
            cv = (v * m.Ys).sum(1) / (m.Ys ** 2).sum(1)
            amp = cv ** 2 * (m.Ys ** 2).sum(1) * (1 + cv > 0)
            rows.append({"market": NAMES[z], "class": cls, "amp v": f"{pv / (pv + ov):.2f}",
                         "amp u": f"{pu / (pu + ou):.2f}", "shape MSE": f"{100 * (1 - (pv + ov) / (pt + ot)):.1f}",
                         "direction MSE": f"{100 * (1 - ov / ot):.1f}", "battery": f"{100 * (1 - A / d):.1f}",
                         "ratio": f"{ru / rv:.1f}", "kappa<=0": f"{kneg:.3f}",
                         "amp v from underestimation": f"{amp[cv < 0].sum() / amp.sum():.2f}"})
    print(pd.DataFrame(rows).to_string(index=False))


# ---------------------------------------------------------------- Table 7
def thief_forecasts(m, design="full"):
    """Own-hour direct, assembled, Block and Spread THieF forecasts of a ridge design on the common test
    days, and for the full design the same on the common design."""
    F = m.ridge[design]
    days = m.days
    g = lambda x: x.reindex(days).values
    D = g(F["direct"])
    L = D.mean(1, keepdims=True)
    fc = {"direct": D, "assembled": L + g(F["shape"]),
          "Block THieF": g(F["block"]), "Spread THieF": g(F["spread"])}
    if "common" in F:
        fc["common direct"] = g(F["common"])
        fc["common assembled"] = L + g(F["common shape"])
        fc["common Block THieF"] = g(F["common block"])
        fc["common Spread THieF"] = g(F["common spread"])
    return days, fc


def part_thief(M):
    print("\n==== thief (Table 7): ridge, full information, 2021-2025, reduction relative to the own-hour direct forecast (%)")
    for z, m in M.items():
        days, fc = thief_forecasts(m)
        Y = m.P.reindex(days).values
        fuel = m.fuel_all.reindex(days)
        oracle = dec.daily_costs(Y, Y, fuel)
        cost = {n: dec.daily_costs(G, Y, fuel) for n, G in fc.items()}
        reg = {n: {k: c[k] - oracle[k] for k in DEC} for n, c in cost.items()}
        rows = {}
        for n in fc:
            rows[n] = {k: f"{reg[n][k].mean():.2f}" if n == "direct" else red(reg["direct"][k], reg[n][k])[0] for k in DEC}
            rows[n]["level MSE"] = f"{((fc[n] - Y).mean(1) ** 2).mean():.1f}"
        print(f"-- {NAMES[z]}, {len(days)} days (direct row: mean regret in EUR)")
        print(pd.DataFrame(rows).T.to_string())
        print("   share of the perfect-foresight profit of the lossless battery (%): " + ", ".join(
            f"{n} {100 * cost[n]['bat_1.0'].mean() / oracle['bat_1.0'].mean():.1f}"
            for n in ["direct", "assembled", "Spread THieF", "common assembled"]))
        for a, b in [("assembled", "Block THieF"), ("assembled", "Spread THieF"),
                     ("common assembled", "common Spread THieF"), ("common assembled", "Spread THieF"),
                     ("common Spread THieF", "Spread THieF"), ("common direct", "common Spread THieF")]:
            print(f"   {a} vs {b} (positive: {a} lower): " + ", ".join(
                "{} t={:.2f} p={:.3f}".format(k, *dm(reg[b][k], reg[a][k])) for k in DEC))
        F = m.ridge["full"]
        u = shp(fc["direct"]) - (fc["assembled"] - fc["direct"].mean(1, keepdims=True))
        for kind, name in [("spread", "Spread THieF"), ("block", "Block THieF")]:
            ut = F[f"{kind} leakage"].reindex(days).values
            rcf = {k: c - oracle[k] for k, c in dec.daily_costs(fc[name] - ut, Y, fuel).items()}
            reg[f"{name} without leakage"] = rcf
            print(f"   {name}: rho = E|P_S(I-GA)u|^2 / E|u|^2 = {(ut ** 2).mean() / (u ** 2).mean():.3f}, "
                  f"reduction from subtracting the remaining leakage: " + ", ".join(
                      f"{k} {red(reg[name][k], rcf[k])[0]}" for k in DEC))
        # 2 x 2 decomposition of Spread THieF: with or without the leakage, with or without the spread correction
        print("   2x2, reduction relative to the direct forecast (%): " + "; ".join(
            f"{n} " + ", ".join(f"{k} {red(reg['direct'][k], reg[n][k])[0]}" for k in DEC)
            for n in ["assembled", "Spread THieF", "Spread THieF without leakage"]))
        print("   value of the spread correction without leakage, assembled vs Spread THieF without leakage "
              "(positive: Spread THieF without leakage lower): " + ", ".join(
                  "{} {} t={:.2f} p={:.3f}".format(k, red(reg["assembled"][k], reg["Spread THieF without leakage"][k])[0],
                                                   *dm(reg["assembled"][k], reg["Spread THieF without leakage"][k]))
                  for k in DEC))
        g = lambda k: F[k].reindex(m.days).values
        uc = shp(g("common")) - g("common shape, direct penalty")
        print(f"   common design: max |leakage| {np.abs(uc).max():.2e}, leakage share {(uc ** 2).mean() / (m.Ys ** 2).mean():.2e}")
        pen = F["penalty"]
        print(f"   common design: Block THieF models with the penalty of the hourly models in "
              f"{(pen['common block'] == pen['common']).mean():.0%} of the refits")
        print("   seconds per refit (median): " + ", ".join(f"{k} {v:.2f}" for k, v in F["seconds"].median().items()))


# ---------------------------------------------------------------- Table 8 and the dose-response correlations
def part_dose(M):
    print("\n==== dose (Table 8): lossless battery, leakage share and reduction relative to direct (%), by design and period")
    cells = []
    for z, m in M.items():
        for design in data.DESIGNS:
            days, fc = thief_forecasts(m, design)
            Y = m.P.reindex(days).values
            Ys = shp(Y)
            b = {n: (dec.battery_plan(fc[n], 1.0) * Y).sum(1) for n in ["direct", "assembled", "Block THieF", "Spread THieF"]}
            u = shp(fc["direct"]) - (fc["assembled"] - fc["direct"].mean(1, keepdims=True))
            for pname, (a0, a1) in {ALL[0]: ALL[1], **data.PERIODS}.items():
                mm = (days >= a0) & (days <= a1)
                d = b["direct"][mm].mean()
                o = (dec.battery_plan(Y[mm], 1.0) * Y[mm]).sum(1).mean()
                cell = {"market": NAMES[z], "design": design, "period": pname,
                        "leakage share (%)": 100 * (u[mm] ** 2).mean() / (Ys[mm] ** 2).mean(),
                        "E|u|^2": (u[mm] ** 2).mean(), "E|S|^2": (Ys[mm] ** 2).mean()}
                for n, lab in [("assembled", "removal"), ("Block THieF", "Block"), ("Spread THieF", "Spread")]:
                    cell[lab] = 100 * (1 - (b[n][mm].mean() - o) / (d - o))
                cells.append(cell)
    T = pd.DataFrame(cells)
    print(T.to_string(index=False, float_format=lambda x: f"{x:7.2f}"))
    sub = T[T.period != ALL[0]]
    for lab in ["removal", "Block", "Spread"]:
        res = [f"{NAMES[z]} {spearmanr(s['leakage share (%)'], s[lab])[0]:.2f}" for z, s in
               ((z, sub[sub.market == NAMES[z]]) for z in M)]
        r = spearmanr(sub["leakage share (%)"], sub[lab])
        print(f"Spearman(leakage share, {lab}): " + ", ".join(res) + f", pooled {r[0]:.2f} (p={r[1]:.3f}, n={len(sub)})")


# ---------------------------------------------------------------- robustness of the tests to the Newey-West lags
def part_lags(M):
    print("\n==== lags: tests of Table 3 with 7, 14, 30 and 60 Newey-West lags, three classes, 2021-2025")
    rows, holm_rows = [], []
    for k in ["flex", "bat_1.0", "bat_0.8"]:
        for lags in [7, 14, 30, 60]:
            ts, ps = [], []
            for z, m in M.items():
                for cls in ["ridge", "LEAR", "boosting"]:
                    H, S = m.src[cls]
                    t, p = dm(m.regret((cls, 1.0), H)[k], m.regret((cls, 0.0), H.mean(1, keepdims=True) + S)[k], lags)
                    ts.append(t)
                    ps.append(p)
                    rows.append({"decision": k, "lags": lags, "market": NAMES[z], "class": cls, "t": t, "p": p})
            ps, hp = np.array(ps), holm(norm.sf(ts))
            holm_rows.append({"decision": k, "lags": lags, "p<0.01": int((ps < 0.01).sum()), "p<0.05": int((ps < 0.05).sum()),
                              "p<0.10": int((ps < 0.10).sum()), "Holm max": hp.max(), "Holm<0.05": int((hp < 0.05).sum())})
    print("number of the 12 market-class pairs with two-sided p below each level, and Holm-adjusted one-sided p")
    print(pd.DataFrame(holm_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    T = pd.DataFrame(rows).pivot_table(index=["decision", "market", "class"], columns="lags", values="t")
    print("\nDM statistics by number of lags")
    print(T.to_string(float_format=lambda x: f"{x:6.2f}"))


PARTS = {"metrics": part_metrics, "cross": part_cross, "shrink": part_shrink, "direction": part_direction,
         "thief": part_thief, "dose": part_dose, "lags": part_lags}


def run_part(name):
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PARTS[name]({z: Market(z) for z in data.ZONES})
    return buf.getvalue()


def main():
    parts = sys.argv[1:] or list(PARTS)
    with ProcessPoolExecutor(max_workers=len(parts)) as ex:
        outputs = dict(zip(parts, ex.map(run_part, parts)))
    text = "".join(outputs[p] for p in parts)
    with open(os.path.join(data.ROOT, "results_out.txt"), "w") as f:
        f.write(text)
    print(text)
    print(f"written to results_out.txt in {data.ROOT}")


if __name__ == "__main__":
    main()