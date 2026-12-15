"""
Forecasting models. Every model is re-estimated on the first day of each test month on the previous
data.WINDOW days and forecasts the 24 prices of every day of that month. Each function returns a dict
of data frames (days x 24) with named forecasts.

  ridge_forecasts   hour-by-hour ridge with tuned penalties for one of the designs of data.DESIGNS:
                    direct and shape target on the own-hour design, Block and Spread THieF, and for
                    the full design the same methods on the common design, in which all models use
                    the regressors of all 24 hours
  lear_forecasts    LEAR: one AIC lasso per hour on the 24-hour LEAR design, direct and shape target
  class_forecasts   gradient boosting (one model with the hour as a feature) and pooled ridge (one
                    coefficient vector with hour dummies), direct and shape target, and for pooled
                    ridge the ridge forecast of the daily mean of the level-deviation benchmark, both
                    ridges with penalties tuned like the hour-by-hour models
  pool_forecasts    the forecast pool of Table 3: 8 information sets, hour-by-hour ridge with a
                    penalty of 10 or gradient boosting

Shape-target forecasts are centred, so that they sum to zero over the day. Linear models standardise
their regressors with Scaler. Ridge penalties are tuned at every refit: each group of models (the 24
hourly direct models, the spread models, the block models) gets one penalty from GRID, chosen by the
mean squared error of its own targets on the last VAL days of the window after fitting on the rest. A
common penalty keeps hour-specific penalties out of the leakage. The shape-target models of the
own-hour design use the penalty of the direct models, so that the two shapes differ exactly by the
leakage.
"""
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LassoLarsIC, Ridge as SkRidge

import data

GRID = [1.0, 10.0, 100.0, 1000.0, 3000.0, 10000.0]
VAL = 90
HGB = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False,
           random_state=0)


centred = lambda F: F - F.mean(axis=1, keepdims=True) if isinstance(F, np.ndarray) else F.sub(F.mean(axis=1), axis=0)


def months():
    return pd.period_range(data.TEST_START, data.TEST_END, freq="M")


def window(index, mo):
    """Boolean masks of the estimation window and the test month mo on a date index."""
    start, end = mo.to_timestamp(), mo.to_timestamp(how="end")
    return (index < start) & (index >= start - pd.Timedelta(days=data.WINDOW)), (index >= start) & (index <= end)


class Scaler:
    """Standardisation fitted on the estimation window. A regressor that equals its window median on at
    least 99% of the observations is set to zero. A regressor that equals its window median on at least
    half of them, such as a solar forecast for a night or shoulder hour, is clipped to its window range,
    so that a rare value on the forecast day cannot be amplified by a small standard deviation."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.mu, sd = X.mean(0), X.std(0)
        at_med = (X == np.median(X, 0)).mean(0)
        sd[(at_med >= 0.99) | (sd < 1e-12)] = np.inf
        self.sd = sd
        self.clip = at_med >= 0.5
        self.lo, self.hi = X.min(0), X.max(0)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        X = np.where(self.clip, np.clip(X, self.lo, self.hi), X)
        return (X - self.mu) / self.sd


# ---------------------------------------------------------------- hour-by-hour ridge and hierarchies
class Ridge:
    """Ridge on standardised regressors with an unpenalised intercept, solved by SVD for many penalties."""

    def __init__(self, X):
        self.sc = Scaler().fit(X)
        Z = self.sc.transform(X)
        self.zm = Z.mean(0)
        self.U, self.s, self.Vt = np.linalg.svd(Z - self.zm, full_matrices=False)

    def coef(self, y, lam):
        ym = y.mean(0)
        d = self.s / (self.s ** 2 + lam)
        d = d[:, None] if y.ndim > 1 else d
        return ym, self.Vt.T @ (d * (self.U.T @ (y - ym)))

    def predict(self, Xp, ym, B):
        return ym + (self.sc.transform(Xp) - self.zm) @ B


def tune_group(Xs, ys, tr):
    """One penalty for a group of models (lists of regressor matrices and targets) by validation MSE."""
    fit_idx, val_idx = tr[:-VAL], tr[-VAL:]
    err = np.zeros(len(GRID))
    for X, y in zip(Xs, ys):
        r = Ridge(X[fit_idx])
        for g, lam in enumerate(GRID):
            ym, B = r.coef(y[fit_idx], lam)
            err[g] += ((r.predict(X[val_idx], ym, B) - y[val_idx]) ** 2).mean()
    return GRID[int(np.argmin(err))]


def fit_group(Xs, ys, tr, te, lam):
    """In-sample fits and forecasts of a group of ridge models with a common penalty."""
    fit, pred = np.zeros((len(tr), len(Xs))), np.zeros((len(te), len(Xs)))
    for k, (X, y) in enumerate(zip(Xs, ys)):
        r = Ridge(X[tr])
        ym, B = r.coef(y[tr], lam)
        fit[:, k], pred[:, k] = r.predict(X[tr], ym, B), r.predict(X[te], ym, B)
    return fit, pred


def tune_shared(X, Y, tr):
    """tune_group for a group of models that share the regressor matrix X (targets in the columns of Y)."""
    fit_idx, val_idx = tr[:-VAL], tr[-VAL:]
    r = Ridge(X[fit_idx])
    err = [((r.predict(X[val_idx], *r.coef(Y[fit_idx], lam)) - Y[val_idx]) ** 2).mean(0).sum() for lam in GRID]
    return GRID[int(np.argmin(err))]


def fit_shared(X, Y, tr, te, lam):
    """fit_group for a group of models that share the regressor matrix X."""
    r = Ridge(X[tr])
    ym, B = r.coef(Y[tr], lam)
    return r.predict(X[tr], ym, B), r.predict(X[te], ym, B)


def upper_series(kind, HX):
    """Rows of the upper series in terms of the 24 hours and the hour-specific regressors of each:
    the 276 spreads y_i - y_j of Spread THieF, or the 36 block averages of Block THieF."""
    rows, feats = [], []
    if kind == "spread":
        for i, j in itertools.combinations(range(24), 2):
            r = np.zeros(24)
            r[i], r[j] = 1.0, -1.0
            rows.append(r)
            feats.append(np.column_stack([HX[i], HX[j]]))
    else:
        for k in (2, 3, 4, 6, 8, 12, 24):
            for b in range(24 // k):
                r = np.zeros(24)
                r[b * k:(b + 1) * k] = 1.0 / k
                rows.append(r)
                feats.append(np.mean([HX[h] for h in range(b * k, (b + 1) * k)], axis=0))
    return np.array(rows), feats


def shrunk_cov(E):
    """Covariance of the columns of E shrunk towards its diagonal (Schaefer and Strimmer, 2005)."""
    n = len(E)
    Ec = E - E.mean(0)
    S = Ec.T @ Ec / (n - 1)
    sd = np.sqrt(np.diag(S))
    R = S / np.outer(sd, sd)
    Xs = Ec / sd
    P = Xs.T @ Xs
    var_r = n / (n - 1) ** 3 * ((Xs ** 2).T @ (Xs ** 2) - P ** 2 / n)
    off = ~np.eye(len(S), dtype=bool)
    lam = np.clip(var_r[off].sum() / (R[off] ** 2).sum(), 0, 1)
    Rs = (1 - lam) * R
    np.fill_diagonal(Rs, 1.0)
    return Rs * np.outer(sd, sd)


def reconcile(fit_h, pred_h, fit_u, pred_u, A, Yh_tr):
    """Minimum-trace reconciliation of hourly and upper base forecasts. Returns the reconciled hourly
    forecasts and the 24 x 24 weight I - GA of the hourly base forecasts (the reconciliation result of Section 3)."""
    Smat = np.vstack([np.eye(24), A])
    resid = np.column_stack([Yh_tr, Yh_tr @ A.T]) - np.column_stack([fit_h, fit_u])
    Wi = np.linalg.inv(shrunk_cov(resid))
    G = np.linalg.solve(Smat.T @ Wi @ Smat, Smat.T @ Wi)
    return np.column_stack([pred_h, pred_u]) @ G.T, G[:, :24]


def ridge_forecasts(df, design):
    """Forecasts of hour-by-hour ridge for one design:
      direct, shape                  own-hour design: each hourly model uses the hour-specific
                                     regressors of its own hour and the daily regressors
      block, spread                  Block and Spread THieF on the own-hour design
      block leakage, spread leakage  P_S (I - GA) u, the part of the reconciled shape that comes from
                                     the leakage u of the direct forecasts
    and for the full design also the common design, in which all hourly and upper models use the
    hour-specific regressors of all 24 hours and the daily regressors, so that the leakage is zero:
      common, common shape           direct and shape target, the shape target with its own penalty
      common shape, direct penalty   shape target with the penalty of the common direct models, whose
                                     difference from the centred common direct forecast is the leakage
      common block, common spread    Block and Spread THieF on the common design
      penalty, seconds               chosen penalties and computing time of each method per refit"""
    _, hv, daily_cols = data.DESIGNS[design]
    Y, hourly, daily, dm = data.design_tables(df, hv, daily_cols)
    base = np.column_stack([daily.values, dm.values])
    HX = [np.column_stack([hourly[c].values[:, h] for c in hv]) if hv else np.zeros((len(Y), 0))
          for h in range(24)]
    yv = Y.values
    S = centred(yv)
    Xown = [np.column_stack([HX[h], base]) for h in range(24)]
    common = design == "full"
    if common:
        Xall = np.column_stack([hourly[c].values for c in hv] + [base])
    uppers = {kind: upper_series(kind, HX) for kind in ["spread", "block"]}
    out, lams, secs = {}, [], []
    add = lambda k, F, idx: out.setdefault(k, []).append(pd.DataFrame(F, index=idx))
    for mo in months():
        tr, te = (m.nonzero()[0] for m in window(Y.index, mo))
        idx = Y.index[te]
        row, sec = {}, {}
        t0 = time.perf_counter()
        row["direct"] = ld = tune_group(Xown, list(yv.T), tr)
        fd, pdir = fit_group(Xown, list(yv.T), tr, te, ld)
        sec["direct"] = time.perf_counter() - t0
        _, ps = fit_group(Xown, list(S.T), tr, te, ld)
        sec["assembled"] = time.perf_counter() - t0
        add("direct", pdir, idx)
        add("shape", centred(ps), idx)
        for kind, (A, UX) in uppers.items():
            t1 = time.perf_counter()
            Xu = [np.column_stack([ux, base]) for ux in UX]
            tu = yv @ A.T
            row[kind] = lu = tune_group(Xu, list(tu.T), tr)
            fu, pu = fit_group(Xu, list(tu.T), tr, te, lu)
            rec, Mh = reconcile(fd, pdir, fu, pu, A, yv[tr])
            add(kind, rec, idx)
            add(f"{kind} leakage", centred((centred(pdir) - centred(ps)) @ Mh.T), idx)
            sec[kind] = sec["direct"] + time.perf_counter() - t1
        if common:
            t1 = time.perf_counter()
            row["common"] = lc = tune_shared(Xall, yv, tr)
            fc, pc = fit_shared(Xall, yv, tr, te, lc)
            t_direct = time.perf_counter() - t1
            row["common shape"] = lcs = tune_shared(Xall, S, tr)
            _, pcs = fit_shared(Xall, S, tr, te, lcs)
            sec["common shape"] = time.perf_counter() - t1
            _, pcd = fit_shared(Xall, S, tr, te, lc)
            add("common", pc, idx)
            add("common shape", centred(pcs), idx)
            add("common shape, direct penalty", centred(pcd), idx)
            for kind, (A, _) in uppers.items():
                t2 = time.perf_counter()
                tu = yv @ A.T
                row[f"common {kind}"] = lu = tune_shared(Xall, tu, tr)
                fu, pu = fit_shared(Xall, tu, tr, te, lu)
                add(f"common {kind}", reconcile(fc, pc, fu, pu, A, yv[tr])[0], idx)
                sec[f"common {kind}"] = t_direct + time.perf_counter() - t2
        lams.append(pd.Series(row, name=mo))
        secs.append(pd.Series(sec, name=mo))
        print(design, mo, row, flush=True)
    res = {k: pd.concat(v) for k, v in out.items()}
    res["penalty"], res["seconds"] = pd.DataFrame(lams), pd.DataFrame(secs)
    return res


# ---------------------------------------------------------------- LEAR
EXOG = ["load_da", "on_da", "off_da", "sol_da"]


def lear_design(panel):
    """Prices of all 24 hours on d-1, d-2, d-3 and d-7, load, wind and solar forecasts of all 24 hours
    of day d, fuel and carbon prices and weekday dummies."""
    P = panel.pivot(index="date", columns="hour", values="price")
    cal = pd.date_range(P.index.min(), P.index.max(), freq="D")
    P = P.reindex(cal)
    blocks = [P.shift(k).add_prefix(f"p{k}_") for k in [1, 2, 3, 7]]
    blocks += [panel.pivot(index="date", columns="hour", values=c).reindex(cal).add_prefix(f"{c}_") for c in EXOG]
    blocks.append(data.features(panel).drop_duplicates("date").set_index("date").reindex(cal)[data.FUELS])
    blocks.append(pd.get_dummies(cal.dayofweek, prefix="dow").set_index(cal).astype(float))
    X = pd.concat(blocks, axis=1)
    X.columns = X.columns.astype(str)
    ok = X.notna().all(1) & P.notna().all(1)
    return X[ok], P[ok]


def lasso(Xa, ya, Xb):
    """AIC lasso on standardised regressors."""
    sc = Scaler().fit(Xa)
    return LassoLarsIC(criterion="aic", max_iter=500).fit(sc.transform(Xa), ya).predict(sc.transform(Xb))


def lear_forecasts(panel):
    """Direct and shape-target forecasts of LEAR."""
    X, P = lear_design(panel)
    shp = centred(P)
    H, S = [], []
    for mo in months():
        tr, te = window(X.index, mo)
        Xa, Xb = X[tr].values, X[te].values
        H.append(pd.DataFrame({h: lasso(Xa, P[tr][h].values, Xb) for h in range(24)}, index=X.index[te]))
        S.append(pd.DataFrame({h: lasso(Xa, shp[tr][h].values, Xb) for h in range(24)}, index=X.index[te]))
        print("LEAR", mo, flush=True)
    return {"direct": pd.concat(H), "shape": centred(pd.concat(S))}


# ---------------------------------------------------------------- gradient boosting and pooled ridge
def dummies(z, col, n):
    return pd.get_dummies(z[col]).reindex(columns=range(n), fill_value=0).values


def boosting(tr, te, cols, target):
    """Gradient boosting on hourly rows with the hour as a categorical feature."""
    m = HistGradientBoostingRegressor(min_samples_leaf=40, categorical_features=[cols.index("hour")], **HGB)
    return m.fit(tr[cols], tr[target]).predict(te[cols])


def pooled_design(a):
    """Regressors of pooled ridge, standardised on a: data.FULL with weekday and hour dummies."""
    xc = [c for c in data.FULL if c not in ("hour", "dow")]
    sc = Scaler().fit(a[xc])
    return lambda z: np.column_stack([sc.transform(z[xc]), dummies(z, "dow", 7), dummies(z, "hour", 24)])


def level_design(a):
    """Regressors of the daily-mean model, standardised on a: the daily regressors and weekday dummies."""
    sc = Scaler().fit(a[data.DAILY])
    return lambda z: np.column_stack([sc.transform(z[data.DAILY]), dummies(z, "dow", 7)])


def tune_rows(design, tr, target):
    """One penalty from GRID for a ridge on the rows of tr, chosen as in tune_group by the mean squared
    error of target on the last VAL days of the window after fitting on the rest."""
    val = tr.date.isin(np.sort(tr.date.unique())[-VAL:])
    a, b = tr[~val], tr[val]
    X = design(a)
    Xa, Xb = X(a), X(b)
    err = [((SkRidge(alpha=lam).fit(Xa, a[target]).predict(Xb) - b[target]) ** 2).mean() for lam in GRID]
    return GRID[int(np.argmin(err))]


def fit_rows(design, tr, te, targets, lam):
    """Forecasts of a ridge on the rows of tr for each target, with penalty lam."""
    X = design(tr)
    Xtr, Xte = X(tr), X(te)
    return [SkRidge(alpha=lam).fit(Xtr, tr[t]).predict(Xte) for t in targets]


def class_forecasts(kind, df):
    """Direct and shape-target forecasts of gradient boosting (kind 'boosting') or pooled ridge (kind
    'pooled'). Pooled ridge tunes its penalty on the price at every refit, and its shape-target model
    uses the same penalty, so that the two differ exactly by the leakage. For pooled ridge also the
    forecast of the daily mean of the level-deviation benchmark (days x 1), with its own tuned penalty,
    and the chosen penalties."""
    days = df.drop_duplicates("date").reset_index(drop=True)
    out = {"direct": [], "shape": [], "level": []}
    lams = []
    for mo in months():
        tr, te = (df[m] for m in window(df.date, mo))
        idx = pd.MultiIndex.from_frame(te[["date", "hour"]])
        if kind == "boosting":
            direct, shape = (boosting(tr, te, data.FULL, t) for t in ["price", "shape"])
        else:
            lp = tune_rows(pooled_design, tr, "price")
            direct, shape = fit_rows(pooled_design, tr, te, ["price", "shape"], lp)
            trd, ted = (days[m] for m in window(days.date, mo))
            ll = tune_rows(level_design, trd, "level")
            out["level"].append(pd.Series(fit_rows(level_design, trd, ted, ["level"], ll)[0], index=ted["date"].values))
            lams.append(pd.Series({"pooled": lp, "level": ll}, name=mo))
        out["direct"].append(pd.Series(direct, index=idx))
        out["shape"].append(pd.Series(shape, index=idx))
        print(kind, mo, flush=True)
    res = {"direct": pd.concat(out["direct"]).unstack(), "shape": centred(pd.concat(out["shape"]).unstack())}
    if kind == "pooled":
        res["level"] = pd.concat(out["level"]).reindex(res["direct"].index).to_frame()
        res["penalty"] = pd.DataFrame(lams)
    return res


# ---------------------------------------------------------------- forecast pool of the metric table
def pool_forecasts(feat, model_class, window_days):
    """8 information sets x one model class, with an estimation window of window_days days."""
    df = feat.dropna(subset=data.BASE + sum(data.GROUP_FEATS, []) + ["price"]).reset_index(drop=True)
    test_days = pd.Index(sorted(df.loc[(df.date >= data.TEST_START) & (df.date <= data.TEST_END), "date"].unique()))
    out = {m: pd.DataFrame(np.nan, index=test_days, columns=range(24)) for m in range(8)}
    for mo in months():
        start = mo.to_timestamp()
        tr = df[(df.date < start) & (df.date >= start - pd.Timedelta(days=window_days))]
        te = df[(df.date >= start) & (df.date <= mo.to_timestamp(how="end"))]
        for m in range(8):
            cols = data.feats_of(m)
            if model_class == "boosting":
                model = HistGradientBoostingRegressor(min_samples_leaf=40, categorical_features=[cols.index("hour")],
                                                      **HGB)
                pred = pd.Series(model.fit(tr[cols], tr["price"]).predict(te[cols]),
                                 index=pd.MultiIndex.from_frame(te[["date", "hour"]]))
            else:  # one ridge model per hour
                xc = [c for c in cols if c not in ("hour", "dow")]
                parts = []
                for h in range(24):
                    a, b = tr[tr.hour == h], te[te.hour == h]
                    sc = Scaler().fit(a[xc])
                    r = SkRidge(alpha=10.0).fit(np.column_stack([sc.transform(a[xc]), dummies(a, "dow", 7)]), a["price"])
                    parts.append(pd.Series(r.predict(np.column_stack([sc.transform(b[xc]), dummies(b, "dow", 7)])),
                                           index=pd.MultiIndex.from_frame(b[["date", "hour"]])))
                pred = pd.concat(parts)
            w = pred.unstack()
            out[m].loc[w.index, w.columns] = w.values
        print("pool", model_class, window_days, mo, flush=True)
    return out