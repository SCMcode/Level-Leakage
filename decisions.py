"""
The decisions of Table 1 and their daily costs for a forecast F and realised prices Y (days x 24).

  flexible load     buys 4 MWh in the 4 hours with the lowest forecast price, at most 1 MWh per hour
  battery           buys at most 1 MWh to charge and sells at most 1 MWh per hour, stores eta times the
                    energy it buys, holds at most 2 MWh and is empty at the start and end of the day,
                    dispatched on the forecast by dynamic programming over a 0.1 MWh grid, which is
                    exact for eta in {1, 0.8} (python decisions.py checks it against a mixed-integer program)
  electric boiler   1 MWh of heat per hour from electricity (efficiency 1) or from the gas option at
                    (gas + 0.202 EUA) / 0.9 per MWh, whichever has the lower forecast cost
"""
import numpy as np


def flex_cost(F, Y, q=4):
    pick = np.argsort(F, 1, kind="stable")[:, :q]  # ties go to the earlier hour
    return np.take_along_axis(Y, pick, 1).sum(1)


def battery_plan(F, eta, step=0.1, cap=2.0, power=1.0):
    """Grid energy per hour (days x 24, positive = purchase) of the battery dispatched on F.
    Charging stores eta times the energy bought, so that with eta a multiple of the grid step every
    vertex of the feasible set lies on the grid."""
    S = int(round(cap / step)) + 1
    lev = np.arange(S) * step
    dlt = lev[None, :] - lev[:, None]  # stored-energy change s -> s'
    grid = np.where(dlt > 0, dlt / eta, dlt)
    feas = np.where(dlt > 0, dlt <= power * eta + 1e-9, -dlt <= power + 1e-9)
    grid = np.where(feas, grid, np.nan)
    D, H = F.shape
    V = np.full((D, S), np.inf)
    V[:, 0] = 0.0
    choice = np.zeros((H, D, S), dtype=np.int16)
    for h in range(H - 1, -1, -1):
        tot = F[:, h, None, None] * grid[None] + V[:, None, :]
        tot = np.where(np.isnan(tot), np.inf, tot)
        choice[h] = tot.argmin(2)
        V = np.take_along_axis(tot, choice[h][:, :, None], 2)[:, :, 0]
    s = np.zeros(D, dtype=np.int64)
    G = np.zeros((D, H))
    for h in range(H):
        s2 = choice[h][np.arange(D), s]
        G[:, h] = grid[s, s2]
        s = s2
    return G


def heat_cost(F, Y, boiler):
    return np.where(F < boiler[:, None], Y, boiler[:, None]).sum(1)


def boiler_price(fuel):
    return (fuel["gas"].values + 0.202 * fuel["eua"].values) / 0.9


def daily_costs(F, Y, fuel):
    boiler = boiler_price(fuel)
    c = {"flex": flex_cost(F, Y), "eboiler": heat_cost(F, Y, boiler)}
    for eta in [1.0, 0.8]:
        c[f"bat_{eta}"] = (battery_plan(F, eta) * Y).sum(1)
    return c


def _milp_cost(f, eta, cap=2.0, power=1.0):
    """Optimal daily cost of the battery on prices f from a mixed-integer program (check only)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    n = len(f)
    # variables: energy bought to charge c, energy sold d, charging indicator b (n each)
    A, lb, ub = [], [], []
    for h in range(n):
        row = np.zeros(3 * n); row[:h + 1] = eta; row[n:n + h + 1] = -1
        A.append(row); lb.append(0); ub.append(cap)          # stored energy after hour h in [0, cap]
        row = np.zeros(3 * n); row[h] = 1; row[2 * n + h] = -power
        A.append(row); lb.append(-np.inf); ub.append(0)      # charge only if b = 1
        row = np.zeros(3 * n); row[n + h] = 1; row[2 * n + h] = power
        A.append(row); lb.append(-np.inf); ub.append(power)  # discharge only if b = 0
    row = np.zeros(3 * n); row[:n] = eta; row[n:2 * n] = -1
    A.append(row); lb.append(0); ub.append(0)                # empty at the end of the day
    hi = np.concatenate([np.full(2 * n, power), np.ones(n)])
    res = milp(np.concatenate([f, -f, np.zeros(n)]), constraints=LinearConstraint(np.array(A), lb, ub),
               bounds=Bounds(np.zeros(3 * n), hi), integrality=np.r_[np.zeros(2 * n), np.ones(n)],
               options={"mip_rel_gap": 0})                   # solve to optimality, not to the default 0.01% gap
    return res.fun


if __name__ == "__main__":
    import time
    import data
    P = data.build_panel("DK1").pivot(index="date", columns="hour", values="price").dropna().values[-300:]
    for eta in [1.0, 0.8]:
        t = time.time()
        dp = (battery_plan(P, eta) * P).sum(1)
        t_dp = time.time() - t
        t = time.time()
        mip = np.array([_milp_cost(p, eta) for p in P])
        t_mip = time.time() - t
        print(f"eta {eta}: max |DP - MILP| {np.abs(dp - mip).max():.2e} EUR per day, "
              f"{len(P)} days in {t_dp:.2f} s (DP) and {t_mip:.1f} s (MILP)")