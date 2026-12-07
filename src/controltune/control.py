"""Discrete PI velocity-form tuning and closed-loop simulation on ARX models."""
from __future__ import annotations
import numpy as np
from .identify import simulate, ss_gain


def pi_step_cost(model, u_idx, y_idx, kp, ki, horizon=400, du_pen=0.01):
    """Simulate unit setpoint step on SISO loop embedded in MIMO ARX."""
    nu, ny = model["nu"], model["ny"]
    U = np.zeros((horizon, nu))
    Y = np.zeros((horizon, ny))
    e_prev = 0.0
    u = 0.0
    sp = 1.0
    for t in range(1, horizon):
        e = sp - Y[t - 1, y_idx]
        du = kp * (e - e_prev) + ki * e
        u = u + du
        e_prev = e
        U[t, u_idx] = u
        # one-step ahead using free simulation from current history is expensive;
        # use recursive ARX one-step with fixed past
        Y[t] = _one_step(model, U, Y, t)
        if not np.isfinite(Y[t, y_idx]) or abs(Y[t, y_idx]) > 50:
            return 1000.0, True, Y[:, y_idx], U[:, u_idx]
    mae = np.mean(np.abs(sp - Y[:, y_idx]))
    mdu = np.mean(np.abs(np.diff(U[:, u_idx], prepend=0)))
    return float(mae + du_pen * mdu), False, Y[:, y_idx], U[:, u_idx]


def _one_step(model, U, Y, t):
    na, nb, nk = model["na"], model["nb"], model["nk"]
    nu, ny = model["nu"], model["ny"]
    coef = model["coef"]
    if t < max(na, nb + nk - 1):
        return Y[t - 1]
    phi = []
    for j in range(ny):
        phi.extend(Y[t - k, j] for k in range(1, na + 1))
    for i in range(nu):
        phi.extend(U[t - nk - k + 1, i] for k in range(nb))
    phi.append(1.0)
    return np.asarray(phi) @ coef


def tune_grid(model, u_idx, y_idx, mode="nominal", ensemble=None, n_grid=17):
    G = ss_gain(model)
    g = G[y_idx, u_idx]
    if abs(g) < 1e-8:
        g = 1.0
    kps = np.logspace(-2, 2, n_grid) / abs(g)
    kis = np.logspace(-3, 1, n_grid) / abs(g)
    best = None
    for kp in kps:
        for ki in kis:
            if mode == "nominal" or ensemble is None:
                cost, unstable, *_ = pi_step_cost(model, u_idx, y_idx, kp, ki)
                score = cost
            else:
                costs = []
                for m in ensemble:
                    c, *_ = pi_step_cost(m, u_idx, y_idx, kp, ki)
                    costs.append(c)
                score = float(np.quantile(costs, 0.9))
            if best is None or score < best[0]:
                best = (score, float(kp), float(ki))
    return {"cost": best[0], "kp": best[1], "ki": best[2]}


def evaluate_controller(models, u_idx, y_idx, kp, ki):
    costs, unst = [], 0
    for m in models:
        c, bad, *_ = pi_step_cost(m, u_idx, y_idx, kp, ki)
        costs.append(c)
        unst += int(bad)
    arr = np.asarray(costs)
    return {
        "unstable_share": unst / max(1, len(models)),
        "p90_cost": float(np.quantile(arr, 0.9)),
        "median_cost": float(np.median(arr)),
    }
