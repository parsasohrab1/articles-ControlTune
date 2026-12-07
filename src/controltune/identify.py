"""MIMO ARX identification, free-run fit, steady-state gain, ensembles."""
from __future__ import annotations
import numpy as np


def standardize(U, Y, n_train):
    um, us = U[:n_train].mean(0), U[:n_train].std(0) + 1e-12
    ym, ys = Y[:n_train].mean(0), Y[:n_train].std(0) + 1e-12
    return (U - um) / us, (Y - ym) / ys, dict(um=um, us=us, ym=ym, ys=ys)


def build_regressor(U, Y, na=3, nb=3, nk=1):
    N, nu = U.shape
    ny = Y.shape[1]
    t0 = max(na, nb + nk - 1)
    rows = []
    for t in range(t0, N):
        phi = []
        for j in range(ny):
            phi.extend(Y[t - k, j] for k in range(1, na + 1))
        for i in range(nu):
            phi.extend(U[t - nk - k + 1, i] for k in range(nb))
        phi.append(1.0)
        rows.append(phi)
    return np.asarray(rows), t0


def fit_arx(U, Y, na=3, nb=3, nk=1):
    X, t0 = build_regressor(U, Y, na, nb, nk)
    Yt = Y[t0:]
    coef, *_ = np.linalg.lstsq(X, Yt, rcond=None)
    return {"coef": coef, "na": na, "nb": nb, "nk": nk, "nu": U.shape[1], "ny": Y.shape[1]}


def simulate(model, U, y0=None):
    na, nb, nk = model["na"], model["nb"], model["nk"]
    nu, ny = model["nu"], model["ny"]
    coef = model["coef"]
    N = len(U)
    Y = np.zeros((N, ny))
    if y0 is not None:
        Y[: len(y0)] = y0[:N]
    t0 = max(na, nb + nk - 1)
    for t in range(t0, N):
        phi = []
        for j in range(ny):
            phi.extend(Y[t - k, j] for k in range(1, na + 1))
        for i in range(nu):
            phi.extend(U[t - nk - k + 1, i] for k in range(nb))
        phi.append(1.0)
        Y[t] = np.asarray(phi) @ coef
    return Y


def free_run_fit(model, U, Y):
    ysim = simulate(model, U, y0=Y[: max(model["na"], model["nb"])])
    scores = []
    for j in range(Y.shape[1]):
        num = np.linalg.norm(Y[:, j] - ysim[:, j])
        den = np.linalg.norm(Y[:, j] - Y[:, j].mean()) + 1e-12
        scores.append(100.0 * (1.0 - num / den))
    return np.asarray(scores), ysim


def ss_gain(model):
    """Approximate steady-state gain matrix from ARX coefficients."""
    na, nb, nk = model["na"], model["nb"], model["nk"]
    nu, ny = model["nu"], model["ny"]
    coef = model["coef"]
    G = np.zeros((ny, nu))
    for j in range(ny):
        a = coef[:na, j] if False else None
    # coef rows: [y1 lags..., y2 lags..., ... u1 lags..., ..., const]
    for j in range(ny):
        a_sum = 0.0
        for jj in range(ny):
            a_jj = coef[jj * na : (jj + 1) * na, j]
            a_sum += a_jj.sum() if jj == j else 0.0
            # cross output terms also contribute at steady state
            if jj != j:
                a_sum += 0.0  # treat diagonal AR for gain map of single loop
        # For loop gain we use SISO slice: own AR + one input
        a_own = coef[j * na : (j + 1) * na, j]
        den = 1.0 - a_own.sum()
        base = ny * na
        for i in range(nu):
            b = coef[base + i * nb : base + (i + 1) * nb, j]
            G[j, i] = b.sum() / (den + 1e-12)
    return G


def model_stable(model):
    na, ny = model["na"], model["ny"]
    for j in range(ny):
        a = model["coef"][j * na : (j + 1) * na, j]
        # companion eigenvalues of 1 - a1 z^{-1} - ...
        companion = np.zeros((na, na))
        companion[0, :] = a
        if na > 1:
            companion[1:, :-1] = np.eye(na - 1)
        if np.any(np.abs(np.linalg.eigvals(companion)) >= 1.0 - 1e-9):
            return False
    return True


def moving_block_bootstrap_indices(n, block=100, rng=None):
    rng = np.random.default_rng(rng)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), size=n_blocks)
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    return idx


def ensemble_models(U, Y, n_boot=40, block=100, window=600, na=3, nb=3, nk=1, seed=0):
    rng = np.random.default_rng(seed)
    models = []
    n = len(U)
    for b in range(n_boot):
        idx = moving_block_bootstrap_indices(n, block, rng)
        models.append(fit_arx(U[idx], Y[idx], na, nb, nk))
    if n >= window:
        for start in range(0, n - window + 1, window):
            models.append(fit_arx(U[start : start + window], Y[start : start + window], na, nb, nk))
    return models
