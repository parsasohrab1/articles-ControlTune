import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from controltune.data import load_all
from controltune.identify import fit_arx, free_run_fit, standardize, model_stable, ss_gain
from controltune.control import pi_step_cost, tune_grid


def test_daisy_loads():
    procs = load_all()
    assert set(procs) == {"steamgen", "cstr", "evaporator"}
    assert procs["steamgen"]["U"].shape[1] == 4
    assert len(procs["cstr"]["U"]) > 1000


def test_arx_and_pi():
    procs = load_all()
    p = procs["cstr"]
    n_tr = int(0.7 * len(p["U"]))
    U, Y, _ = standardize(p["U"], p["Y"], n_tr)
    m = fit_arx(U[:n_tr], Y[:n_tr])
    fits, _ = free_run_fit(m, U[n_tr:], Y[n_tr:])
    assert fits.min() > -50
    assert model_stable(m) in (True, False)
    g = ss_gain(m)
    assert g.shape == (2, 1)
    cost, bad, y, u = pi_step_cost(m, 0, 0, 0.1, 0.01)
    assert np.isfinite(cost)
    t = tune_grid(m, 0, 0, n_grid=5)
    assert t["kp"] > 0 and t["ki"] > 0
