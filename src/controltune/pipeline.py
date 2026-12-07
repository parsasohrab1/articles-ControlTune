"""End-to-end ControlTune audit on DaISy loops."""
from __future__ import annotations
import numpy as np
from .data import load_all
from .identify import (
    standardize,
    fit_arx,
    free_run_fit,
    ss_gain,
    model_stable,
    ensemble_models,
)
from .control import tune_grid, evaluate_controller


def run_audit(data_dir=None, n_boot=25, n_grid=11, fit_min=30.0, gain_min=0.05, seed=0):
    results = {"processes": {}, "loops": [], "summary": {}}
    for name, proc in load_all(data_dir).items():
        U, Y = proc["U"], proc["Y"]
        n = len(U)
        n_tr = int(0.7 * n)
        Us, Ys, _ = standardize(U, Y, n_tr)
        model = fit_arx(Us[:n_tr], Ys[:n_tr])
        fits, _ = free_run_fit(model, Us[n_tr:], Ys[n_tr:])
        G = ss_gain(model)
        stable = model_stable(model)
        results["processes"][name] = {
            "n": int(n),
            "fits": fits.tolist(),
            "y_names": proc["y_names"],
            "u_names": proc["u_names"],
            "stable": bool(stable),
        }
        # build ensembles on train / later
        ens_tune = ensemble_models(Us[:n_tr], Ys[:n_tr], n_boot=n_boot, seed=seed)
        ens_later = ensemble_models(Us[n_tr:], Ys[n_tr:], n_boot=max(10, n_boot // 2), seed=seed + 1)
        for yi, yname in enumerate(proc["y_names"]):
            if fits[yi] < fit_min or not stable:
                continue
            for ui, uname in enumerate(proc["u_names"]):
                g = float(G[yi, ui])
                if abs(g) < gain_min:
                    continue
                nom = tune_grid(model, ui, yi, mode="nominal", n_grid=n_grid)
                rob = tune_grid(model, ui, yi, mode="robust", ensemble=ens_tune, n_grid=n_grid)
                det = {"kp": nom["kp"] / 2, "ki": nom["ki"] / 2}
                ev_n = evaluate_controller(ens_later, ui, yi, nom["kp"], nom["ki"])
                ev_r = evaluate_controller(ens_later, ui, yi, rob["kp"], rob["ki"])
                ev_d = evaluate_controller(ens_later, ui, yi, det["kp"], det["ki"])
                same = abs(nom["kp"] - rob["kp"]) < 1e-12 and abs(nom["ki"] - rob["ki"]) < 1e-12
                results["loops"].append(
                    {
                        "id": f"{name}:{uname}->{yname}",
                        "process": name,
                        "input": uname,
                        "output": yname,
                        "fit": float(fits[yi]),
                        "gain": g,
                        "same_gains": bool(same),
                        "nominal": {**nom, **ev_n},
                        "robust": {**rob, **ev_r},
                        "detuned": {**det, **ev_d},
                    }
                )
    loops = results["loops"]
    def count(pred):
        return sum(1 for L in loops if pred(L))

    results["summary"] = {
        "n_loops": len(loops),
        "same_gains": count(lambda L: L["same_gains"]),
        "robust_cost_better_5": count(
            lambda L: L["robust"]["p90_cost"] < 0.95 * L["nominal"]["p90_cost"]
            and L["nominal"]["p90_cost"] < 999
        ),
        "robust_cost_worse_5": count(
            lambda L: L["robust"]["p90_cost"] > 1.05 * L["nominal"]["p90_cost"]
            and L["robust"]["p90_cost"] < 999
        ),
        "nominal_any_unstable": count(lambda L: L["nominal"]["unstable_share"] > 0),
        "robust_any_unstable": count(lambda L: L["robust"]["unstable_share"] > 0),
        "detuned_any_unstable": count(lambda L: L["detuned"]["unstable_share"] > 0),
        "detuned_cost_worse_5": count(
            lambda L: L["detuned"]["p90_cost"] > 1.05 * L["nominal"]["p90_cost"]
        ),
    }
    return results
