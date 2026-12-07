"""DaISy process-industry identification records (KU Leuven STADIUS)."""
from __future__ import annotations
import gzip
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROCESSES = {
    "steamgen": {
        "file": "steamgen.dat.gz",
        "n_u": 4,
        "n_y": 4,
        "u_names": ["fuel", "air", "level_ref", "load_dist"],
        "y_names": ["drum_pressure", "excess_oxygen", "water_level", "steam_flow"],
    },
    "cstr": {
        "file": "cstr.dat.gz",
        "n_u": 1,
        "n_y": 2,
        "u_names": ["coolant_flow"],
        "y_names": ["concentration", "temperature"],
    },
    "evaporator": {
        "file": "evaporator.dat.gz",
        "n_u": 3,
        "n_y": 3,
        "u_names": ["feed_flow", "vapour_flow", "cooling_water"],
        "y_names": ["dry_matter", "product_flux", "outlet_temp"],
    },
}


def _load_raw(path: Path) -> np.ndarray:
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    return np.asarray(rows, dtype=float)


def load_process(name: str, data_dir: Path | None = None) -> dict:
    meta = PROCESSES[name]
    data_dir = Path(data_dir or DATA)
    path = data_dir / meta["file"]
    if not path.exists():
        raise FileNotFoundError(path)
    raw = _load_raw(path)
    need = meta["n_u"] + meta["n_y"]
    if raw.shape[1] == need + 1:
        raw = raw[:, 1:]
    elif raw.shape[1] > need:
        raw = raw[:, -need:]
    nu, ny = meta["n_u"], meta["n_y"]
    return {
        "name": name,
        "U": raw[:, :nu],
        "Y": raw[:, nu : nu + ny],
        "u_names": meta["u_names"],
        "y_names": meta["y_names"],
        "source": "DaISy / KU Leuven STADIUS",
        "url": "https://ftp.esat.kuleuven.be/pub/SISTA/data/process_industry/",
    }


def load_all(data_dir: Path | None = None) -> dict:
    return {k: load_process(k, data_dir) for k in PROCESSES}
