"""
Experiment Manager Module

Handles the creation and organization of timestamped experiment folders and data saving.
Each experiment run gets its own folder with the structure:
results/
  Results_YY_MM_DD_HH_MM_SS/

"""

import json
from datetime import datetime
import os
import numpy as np
from pathlib import Path
import pickle

from core.config import config

#results_root = None


def create_base_results_folder():
    
    base_dir = config.base_dir
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_root = os.path.join(base_dir, 'results', f"results_{timestamp}")
    
    os.makedirs(results_root, exist_ok=True)
    
    return results_root


def save_pickle(data, filename, folder):
    save_path = os.path.join(folder, f"{filename}_data.pkl")
    with open(save_path, 'wb') as f:
        pickle.dump(data, f)
        

def save_glm_step(step_name: str, block_id: int, data, folder):
    """
    Save an intermediate step of the GLM calculation.
    Convert numpy arrays to lists automatically.
    """
    debug_folder = os.path.join(folder, "glm_debug")
    os.makedirs(debug_folder, exist_ok=True)
    
    filename = f"{step_name}_block{block_id}.json"
    save_path = os.path.join(debug_folder, filename)
    
    # Convert any numpy arrays in dict/list to lists recursively
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(x) for x in obj]
        else:
            return obj
        
    safe_data = convert(data)
    
    with open(save_path, "w") as f:
        json.dump(safe_data, f)


def save_agent_decision(block_id: int, info: dict, task_id: str, folder):
    debug_folder = Path(folder) / "agent_decision_debug"
    debug_folder.mkdir(parents=True, exist_ok=True)

    record = {
        "kernel": {
            "theta": np.asarray(info["theta"]).tolist(),
            "theta_names": list(info["theta_names"]),
            "theta_bounds": np.asarray(info["theta_bounds"]).tolist(),
            "interpreted": {
                "length_scales": float(info["length_scale"]),
                "noise_level": float(info["noise_level"]),
                "nu": float(info["nu"]),
            },
        },
        "log_marginal_likelihood": float(info["log_marginal_likelihood"]),
        "acquisition": {
            "name": "UCB",
            "kappa": float(info["kappa"]),
            "values": np.asarray(info["acq"]).tolist(),
        },
        "predictions": {
            "mu": np.asarray(info["mu"]).tolist(),
            "sigma": np.asarray(info["sigma"]).tolist(),
        },
        "optimum": {
            "continuous_point": np.asarray(info["continuous_point"]).tolist(),
            "discrete_task_id": task_id,
        },
        "y_normed": np.asarray(info["y_normed"]).tolist(),
    }
    with open(debug_folder / f"agent_decision_block{block_id}.json", "w") as f:
        json.dump(record, f, indent=2)

    if info.get("gpr") is not None:
        with open(debug_folder / f"agent_decision_block{block_id}_gpr.pkl", "wb") as f:
            pickle.dump(info["gpr"], f)


def load_warm_start(folder, space):
    """A previous run's blocks as (indices into this space, metric values)."""
    folder = Path(folder)
    with open(folder / "task_names_data.pkl", "rb") as f:
        names = pickle.load(f)
    with open(folder / "block_ids_data.pkl", "rb") as f:
        bids = pickle.load(f)
    with open(folder / "visited_metrics_data.pkl", "rb") as f:
        metrics = np.asarray(pickle.load(f), float).reshape(-1)
    seq, last = [], None
    for t, b in zip(names, bids):
        if b > 0 and b != last:
            seq.append(t); last = b
    k = min(len(seq), len(metrics))
    idx, vals = [], []
    for t, m in zip(seq[:k], metrics[:k]):
        if t in space.task_ids:
            idx.append(space.task_ids.index(t)); vals.append(float(m))
    return np.asarray(idx, int), np.asarray(vals, float)
