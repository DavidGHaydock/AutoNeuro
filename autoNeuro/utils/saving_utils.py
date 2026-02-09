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


def save_agent_decision(
    block_id,

    # Kernel parameters
    theta,
    theta_names,
    theta_bounds,
    length_scales,
    noise_level,
    nu,
    log_mll,
    # Acquisition
    acq_name,
    kappa,
    # Decision
    chosen_point,
    chosen_task_id,
    # Predictions
    y_normed,
    PredResponse,
    StdResponse,
    acq_vals,
    # Objects
    gpr,
    folder
):

    debug_folder = Path(folder) / "agent_decision_debug"
    debug_folder.mkdir(parents=True, exist_ok=True)

    info = {
        # =========================================================
        # 1. Kernel & Hyper-parameters
        # =========================================================
        "kernel": {
            "theta": np.asarray(theta).tolist(),
            "theta_names": list(theta_names),
            "theta_bounds": np.asarray(theta_bounds).tolist(),

            "interpreted": {
                "length_scales": np.asarray(length_scales).tolist(),
                "noise_level": float(noise_level),
                "nu": float(nu)
            }
        },

        # =========================================================
        # 2. Model fit quality
        # =========================================================
        "log_marginal_likelihood": float(log_mll),

        # =========================================================
        # 3. Acquisition function
        # =========================================================
        "acquisition": {
            "name": acq_name,
            "kappa": float(kappa),
            "values": np.asarray(acq_vals).tolist()
        },

        # =========================================================
        # 4. Predictions over discrete task space
        # =========================================================
        "predictions": {
            "mu": np.asarray(PredResponse).tolist(),
            "sigma": np.asarray(StdResponse).tolist(),
            "y_normed": np.asarray(y_normed).tolist()
        },

        # =========================================================
        # 5. Decision
        # =========================================================
        "optimum": {
            "continuous_point": np.asarray(chosen_point).tolist(),
            "discrete_task_id": chosen_task_id
        }
    }

    # ----- Save JSON -----
    json_path = debug_folder / f"agent_decision_block{block_id}.json"
    with open(json_path, "w") as f:
        json.dump(info, f, indent=2)

    # ----- Save full GP object -----
    gpr_path = debug_folder / f"agent_decision_block{block_id}_gpr.pkl"
    with open(gpr_path, "wb") as f:
        pickle.dump(gpr, f)
