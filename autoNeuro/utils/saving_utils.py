"""
Experiment Manager Module

Handles the creation and organization of timestamped experiment folders and data saving.
Each experiment run gets its own folder with the structure:
results/
  Results_YY_MM_DD_HH_MM_SS/

"""

import json
import csv
from datetime import datetime
import os
import numpy as np
from pathlib import Path
import pickle
import pandas as pd

from core.config import config

#results_root = None


def create_base_results_folder():
    
    global results_root
    
    base_dir = config.base_dir
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_root = os.path.join(base_dir, 'results', f"results_{timestamp}")

    os.makedirs(results_root, exist_ok=True)

    return results_root


def save_pickle(data, filename):
    save_path = os.path.join(results_root, f"{filename}_data.pkl")
    with open(save_path, 'wb') as f:
        pickle.dump(data, f)
        

def save_glm_step(step_name: str, block_id: int, data):
    """
    Save an intermediate step of the GLM calculation.
    Convert numpy arrays to lists automatically.
    """
    debug_folder = os.path.join(results_root, "glm_debug")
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


def save_agent_decision(block_id: int, length_scales, y_normed, PredResponse, StdResponse, acq_vals, gpr):
    # Create debug folder
    debug_folder = Path(results_root) / "agent_decision_debug"
    debug_folder.mkdir(parents=True, exist_ok=True)

    # Save arrays & info as JSON
    info = {
        "length_scales": length_scales,
        "y_normed": y_normed.tolist(),
        "PredResponse": PredResponse.tolist(),
        "StdResponse": StdResponse.tolist(),
        "acq_vals": acq_vals.tolist()
    }
    json_path = debug_folder / f"agent_decision_block{block_id}.json"
    with open(json_path, "w") as f:
        json.dump(info, f, indent=2)

    # Save trained GP as pickle
    gpr_path = debug_folder / f"agent_decision_block{block_id}_gpr.pkl"
    with open(gpr_path, "wb") as f:
        pickle.dump(gpr, f)


def save_registration_transform(volume_idx: int, transform: dict, initial: bool = False, base_folder: str = None):
    """
    Save registration transform for a specific volume.

    Parameters:
    - volume_idx (int): Index of the volume (0 for initial, >0 for subsequent volumes)
    - transform (dict): Registration transform dictionary returned by ANTs registration
    - initial (bool): Whether this is the initial full registration
    """
    
    debug_folder = Path(base_folder) / "registration_debug"
    debug_folder.mkdir(parents=True, exist_ok=True)
    
    if initial:
        filename = "initial_registration.pkl"
    else:
        filename = f"rigid_registration_vol{volume_idx}.pkl"

    save_path = os.path.join(debug_folder, filename)

    with open(save_path, "wb") as f:
        pickle.dump(transform, f)