"""
Experiment Manager Module

Handles the creation and organization of timestamped experiment folders and data saving.
Each experiment run gets its own folder with the structure:
results/
  Results_YY_MM_DD_HH_MM_SS/
    logs_YY_MM_DD_HH_MM_SS/
    blocks/
    experiments/
    feedback/
    bayesian/
"""

import json
import csv
from datetime import datetime
import os
from pathlib import Path

from core.config import config

def create_base_results_folder():
    
    base_dir = config.base_dir
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_root = os.path.join(base_dir, 'results', f"results_{timestamp}")

    os.makedirs(results_root, exist_ok=True)

    return results_root
    
def save_json(path, data):
    """
    Save a dict/list to JSON. Safe and atomic.
    """
    
    path = Path(path)
    tmp_path = path.with_suffix(".tmp")
    
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
        
    tmp_path.replace(path)
    
def save_csv(path, rows):
    """
    Save iterable of dicts to CSV.
    
    rows: list/dict-like objects (all should have identical keys)
    """
    
    path = Path(path)
    rows = list(rows)
    
    if not rows:
        raise ValueError(f"Cannot write CSV: no rows provided for {path}")
        
    tmp_path = path.with_suffix(".tmp")
    
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        
    tmp_path.replace(path)
    