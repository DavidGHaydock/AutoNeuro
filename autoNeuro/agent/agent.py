#!/usr/bin/env python3
"""
Agent module.
Handles task selection logic based on agent type (random, binary, Bayesian).
Now includes support for pre-feeding burn-in results before first Bayesian decision.
"""

import random
from typing import Dict, Any, Optional
import numpy as np
import time
import logging

# -------------------------------------------------------------
# Global variables
# -------------------------------------------------------------
_burn_in_list = None

_agent_logger = None

# -------------------------------------------------------------
# Burn-in random selection function
# -------------------------------------------------------------

def select_random_task(task_space: Dict[str, Any]) -> Dict[str, Any]:
    """
    Select a pseudo-random task not in the exclude list from the task space.
    Returns the full task dictionary, not just an ID.
    """
    if not task_space or 'tasks' not in task_space or not task_space['tasks']:
        raise ValueError("Task space is empty or missing 'tasks' key")

    # Accept either task_id or variant_id as unique identifiers
    available_tasks = [
        t for t in task_space['tasks']
        if (t.get('variant_id') or t.get('task_id'))
    ]

    if not available_tasks:
        raise ValueError("No unused tasks available for selection")

    task = random.choice(available_tasks)
    return task



# -------------------------------------------------------------
# Task selection
# -------------------------------------------------------------


from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

def choose_next_task(X, y, exp_space, config, burn_in_flag, agent_logger):
    # Example:
    # X: shape (n_samples, 3), task coordinates for each sampled block
    # y: shape (n_samples,), metric values per block
    # ExpSpace: shape (N, 3), all possible task coordinates
    
    global _burn_in_list
    
    global _agent_logger
    if agent_logger is None:
        agent_logger = _agent_logger
    
    if burn_in_flag:
        # --- Initialise burn-in list on first use ---
        if _burn_in_list is None and config.initial_samples_path:
            try:
                import json
                agent_logger.info(f"Loading burn-in list from {config.initial_samples_path}")
                with open(config.initial_samples_path, "r") as f:
                    data = json.load(f)
                # Handle both {"tasks": [...]} and [...] formats
                _burn_in_list = data.get("tasks", data) if isinstance(data, dict) else data
                agent_logger.info(f"Loaded {len(_burn_in_list)} initial samples: {_burn_in_list}")
            except Exception as e:
                agent_logger.error(f"Failed to load burn-in list: {e}")
                _burn_in_list = []

        # --- If burn-in list has items, pop next ---
        if _burn_in_list:
            task_id = _burn_in_list.pop(0)
            agent_logger.info(f"🔥 Burn-in task from list: {task_id}")
            return task_id

        # --- Otherwise: random sampling, avoiding duplicates ---
        else:
            task_dict = select_random_task(exp_space)
            task_id = task_dict.get("task_id")
            agent_logger.info(f"🔥 Burn-in random task: {task_id}")
            return task_id
    
    elif not burn_in_flag:
    
        # adaptive length scale
        n_dims = exp_space.shape[1]
        length_scales = []
        for i in range(n_dims):
            axis_vals = exp_space[:, i]
            axis_range = axis_vals.max() - axis_vals.min()
            # Use a fraction of the range as initial scale
            length_scales.append(axis_range * config.len_scale_fraction)
        
        kernel = 1 * WhiteKernel() + 1.0 * Matern(length_scale=length_scales, nu=config.matern_nu)
        kappa = config.ucb_kappa
        
        # Normalise y for numerical stability
        y_normed = (y - np.mean(y)) / np.std(y)
        
        gpr = GaussianProcessRegressor(kernel=kernel, random_state=0, normalize_y=False)
        gpr.fit(X, y_normed)
        
        # Predict mean and std over full experimental space
        PredResponse, StdResponse = gpr.predict(exp_space, return_std=True)
        
        # Use UCB acquisition function to choose next exploration point
        next_point_idx = np.argmax(PredResponse + StdResponse * kappa)
        next_coord = exp_space[next_point_idx]
    
    return next_coord
