#!/usr/bin/env python3
"""
Agent module.
Handles task selection logic based on agent type (random, binary, Bayesian).
Now includes support for pre-feeding burn-in results before first Bayesian decision.
"""

import random
from typing import Dict, Any
import numpy as np
import json

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from core.config import config
from utils.logging_utils import setup_logging_for_component

class Agent:
    def __init__(self):
        self.logger = setup_logging_for_component("Agent")
        self.config = config
        
        self.logger.info(f"Loading burn-in list from {config.initial_samples_path}")
        
        with open(config.initial_samples_path, "r") as f:
            data = json.load(f)
            
        # Handle both {"tasks": [...]} and [...] formats
        self.burn_in_list = data.get("tasks", data) if isinstance(data, dict) else data
    
    # -------------------------------------------------------------
    # Burn-in random selection function
    # -------------------------------------------------------------
    
    def select_random_task(self, task_space) -> Dict[str, Any]:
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
    
    def choose_next_task(self, X, y, exp_space, task_space, burn_in_flag):
        # Example:
        # X: shape (n_samples, 3), task coordinates for each sampled block
        # y: shape (n_samples,), metric values per block
        # ExpSpace: shape (N, 3), all possible task coordinates
        

        if burn_in_flag:

            # --- If burn-in list has items, pop next ---
            if self.burn_in_list:
                
                task_id = self.burn_in_list.pop(0)
                
                self.logger.info(f"[MAIN] 🔥 Burn-in task from list: {task_id}")
    
            # --- Otherwise: random sampling, avoiding duplicates ---
            else:
                
                task_dict = self.select_random_task(exp_space)
                task_id = task_dict.get("task_id")
                
                self.logger.info(f"[MAIN] 🔥 Burn-in random task: {task_id}")
        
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
            std = np.std(y)
            if std == 0: # guard for div by 0
                y_normed = y - np.mean(y)
            else:
                y_normed = (y - np.mean(y)) / std
            
            gpr = GaussianProcessRegressor(kernel=kernel, random_state=0, normalize_y=False)
            
            print(f'X: {len(X)}')
            
            print(f'y_normed: {y_normed.shape}')
            
            gpr.fit(X, y_normed)
            
            # Predict mean and std over full experimental space
            PredResponse, StdResponse = gpr.predict(exp_space, return_std=True)
            
            # Use UCB acquisition function to choose next exploration point
            next_point_idx = np.argmax(PredResponse + StdResponse * kappa)
            
            task_id = task_space["tasks"][next_point_idx]["task_id"]
            
            self.logger.info(f"[MAIN] 🤖 Agent chose task: {task_id}")
        
        return task_id
