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
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, Product, Sum

from core.config import config
from utils.logging_utils import setup_logging_for_component
from utils.saving_utils import save_agent_decision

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
    
    def choose_next_task(self, X, y, task_space, burn_in_flag, save_path):
        # Example:
        # X: shape (n_samples, 3), task coordinates for each sampled block
        # y: shape (n_samples,), metric values per block
        # task_space: task_space initially loaded object
        # burn_in_flag: 
        
        # get the task space dimensions, and the coordinates of the overall
        # task space
        dims = task_space["dimensions"]
        exp_space = np.array([
            [task["dimension_values"][dim] for dim in dims]
            for task in task_space["tasks"]
        ])
        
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

            # define the Matern Kernel with the len scale bounds and the config defined matern nu
            kernel =  (1.0 * Matern(length_scale=config.len_scale_init, length_scale_bounds=config.len_scale_bounds, nu=config.matern_nu)) #(WhiteKernel(noise_level=config.white_noise_weight)) + \
            # using UCB, so grab user defined kappa from the config
            
            # log decay of kappa over time
            if config.kappa_adaptation_heuristic == "inv_log_decay":
                kappa = config.initial_kappa_ucb / np.log(len(X) + 1)

            elif config.kappa_adaptation_heuristic == 'linear_decay':
                kappa = config.initial_kappa_ucb*(1 - (len(X)/config.total_task_blocks))

            elif config.kappa_adaptation_heuristic == 'static':
                kappa = config.initial_kappa_ucb

            self.logger.info(f'[MAIN]: Kappa = {kappa}')
                
            # Normalise y for numerical stability
            std = np.std(y)
            if std == 0: # guard for div by 0
                y_normed = y - np.mean(y)
            else:
                y_normed = (y - np.mean(y)) / std
            
            # define the Gaussian Process
            gpr = GaussianProcessRegressor(kernel=kernel, random_state=0, normalize_y=False)
            
            print(f'X: {len(X)}')
            
            print(f'y_normed: {y_normed.shape}')
            
            # fit x and y to the GPR
            gpr.fit(X, y_normed)
            
            # use the current understanding of the space (that which has been sampled in X)
            PredResponse, StdResponse = gpr.predict(exp_space, return_std=True)
            
            acq_vals = PredResponse + StdResponse * kappa
            
            # Use UCB acquisition function to choose next exploration point
            # this is the max point in the 
            next_point_idx = np.argmax(acq_vals)
            
            task_id = task_space["tasks"][next_point_idx]["task_id"]
            
            self.logger.info(f"[MAIN] 🤖 Agent chose task: {task_id}")
            
            block_id = len(X)  # or whatever block counter you use
            
            trained_kernel = gpr.kernel_
            #length_scale_used = trained_kernel.k2.length_scale

            matern = self.find_kernel(trained_kernel, Matern)
            #white = self.find_kernel(trained_kernel, WhiteKernel)

            length_scale = matern.length_scale
            nu = matern.nu
            #noise_level = white.noise_level

            theta = trained_kernel.theta
            bounds = trained_kernel.bounds
            hp_names = [hp.name for hp in trained_kernel.hyperparameters]

            save_agent_decision(
                block_id=block_id,

                # --- Kernel / GP parameters ---
                theta=theta,
                theta_names=hp_names,
                theta_bounds=bounds,

                length_scales=length_scale,
                #noise_level=noise_level,
                nu=nu,

                log_mll=gpr.log_marginal_likelihood_value_,

                # --- Acquisition info ---
                acq_name="UCB",
                kappa=kappa,

                # --- Decision ---
                chosen_point=exp_space[next_point_idx],
                chosen_task_id=task_id,

                # --- Predictions ---
                y_normed=y_normed,
                PredResponse=PredResponse,
                StdResponse=StdResponse,
                acq_vals=acq_vals,

                # --- Objects ---
                gpr=gpr,

                folder=save_path
            )

        return task_id

    def find_kernel(self, kernel, target):
        if isinstance(kernel, target):
            return kernel
        if isinstance(kernel, (Product, Sum)):
            found = self.find_kernel(kernel.k1, target)
            if found:
                return found
            return self.find_kernel(kernel.k2, target)
        return None