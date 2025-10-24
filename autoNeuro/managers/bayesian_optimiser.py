#!/usr/bin/env python3
"""
Bayesian Optimiser Module.
Pure Bayesian optimization logic for task selection.
"""

import random
import warnings
from typing import Dict, Any, List, Optional
import numpy as np
from dataclasses import dataclass
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
from scipy.optimize import minimize
import logging

from utils.error_handling import ErrorHandler

@dataclass
class TaskResult:
    """Data structure to store task performance results."""
    task_id: str
    metric: float
    timestamp: float
    experiment_params: Dict[str, float]
    bo_info: Optional[Dict[str, Any]] = None

class BayesianOptimiser:
    """
    Pure Bayesian optimisation for task selection.
    Uses Matern kernel and proper acquisition function optimisation.
    """
    
    def __init__(self, task_space_dict: Dict[str, Any], experiment_manager=None, config=None):
        
        # task space
        self.task_space = task_space_dict
        
        if "tasks" not in self.task_space or not isinstance(self.task_space["tasks"], list):
            raise ValueError("task_space must contain a list of tasks under key 'tasks'")
        
        if "dimensions" not in self.task_space or not isinstance(self.task_space["dimensions"], list):
            raise ValueError("task_space must define a list of 'dimensions'")
        
        if "dimension_labels" not in self.task_space or not isinstance(self.task_space["dimension_labels"], dict):
            raise ValueError("task_space must define a dict of 'dimension_labels'")
        
        # Preserve the correct order of dimensions
        dimension_order = self.task_space["dimensions"]
        
        # Map to their semantic labels in order
        self.experiment_axes = [self.task_space["dimension_labels"][dim] for dim in dimension_order]
        
        # logging init
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("BayesianOptimiser")

        else:
            raise ValueError("BayesianOptimiser requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        
        self.logger.info(f"Using experiment axes: {self.experiment_axes}")
        
        # Performance history
        self.task_history: List[TaskResult] = []
        
        # GP model
        self.gp = None
        self.scaler = StandardScaler()
        
        # Load configuration
        if config is None or not hasattr(config, 'bayesian_optimisation') or config.bayesian_optimisation is None:
            raise ValueError("bayesian_optimisation configuration is required in config")
        
        # get optimiser settings
        bo_config = config.bayesian_optimisation
        
        # Parameters from config (no fallbacks)
        self.min_samples_for_gp = bo_config['min_samples_for_gp']
        self.random_state = np.random.RandomState(42)
        
        # Acquisition function parameters from config
        self.acquisition_function = bo_config['acquisition_function']
        self.ei_xi = bo_config['ei_xi']
        self.ucb_kappa = bo_config['ucb_kappa']
        self.pi_xi = bo_config['pi_xi']
        
        # GP parameters from config
        self.gp_alpha = bo_config['gp_alpha']
        self.gp_n_restarts = bo_config['gp_n_restarts']
        
        # Kernel parameters from config
        self.kernel_type = bo_config['kernel_type']
        self.kernel_nu = bo_config['kernel_nu']
        self.white_noise = bo_config['white_noise']
        # Length scale bounds - more conservative than before to prevent overfitting
        # (Previous: 1e-2 to 50.0 was too wide, calculated bounds 0.3-0.6 might be too restrictive)
        self.kernel_length_scale_bounds = (0.1, 1.0)  # Conservative bounds for 3D task space
        
        # Task space analysis
        self._analyse_task_space()
        
    def _analyse_task_space(self):
        """Analyse the task space to extract dimensions and bounds."""
        if not self.task_space or 'tasks' not in self.task_space:
            raise ValueError("Invalid task space structure")
        
        self.dimensions = self.task_space.get('dimensions', [])
        if not self.dimensions:
            raise ValueError("Task space must have 'dimensions' defined")
        
        if not self.task_space or 'tasks' not in self.task_space:
            raise ValueError("Invalid task space structure")
    
        self.dimensions = self.task_space.get('dimensions', [])
        self.tasks = self.task_space['tasks']
        
        # Extract dimension values
        self.dimension_values = {}
        for dim in self.dimensions:
            values = set()
            for task in self.tasks:
                if "dimension_values" in task and dim in task["dimension_values"]:
                    values.add(task["dimension_values"][dim])
            self.dimension_values[dim] = sorted(list(values))

        
        # Create bounds for optimisation (continuous space)
        self.bounds = np.array([
            [min(values), max(values)] for values in self.dimension_values.values()
        ])
        
        self.logger.info(f"Task space dimensions: {self.dimensions}")
        self.logger.info(f"Dimension values: {self.dimension_values}")
        self.logger.info(f"Optimisation bounds: {self.bounds}")
    
    def add_observation(self, task_id: str, metric: float, timestamp: float, bo_info: Optional[Dict[str, Any]] = None):
        """Add a task result to the history and retrain GP if needed."""
        # Find the task in the task space
        task_data = None
        for task in self.tasks:
            if task.get('variant_id') == task_id or task.get('task_id') == task_id:
                task_data = task
                break

        
        if task_data is None:
            self.logger.warning(f"Task {task_id} not found in task space")
            return
        
        # Create task result with BO information
        # Extract experiment parameters dynamically
        experiment_params = {}
        for axis in self.experiment_axes:
            experiment_params[axis] = task_data["dimension_values"].get(axis, 0.0)

        
        result = TaskResult(
            task_id=task_id,
            metric=metric,
            timestamp=timestamp,
            experiment_params=experiment_params
        )
        
        # Add BO information if available
        if bo_info:
            result.bo_info = bo_info
        elif hasattr(self, '_last_bo_info') and self._last_bo_info:
            result.bo_info = self._last_bo_info
            self.logger.info(f"Added BO info to observation: {task_id}")
        
        self.task_history.append(result)
        self.logger.info(f"Added observation: {task_id} -> {metric:.4f}")
        
        # Retrain GP model (if enough samples)
        if len(self.task_history) >= self.min_samples_for_gp:
            self._train_gp_model()
    
    def _train_gp_model(self):
        """Train the Gaussian Process model on historical data."""
        if len(self.task_history) < self.min_samples_for_gp:
            return
        
        # Prepare training data
        X = []
        y = []
        for result in self.task_history:
            features = [result.experiment_params[axis] for axis in self.experiment_axes]
            X.append(features)
            y.append(result.metric)
        
        X = np.array(X)
        y = np.array(y)
        
        # Scale features (only fit scaler on first use)
        if not hasattr(self.scaler, 'scale_'):
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        # Create kernel based on config
        if self.kernel_type == 'rbf':
            kernel = RBF(length_scale_bounds=self.kernel_length_scale_bounds)
        elif self.kernel_type == 'matern':
            kernel = Matern(nu=self.kernel_nu, length_scale_bounds=self.kernel_length_scale_bounds)
        elif self.kernel_type == 'white':
            kernel = WhiteKernel(noise_level=self.white_noise)
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel_type}")
        
        # Add white noise if specified
        if self.white_noise > 0 and self.kernel_type != 'white':
            kernel = kernel + WhiteKernel(noise_level=self.white_noise)
        
        # Train GP with configurable parameters
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=self.gp_alpha,  # Configurable noise level
            normalize_y=True,
            n_restarts_optimizer=self.gp_n_restarts,  # Configurable optimization attempts
            random_state=self.random_state
        )
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.gp.fit(X_scaled, y)
            
            # Log GP hyperparameters to monitor for overfitting
            if hasattr(self.gp, 'kernel_') and self.gp.kernel_ is not None:
                kernel_params = self.gp.kernel_.get_params()
                self.logger.debug(f"GP kernel parameters: {kernel_params}")
                
                # Check for signs of overfitting
                if 'length_scale' in kernel_params:
                    length_scale = kernel_params['length_scale']
                    if isinstance(length_scale, np.ndarray):
                        length_scale = length_scale[0]
                    if length_scale < 0.01:
                        self.logger.warning(f"Very small length scale ({length_scale:.6f}) - possible overfitting")
                    elif length_scale > 20.0:
                        self.logger.warning(f"Very large length scale ({length_scale:.6f}) - possible underfitting")
                
                # Log marginal likelihood for model comparison
                if hasattr(self.gp, 'log_marginal_likelihood_value_'):
                    self.logger.debug(f"GP log marginal likelihood: {self.gp.log_marginal_likelihood_value_:.3f}")
            
            self.logger.info("GP model trained successfully")
        except Exception as e:
            self.error_handler.handle_error(e, "bayesian optimization")
            self.gp = None
    
    def _expected_improvement(self, X: np.ndarray) -> np.ndarray:
        """Calculate Expected Improvement acquisition function."""
        if self.gp is None or len(self.task_history) == 0:
            self.logger.warning("GP not available for EI calculation, returning zeros")
            return np.zeros(X.shape[0])
        
        try:
            X_scaled = self.scaler.transform(X)
        except ValueError as e:
            self.logger.error(f"Scaler transform failed in EI: {e}. Re-fitting scaler.")
            X_scaled = self.scaler.fit_transform(X)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_pred, y_std = self.gp.predict(X_scaled, return_std=True)
        
        best_f = max(result.metric for result in self.task_history)
        improvement = y_pred - best_f - self.ei_xi
        
        with np.errstate(divide='warn'):
            Z = improvement / y_std
            ei = improvement * norm.cdf(Z) + y_std * norm.pdf(Z)
            ei[y_std == 0.0] = 0.0
        
        return ei
    
    def _upper_confidence_bound(self, X: np.ndarray) -> np.ndarray:
        """Calculate Upper Confidence Bound acquisition function."""
        if self.gp is None or len(self.task_history) == 0:
            self.logger.warning("GP not available for UCB calculation, returning zeros")
            return np.zeros(X.shape[0])
        
        try:
            X_scaled = self.scaler.transform(X)
        except ValueError as e:
            self.logger.error(f"Scaler transform failed in UCB: {e}. Re-fitting scaler.")
            X_scaled = self.scaler.fit_transform(X)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_pred, y_std = self.gp.predict(X_scaled, return_std=True)
        
        ucb = y_pred + self.ucb_kappa * y_std
        return ucb
    
    def _probability_of_improvement(self, X: np.ndarray) -> np.ndarray:
        """Calculate Probability of Improvement acquisition function."""
        if self.gp is None or len(self.task_history) == 0:
            self.logger.warning("GP not available for PI calculation, returning zeros")
            return np.zeros(X.shape[0])
        
        try:
            X_scaled = self.scaler.transform(X)
        except ValueError as e:
            self.logger.error(f"Scaler transform failed in PI: {e}. Re-fitting scaler.")
            X_scaled = self.scaler.fit_transform(X)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_pred, y_std = self.gp.predict(X_scaled, return_std=True)
        
        best_f = max(result.metric for result in self.task_history)
        
        with np.errstate(divide='warn'):
            Z = (y_pred - best_f - self.pi_xi) / y_std
            pi = norm.cdf(Z)
            pi[y_std == 0.0] = 0.0
        
        return pi
    
    def _acquisition_max(self, n_warmup: int = 500, n_iter: int = 10) -> np.ndarray:
        """Find the maximum of the acquisition function using proper optimization."""
        if self.gp is None or len(self.task_history) == 0:
            return None
        
        # Warmup: random sampling
        x_rand = self.random_state.uniform(
            self.bounds[:, 0], self.bounds[:, 1],
            size=(n_warmup, self.bounds.shape[0])
        )
        
        # Calculate acquisition function values based on configured function
        if self.acquisition_function == 'ei':
            acq_rand = self._expected_improvement(x_rand)
        elif self.acquisition_function == 'ucb':
            acq_rand = self._upper_confidence_bound(x_rand)
        elif self.acquisition_function == 'pi':
            acq_rand = self._probability_of_improvement(x_rand)
        else:
            raise ValueError(f"Unknown acquisition function: {self.acquisition_function}")
        
        x_max = x_rand[acq_rand.argmax()]
        max_acq = acq_rand.max()
        
        # Optimization: L-BFGS-B
        x_seeds = self.random_state.uniform(
            self.bounds[:, 0], self.bounds[:, 1],
            size=(n_iter, self.bounds.shape[0])
        )
        
        for x_try in x_seeds:
            try:
                # Define acquisition function for optimization
                if self.acquisition_function == 'ei':
                    acq_func = lambda x: -self._expected_improvement(x.reshape(1, -1))[0]
                elif self.acquisition_function == 'ucb':
                    acq_func = lambda x: -self._upper_confidence_bound(x.reshape(1, -1))[0]
                elif self.acquisition_function == 'pi':
                    acq_func = lambda x: -self._probability_of_improvement(x.reshape(1, -1))[0]
                
                res = minimize(
                    acq_func,
                    x_try,
                    bounds=self.bounds,
                    method="L-BFGS-B"
                )
                
                if res.success and -res.fun >= max_acq:
                    x_max = res.x
                    max_acq = -res.fun
                    
            except Exception as e:
                self.logger.debug(f"Optimization failed: {e}")
                continue
        
        # Clip to bounds
        return np.clip(x_max, self.bounds[:, 0], self.bounds[:, 1])
    
    def _continuous_to_discrete_task(self, continuous_point: np.ndarray) -> str:
        """Convert continuous optimization point to nearest discrete task."""
        # Find the closest task in the discrete space
        best_task = None
        best_distance = float('inf')
        
        for task in self.tasks:
            task_point = np.array([
                task["dimension_values"].get(axis, 0.0)
                for axis in self.experiment_axes
            ])

            
            distance = np.linalg.norm(continuous_point - task_point)
            if distance < best_distance:
                best_distance = distance
                best_task = task
        
        return best_task.get('variant_id') or best_task.get('task_id')

    
    def suggest_next_task(self) -> str:
        """Suggest the next task to try using Bayesian optimization."""
        if len(self.task_history) < self.min_samples_for_gp:
            # Not enough data for GP, use random selection
            self.logger.info("Not enough data for GP, selecting random task")
            return self._select_random_task()
        
        if self.gp is None:
            self.logger.warning("GP model not available, selecting random task")
            return self._select_random_task()
        
        try:
            # Find optimal continuous point
            optimal_point = self._acquisition_max()
            
            if optimal_point is None:
                self.logger.warning("Acquisition optimization failed, selecting random task")
                return self._select_random_task()
            
            # Convert to discrete task
            suggested_task = self._continuous_to_discrete_task(optimal_point)
            
            if suggested_task is None:
                self.logger.warning("Could not map continuous point to discrete task")
                return self._select_random_task()
            
            # Calculate acquisition function value and GP predictions for logging
            if self.acquisition_function == 'ei':
                acq_value = self._expected_improvement(optimal_point.reshape(1, -1))[0]
            elif self.acquisition_function == 'ucb':
                acq_value = self._upper_confidence_bound(optimal_point.reshape(1, -1))[0]
            elif self.acquisition_function == 'pi':
                acq_value = self._probability_of_improvement(optimal_point.reshape(1, -1))[0]
            
            # Get GP predictions for the selected point
            try:
                X_scaled = self.scaler.transform(optimal_point.reshape(1, -1))
                gp_mean, gp_std = self.gp.predict(X_scaled, return_std=True)
                gp_mean = gp_mean[0]
                gp_std = gp_std[0]
            except:
                gp_mean = None
                gp_std = None
            
            # Store BO information for this suggestion
            self._last_bo_info = {
                'acquisition_function': self.acquisition_function,
                'acquisition_value': float(acq_value),
                'optimal_point': optimal_point.tolist(),
                'gp_mean': float(gp_mean) if gp_mean is not None else None,
                'gp_std': float(gp_std) if gp_std is not None else None,
                'exploration_phase': len(self.task_history) < self.min_samples_for_gp * 2,
                'current_best': max([r.metric for r in self.task_history]) if self.task_history else 0,
                'n_candidates_evaluated': 500,  # From acquisition_max warmup
                'gp_hyperparameters': self._get_gp_hyperparameters()
            }
            
            self.logger.info(f"Suggested task: {suggested_task} ({self.acquisition_function.upper()}: {acq_value:.4f}, GP: {gp_mean:.3f}±{gp_std:.3f})")
            return suggested_task
            
        except Exception as e:
            self.error_handler.handle_error(e, "task suggestion")
            self.logger.warning("Error in task suggestion, falling back to random")
            return self._select_random_task()
    
    def _select_random_task(self) -> str:
        """Select a random task from the task space."""
        task = random.choice(self.tasks)
        return task.get('variant_id', task.get('task_id'))

    
    def get_task_history(self) -> List[TaskResult]:
        """Get the task history."""
        return self.task_history.copy()
    
    def _get_gp_hyperparameters(self) -> Optional[Dict[str, Any]]:
        """Get GP hyperparameters for analysis."""
        if self.gp is None:
            return None
        
        try:
            # Extract kernel hyperparameters
            kernel_params = {}
            if hasattr(self.gp.kernel_, 'get_params'):
                kernel_params = self.gp.kernel_.get_params()
            
            # Extract noise level
            noise_level = getattr(self.gp, 'alpha', None)
            if noise_level is not None and hasattr(noise_level, 'item'):
                noise_level = noise_level.item()
            
            return {
                'kernel_params': kernel_params,
                'noise_level': noise_level,
                'log_marginal_likelihood': getattr(self.gp, 'log_marginal_likelihood_value_', None)
            }
        except Exception as e:
            self.logger.warning(f"Could not extract GP hyperparameters: {e}")
            return None


# -------------------------------------------------------------
# Global Bayesian agent interface
# -------------------------------------------------------------
_bayesian_agent = None


def init_bayesian_agent(task_space: Dict[str, Any],
                        experiment_manager=None,
                        config=None):
    """Initialise the global Bayesian agent (overwrite if it already exists)."""
    global _bayesian_agent
    _bayesian_agent = BayesianOptimiser(
        task_space_dict=task_space,
        experiment_manager=experiment_manager,
        config=config
    )
    return _bayesian_agent


def get_bayesian_agent(task_space: Dict[str, Any],
                       config=None,
                       experiment_manager=None):
    """Return the global Bayesian agent instance, creating it if necessary."""
    global _bayesian_agent
    if _bayesian_agent is None:
        _bayesian_agent = BayesianOptimiser(
            task_space_dict=task_space,
            experiment_manager=experiment_manager,
            config=config
        )
    return _bayesian_agent

