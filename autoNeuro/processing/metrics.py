"""
Core metrics module.
Handles all core metric calculations for the pipeline, including:
- Target metrics for decision making
- Basic analysis functions
- Core distance and threshold calculations
"""

from typing import List
import numpy as np
import time
from scipy.stats import t as t_dist
from scipy.stats import norm

from core.config import config

from utils.error_handling import ErrorHandler
from utils.logging_utils import setup_logging_for_component

class MetricsCalculator:
    """
    MetricsCalculator requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self):
        self.config = config

        self.logger = setup_logging_for_component("MetricsCalculator", add_console_handler=True)
        
        self.error_handler = ErrorHandler(self.logger)
        self.metric_history: List[float] = []
        self.threshold_history: List[float] = []

    def compute_target_metric(self, data, design_matrix, n_blocks) -> float:
        """Compute the primary target metric specified by config.target_metric."""
        
        try:
            
            
            metric_func_name = self.config.target_metric
            
            start_time = time.time()
            
            if metric_func_name == 'two_regions_glm_diff':
                
                metric = self._two_regions_glm_diff(data, design_matrix, n_blocks)
                
            else:
                
                raise ValueError(f"Unknown target_metric: {metric_func_name}")
                
            duration = time.time() - start_time  # ⏱️ END BENCHMARK

            # Store metric in history
            self.metric_history.append(metric)
            
            if self.logger:
                metric_str = ", ".join(f"{m:.4f}" for m in metric)  # for arrays
                self.logger.info(
                    f"📊 Metric '{metric_func_name}' computed in {duration:.3f}s | value={metric_str}"
                )
                
            return metric
        
        except Exception as e:
            self.error_handler.handle_error(e, f"target metric computation ({metric_func_name})")
            raise

# -------------------------------------------------------------
# METRIC FUNCTIONS (Add or change these to add new metrics
# - specify changes in the elif train in "compute_target_metric" above)
# ensure that the output of your metric function is always a single float value
# -------------------------------------------------------------

    def _two_regions_glm_diff(self, data: np.ndarray, design_matrix: np.ndarray, n_blocks: int) -> np.ndarray:
        """
        Compute task-related difference between two regions using a GLM.
    
        Parameters
        ----------
        data : np.ndarray
            Time series of the regions. Shape: (T, 2), where T = number of TRs.
        design_matrix : np.ndarray
            Full GLM design matrix including:
            - X_task (HRF regressors per block, first n_blocks columns)
            - constant, polynomial, motion regressors (remaining columns)
            Shape: (T, n_regressors)
        n_blocks : int
            Number of task blocks that have been presented so far.
    
        Returns
        -------
        metrics : np.ndarray
            Metric per block (z_a - z_b), shape: (n_blocks,)
        """
        try:
            print(data.shape)
            region_a = data[:, 0]
            region_b = data[:, 1]
            
            print(design_matrix.shape)
    
            # Fit GLM for each region
            betas_a, *_ = np.linalg.lstsq(design_matrix, region_a, rcond=None)
            betas_b, *_ = np.linalg.lstsq(design_matrix, region_b, rcond=None)
    
            residuals_a = region_a - design_matrix @ betas_a
            residuals_b = region_b - design_matrix @ betas_b
    
            df_a = len(region_a) - design_matrix.shape[1]
            df_b = len(region_b) - design_matrix.shape[1]
    
            sigma2_a = np.sum(residuals_a**2) / df_a
            sigma2_b = np.sum(residuals_b**2) / df_b
    
            cov_a = sigma2_a * np.linalg.inv(design_matrix.T @ design_matrix)
            cov_b = sigma2_b * np.linalg.inv(design_matrix.T @ design_matrix)
    
            metrics = np.zeros(n_blocks)
    
            for i in range(n_blocks):
                # HRF beta is in the first n_blocks columns
                t_a = betas_a[i] / np.sqrt(cov_a[i, i])
                t_b = betas_b[i] / np.sqrt(cov_b[i, i])
    
                # convert t to z
                z_a = norm.ppf(t_dist.cdf(t_a, df=df_a))
                z_b = norm.ppf(t_dist.cdf(t_b, df=df_b))
    
                metrics[i] = z_a - z_b
    
            return metrics
    
        except Exception as e:
            self.error_handler.handle_error(e, "two-region GLM difference")
            return np.full(n_blocks, np.nan)

    # ----------------------------------------------------
    # Utils
    # ----------------------------------------------------
    
    def get_metric_statistics(self) -> dict:
        """Get statistics about computed metrics."""
        try:
            if not self.metric_history:
                return {}
                
            stats = {
                'mean': np.mean(self.metric_history),
                'std': np.std(self.metric_history),
                'min': np.min(self.metric_history),
                'max': np.max(self.metric_history),
                'count': len(self.metric_history)
            }
            
            if self.threshold_history:
                stats['avg_threshold'] = np.mean(self.threshold_history)
                stats['current_threshold'] = self.threshold_history[-1]
            
            return stats
            
        except Exception as e:
            self.error_handler.handle_error(e, "metric statistics calculation")
            return {} 