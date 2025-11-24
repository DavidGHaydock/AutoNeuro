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
from pathlib import Path
from scipy.stats import t as t_dist
from scipy.stats import norm

from core.data_structures import Block

from utils.error_handling import ErrorHandler


class MetricsCalculator:
    """
    MetricsCalculator requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self, config, logger=None, experiment_manager=None):
        self.config = config
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("MetricsCalculator")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("MetricsCalculator requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        self.metric_history: List[float] = []
        self.threshold_history: List[float] = []

    def compute_target_metric(self, block: Block) -> float:
        """Compute the primary target metric specified by config.target_metric."""
        try:
            data = np.squeeze(np.stack([dp.data for dp in block.data_points]))
            metadata = getattr(block, "metadata", None)
            
            if data is None or data.size == 0: 
                self.logger.error("Cannot compute metric on empty data, returning NaN.")
                return np.nan 
            
            metric_func_name = self.config.target_metric
            
            start_time = time.time()
            
            # Optional: load design matrix if metadata present
            design_matrix = None
            if metadata and "hrf_convolved_design" in metadata:
                try:
                    design_path = Path("tasks", metadata["hrf_convolved_design"])
                        
                    # load the design matrix
                    design_matrix = np.load(design_path)
                    
                    self.logger.debug(f"Loaded design matrix from: {design_path}")
                except Exception as e:
                    self.logger.warning(f"Could not load design matrix: {e}")

            if metric_func_name == 'two_regions_glm_diff':
                metric = self._two_regions_glm_diff(data, design_matrix)
            elif metric_func_name == 'von_neumann_entropy':
                 metric = self.compute_von_neumann_entropy(data)
            else:
                raise ValueError(f"Unknown target_metric: {metric_func_name}")

            duration = time.time() - start_time  # ⏱️ END BENCHMARK

            # Store metric in history
            self.metric_history.append(metric)
    
            if self.logger:
                self.logger.info(
                    f"📊 Metric '{metric_func_name}' computed in {duration:.3f}s | value={metric:.4f}"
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

    def _two_regions_glm_diff(self, data: np.ndarray, design_matrix: np.ndarray | None = None) -> float:
        """
        Compute task-related difference between two regions using a simple GLM.
    
        - Takes the time series from two regions (columns).
        - Computes percent signal change.
        - Regresses their difference against the task HRF regressor (if available).
        Returns the beta weight for the task regressor.
        """
        try:
            
            if np.isnan(data).any():
                if self.logger:
                    self.logger.warning("NaN values detected in BOLD data")
                data = np.nan_to_num(data, nan=0.0)
            
            # make sure we have the 2 parcels
            if data.shape[1] == 2:

                region_a = data[:, 0]
                region_b = data[:, 1]
                
            if design_matrix is None:
                 print('NO DESIGN MATRIX PROVIDED.')
            else:
                 task_regr = design_matrix[:, 0] if design_matrix.ndim == 2 else design_matrix

            # design matrix 
            X = np.column_stack([np.ones_like(task_regr), task_regr])
            # apply linear regression, isolate the first regressor - the stimulus
            
            betas_a, *_ = np.linalg.lstsq(X, region_a, rcond=None)
            residuals_a = region_a - X @ betas_a
            sigma2_a = np.sum(residuals_a**2) / (len(region_a) - X.shape[1])
            cov_a = sigma2_a * np.linalg.inv(X.T @ X)
            t_a = betas_a[1] / np.sqrt(cov_a[1, 1])

            
            betas_b, *_ = np.linalg.lstsq(X, region_b, rcond=None)
            residuals_b = region_b - X @ betas_b
            sigma2_b = np.sum(residuals_b**2) / (len(region_b) - X.shape[1])
            cov_b = sigma2_b * np.linalg.inv(X.T @ X)
            t_b = betas_b[1] / np.sqrt(cov_b[1, 1])
            
            
            df_a = len(region_a) - X.shape[1]
            df_b = len(region_b) - X.shape[1]
            
            # convert each t to z
            z_a = norm.ppf(t_dist.cdf(t_a, df=df_a))
            z_b = norm.ppf(t_dist.cdf(t_b, df=df_b))

            metric = z_a - z_b
            
            return metric
        
        except Exception as e:
            self.error_handler.handle_error(e, "two-region GLM difference")
            return np.nan


    def compute_von_neumann_entropy(self, data: np.ndarray) -> float:
        """
        Compute von Neumann entropy from functional connectivity matrix for fMRI data.
        
        This function computes the von Neumann entropy of the correlation matrix
        between brain regions, which quantifies the complexity of functional connectivity.
        
        Args:
            data: fMRI time series data (time_points × brain_regions)
            
        Returns:
            von Neumann entropy value
        """
        try:
            # Clean data
            if np.isnan(data).any():
                if self.logger:
                    self.logger.warning("NaN values detected in von Neumann entropy calculation")
                data = np.nan_to_num(data, nan=0.0)

            # Ensure data is 2D (time × regions)
            if data.ndim == 1:
                self.logger.warning("Von Neumann entropy expects multi-dimensional data (time × regions)")
                return np.nan

            # Ensure we have enough time points and regions
            if data.shape[0] < 2:
                self.logger.warning("Insufficient time points for FC calculation")
                return np.nan
                
            if data.shape[1] < 2:
                self.logger.warning("Insufficient brain regions for FC calculation")
                return np.nan

            # Check for constant signals (zero variance)
            if np.all(np.std(data, axis=0) == 0):
                self.logger.warning("All brain regions have zero variance")
                return np.nan

            # Compute functional connectivity matrix using correlation
            fc_matrix = self._compute_functional_connectivity(data)
            
            if fc_matrix is None:
                return np.nan

            # Compute von Neumann entropy from FC matrix
            entropy_value = self._compute_von_neumann_entropy_from_matrix(fc_matrix)

            if self.logger:
                self.logger.debug(f"Von Neumann Entropy value: {entropy_value:.3f}")

            return entropy_value

        except np.linalg.LinAlgError as lae:
            self.error_handler.handle_error(lae, "von Neumann entropy computation (LinAlgError)")
            return np.nan
        except Exception as e:
            self.error_handler.handle_error(e, "von Neumann entropy computation")
            raise
        
    # ----------------------------------------------------
    # Helper functions for above metrics
    # ----------------------------------------------------

    def _compute_functional_connectivity(self, data: np.ndarray) -> np.ndarray:
        """
        Compute functional connectivity matrix as a Pearson correlation matrix.
        Args:
            data: timepoints × regions
        Returns:
            fc_matrix: regions × regions correlation matrix
        """
        try:
            # Correlation matrix (regions × regions)
            fc_matrix = np.corrcoef(data, rowvar=False)
            return fc_matrix
        except Exception as e:
            self.error_handler.handle_error(e, "functional connectivity computation")
            return None

    def _compute_von_neumann_entropy_from_matrix(self, matrix: np.ndarray) -> float:
        """
        Compute von Neumann entropy from a symmetric matrix (e.g., correlation matrix).
        Formula: S = -Σ λ_i log(λ_i)
        where λ_i are the eigenvalues normalized to sum to 1.
        """
        try:
            # Ensure symmetric matrix
            matrix = (matrix + matrix.T) / 2.0

            # Compute eigenvalues
            eigvals = np.linalg.eigvalsh(matrix)

            # Make sure they are non-negative and normalize to a probability distribution
            eigvals = np.clip(eigvals, a_min=0, a_max=None)
            if np.sum(eigvals) == 0:
                self.logger.warning("All eigenvalues are zero in entropy computation")
                return np.nan

            eigvals = eigvals / np.sum(eigvals)

            # Compute entropy (ignore zeros to avoid log(0))
            entropy = -np.sum(eigvals * np.log(eigvals + 1e-12))
            return entropy
        except Exception as e:
            self.error_handler.handle_error(e, "von Neumann entropy from matrix")
            return np.nan
        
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