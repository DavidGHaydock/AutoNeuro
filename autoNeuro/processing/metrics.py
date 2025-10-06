"""
Core metrics module.
Handles all core metric calculations for the pipeline, including:
- Target metrics for decision making
- Basic analysis functions
- Core distance and threshold calculations
"""

from typing import Optional, List, Tuple
import numpy as np
from utils.error_handling import ErrorHandler
try:
    from nilearn.connectome import ConnectivityMeasure
    NILEARN_AVAILABLE = True
except ImportError:
    NILEARN_AVAILABLE = False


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

    def compute_target_metric(self, data: np.ndarray) -> float:
        """Compute the primary target metric specified by config.target_metric."""
        try:

            if data is None or data.size == 0: 
                self.logger.error("Cannot compute metric on empty data, returning NaN.")
                return np.nan 
            
            metric = None
            metric_func_name = self.config.target_metric

            if metric_func_name == 'mean_bold':
                metric = self.compute_mean_bold(data)
            elif metric_func_name == 'shannon_entropy':
                metric = self.compute_shannon_entropy(data)
            elif metric_func_name == 'von_neumann_entropy':
                 metric = self.compute_von_neumann_entropy(data)
            elif metric_func_name == 'permutation_entropy':
                 metric = self.compute_permutation_entropy(data)
            else:
                raise ValueError(f"Unknown target_metric: {metric_func_name}")

            # Store metric in history
            self.metric_history.append(metric)

            if self.logger:
                self.logger.debug(f"Computed {metric_func_name}: {metric:.3f}")

            return metric

        except Exception as e:
            self.error_handler.handle_error(e, f"target metric computation ({metric_func_name})")
            raise

    def compute_mean_bold(self, data: np.ndarray) -> float:
        """Compute mean BOLD signal using custom Neurosynth masks."""
        try:
            if np.isnan(data).any():
                if self.logger:
                    self.logger.warning("NaN values detected in BOLD data")
                data = np.nan_to_num(data, nan=0.0)
            
            # Check if we have custom mask data (2 features) or Schaefer data (200 features)
            if data.shape[1] == 2:
                # Custom mask data: [auditory_mean, visual_mean] for each timepoint
                auditory_means = data[:, 0]  # All auditory means across time
                visual_means = data[:, 1]    # All visual means across time
                
                # Calculate mean across time for each region
                audio_mean_value = np.mean(auditory_means)
                vis_mean_value = np.mean(visual_means)
                
                if self.logger:
                    self.logger.debug(f"Custom mask BOLD: auditory_mean={audio_mean_value:.3f}, visual_mean={vis_mean_value:.3f}")
            else:
                # Fallback to Schaefer regions (original behavior)
                auditory_regions = [20, 21, 123, 124]
                visual_regions = [1, 2, 102, 103]
                
                audio_region_data = data[:, auditory_regions]
                audio_mean_value = np.mean(audio_region_data)
                vis_region_data = data[:, visual_regions]
                vis_mean_value = np.mean(vis_region_data)
                
                if self.logger:
                    self.logger.debug(f"Schaefer BOLD: auditory_regions={auditory_regions}, visual_regions={visual_regions}")

            mean_value = (audio_mean_value - vis_mean_value)
            return mean_value
            
        except Exception as e:
            self.error_handler.handle_error(e, "mean BOLD computation")
            raise

    def compute_shannon_entropy(self, data: np.ndarray) -> float:
        """Compute Shannon entropy of the data."""
        try:
            # Clean data
            if np.isnan(data).any():
                if self.logger:
                    self.logger.warning("NaN values detected in Shannon entropy calculation")
                data = np.nan_to_num(data, nan=0.0)

            # Compute histogram
            histogram, _ = np.histogram(data.flatten(), bins=50, density=True)
            histogram = histogram[histogram > 0] # Only use non-zero probabilities
            histogram = histogram / np.sum(histogram)

            # Calculate entropy
            entropy_value = -np.sum(histogram * np.log(histogram))

            if self.logger:
                self.logger.debug(f"Shannon Entropy value: {entropy_value:.3f}")

            return entropy_value

        except Exception as e:
            self.error_handler.handle_error(e, "shannon entropy computation")
            raise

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

    def _compute_functional_connectivity(self, data: np.ndarray) -> Optional[np.ndarray]:
        """
        Compute functional connectivity matrix for fMRI data.
        
        Args:
            data: fMRI time series (time_points × brain_regions)
            
        Returns:
            Functional connectivity matrix (regions × regions)
        """
        try:
            # Use nilearn if available (preferred for fMRI)
            if NILEARN_AVAILABLE:
                return self._compute_fc_with_nilearn(data)
            else:
                # Fallback to scipy/numpy
                return self._compute_fc_with_scipy(data)
                
        except Exception as e:
            self.error_handler.handle_error(e, "functional connectivity computation")
            return None

    def _compute_fc_with_nilearn(self, data: np.ndarray) -> np.ndarray:
        """Compute FC using nilearn (preferred for fMRI)."""
        try:
            # nilearn expects (n_subjects, n_timepoints, n_regions) or (n_timepoints, n_regions)
            # We have (n_timepoints, n_regions), so we need to add a subject dimension
            data_reshaped = data[np.newaxis, :, :]  # Add subject dimension
            
            # Use correlation as the connectivity measure
            connectivity_measure = ConnectivityMeasure(kind='correlation')
            fc_matrix = connectivity_measure.fit_transform([data_reshaped])[0]
            
            if self.logger:
                self.logger.debug(f"Computed FC matrix using nilearn: {fc_matrix.shape}")
                
            return fc_matrix
            
        except Exception as e:
            self.logger.warning(f"nilearn FC computation failed: {e}, falling back to scipy")
            return self._compute_fc_with_scipy(data)

    def _compute_fc_with_scipy(self, data: np.ndarray) -> np.ndarray:
        """Compute FC using scipy/numpy (fallback method)."""
        try:
            # Compute Pearson correlation matrix
            fc_matrix = np.corrcoef(data.T)  # Transpose to get (regions × regions)
            
            # Handle NaN values (can occur with constant signals)
            if np.isnan(fc_matrix).any():
                if self.logger:
                    self.logger.warning("NaN values in correlation matrix, replacing with zeros")
                fc_matrix = np.nan_to_num(fc_matrix, nan=0.0)
                # Ensure diagonal is 1
                np.fill_diagonal(fc_matrix, 1.0)
            
            if self.logger:
                self.logger.debug(f"Computed FC matrix using scipy: {fc_matrix.shape}")
                
            return fc_matrix
            
        except Exception as e:
            self.error_handler.handle_error(e, "scipy FC computation")
            return None

    def _compute_von_neumann_entropy_from_matrix(self, matrix: np.ndarray) -> float:
        """
        Compute von Neumann entropy from a connectivity matrix.
        
        Args:
            matrix: Connectivity matrix (should be symmetric, positive semi-definite)
            
        Returns:
            von Neumann entropy value
        """
        try:
            # Ensure matrix is symmetric and positive semi-definite
            matrix = (matrix + matrix.T) / 2  # Make symmetric
            
            # Compute eigenvalues
            eigenvalues = np.linalg.eigvalsh(matrix)
            
            # Filter out negative and near-zero eigenvalues
            eigenvalues = eigenvalues[eigenvalues > 1e-8]
            
            if eigenvalues.size == 0:
                self.logger.warning("No positive eigenvalues found for von Neumann entropy")
                return 0.0
            
            # Normalize eigenvalues to sum to 1 (make them probabilities)
            eigenvalues = eigenvalues / np.sum(eigenvalues)
            
            # Compute von Neumann entropy: -sum(p_i * log(p_i))
            entropy_value = -np.sum(eigenvalues * np.log(eigenvalues))
            
            return entropy_value
            
        except Exception as e:
            self.error_handler.handle_error(e, "von Neumann entropy from matrix")
            return np.nan

    def compute_von_neumann_entropy_with_fc(self, data: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        """
        Compute von Neumann entropy and return both the entropy value and FC matrix.
        
        This is useful when you want to save the FC matrix for later analysis.
        
        Args:
            data: fMRI time series data (time_points × brain_regions)
            
        Returns:
            Tuple of (entropy_value, fc_matrix)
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
                return np.nan, None

            # Ensure we have enough time points and regions
            if data.shape[0] < 2:
                self.logger.warning("Insufficient time points for FC calculation")
                return np.nan, None
                
            if data.shape[1] < 2:
                self.logger.warning("Insufficient brain regions for FC calculation")
                return np.nan, None

            # Check for constant signals (zero variance)
            if np.all(np.std(data, axis=0) == 0):
                self.logger.warning("All brain regions have zero variance")
                return np.nan, None

            # Compute functional connectivity matrix
            fc_matrix = self._compute_functional_connectivity(data)
            
            if fc_matrix is None:
                return np.nan, None

            # Compute von Neumann entropy from FC matrix
            entropy_value = self._compute_von_neumann_entropy_from_matrix(fc_matrix)

            if self.logger:
                self.logger.debug(f"Von Neumann Entropy value: {entropy_value:.3f}, FC matrix shape: {fc_matrix.shape}")

            return entropy_value, fc_matrix

        except Exception as e:
            self.error_handler.handle_error(e, "von Neumann entropy with FC computation")
            return np.nan, None

    def compute_permutation_entropy(self, data: np.ndarray, m: int = 3, delay: int = 1) -> float:
        """Compute permutation entropy of the data."""
        try:
             if np.isnan(data).any():
                 if self.logger:
                     self.logger.warning("NaN values detected in permutation entropy calculation")
                 data = np.nan_to_num(data, nan=0.0)

             if data.ndim > 1:
                 self.logger.warning("Permutation entropy expects 1D data, flattening.")
                 data = data.flatten()

             n = len(data)
             if n < m * delay:
                 self.logger.warning(f"Data length ({n}) too short for m={m}, delay={delay}")
                 return np.nan

             permutations = []
             for i in range(n - (m - 1) * delay):
                 subsequence = data[i : i + (m - 1) * delay + 1 : delay]
                 order = tuple(np.argsort(subsequence))
                 permutations.append(order)
             unique_perms, counts = np.unique(permutations, axis=0, return_counts=True)
             probabilities = counts / len(permutations)

             entropy_value = -np.sum(probabilities * np.log2(probabilities)) # Often uses log base 2

             if self.logger:
                 self.logger.debug(f"Permutation Entropy value (m={m}, delay={delay}): {entropy_value:.3f}")

             return entropy_value

        except Exception as e:
             self.error_handler.handle_error(e, "permutation entropy computation")
             raise

    def compute_euclidean_distance(self, coord1: np.ndarray, coord2: np.ndarray) -> float:
        """Core distance calculation."""
        try:
            distance = np.sqrt(np.sum((coord1-coord2)**2))
            
            if self.logger:
                self.logger.debug(f"Euclidean distance: {distance:.3f}")
            
            return distance
            
        except Exception as e:
            self.error_handler.handle_error(e, "distance computation")
            raise
    
    def calculate_change_threshold(self, coordinates: np.ndarray, 
                                 space_limits: tuple = (-1, 1), 
                                 method: str = 'percentile') -> float:
        """Calculate threshold for significant changes."""
        try:
            distances = np.sqrt(np.sum(np.diff(coordinates, axis=0)**2, axis=1))
            space_range = space_limits[1] - space_limits[0]
            
            threshold = None
            if method == 'percentile':
                threshold = np.percentile(np.abs(distances), 90)
            elif method == 'range_fraction':
                threshold = space_range * 0.1
            elif method == 'standard_deviation':
                threshold = np.std(np.abs(distances)) * 2
            else:
                raise ValueError(f"Invalid threshold method: {method}")

            self.threshold_history.append(threshold)
            
            if self.logger:
                self.logger.debug(f"Change threshold ({method}): {threshold:.3f}")
            
            return threshold
            
        except Exception as e:
            self.error_handler.handle_error(e, "threshold calculation")
            raise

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