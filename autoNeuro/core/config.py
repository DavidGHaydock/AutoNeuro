#!/usr/bin/env python3
"""
Configuration module for real‐time processing.
"""

import os
import json
from dataclasses import dataclass
from typing import Optional, Any, Dict, List, Tuple
from processing.processing import FMRIProcessor, EEGProcessor


@dataclass
class Config:
    # Core parameters
    modality: str
    offline_mode: bool
    base_dir: str
    
    # Timing parameters (in seconds)
    experiment_duration: float
    burn_in_duration: float
    task_duration: float
    rest_duration: float
    
    # fMRI-specific parameters
    tr_in_seconds: Optional[float] = None
    n_dummy_trs: Optional[int] = None
    mask_binary_threshold: Optional[float] = None
    mask_img_name: Optional[str] = None
    
    # EEG-specific parameters
    eeg_sampling_rate: Optional[float] = None
    eeg_window_size: Optional[float] = None
    eeg_channels: Optional[int] = None
    eeg_channel_slice_rule: Optional[str] = None
    
    # EEG Device Configuration (for real-time streaming)
    eeg_device_ip: Optional[str] = None
    eeg_data_port: Optional[int] = None
    eeg_info_port: Optional[int] = None
    eeg_event_port: Optional[int] = None
    eeg_sdk_batch_size: Optional[int] = None
    eeg_channel_list: Optional[List[int]] = None
    
    # General parameters
    port_number: int = 18000
    preprocessor: Optional[Any] = None
    target_metric: str = 'mean_bold'
    preprocessing_mode: str = 'parcellated'  # 'voxel_wise', 'parcellated', 'custom_masks'
    agent_type: str = 'binary'
    agent_threshold: float = 0.1
    
    # Bayesian optimization parameters
    bayesian_min_samples: int = 5  # Minimum samples before using GP
    bayesian_optimization: Dict[str, Any] = None  # Bayesian optimization parameters
    
    task_space_directory: str = "tasks"
    # Set the default path to the JSON task space
    task_space_json_path: Optional[str] = "tasks/task_space_3d.json"
    task_space: Optional[Dict[str, Any]] = None
    
    # Dynamic FC parameters
    use_dynamic_fc: bool = False
    fc_window_size: int = 10
    fc_step_size: int = 1

    # Metric configuration
    use_advanced_metrics: bool = False
    min_timepoints: int = 10

    # Timing validation parameters
    timing_tolerance: float = 0.1  # Maximum acceptable timing deviation in seconds
    max_wait_time: float = 5.0    # Maximum time to wait for next data point
    
    # Great (Data point) expectations
    points_per_task: Optional[int] = None
    points_per_rest: Optional[int] = None
    expected_total_points: Optional[int] = None

    # Additional timing control parameters
    max_missing_points: int = 5  # Maximum number of points to interpolate
    timing_recovery_threshold: float = 0.5  # Threshold for timing recovery attempts
    skip_advanced_metrics_threshold: float = 0.2  # When to skip advanced processing

    # Task space configuration
    task_space_type: str = 'json' # perhaps could have others here
    
    # Display configuration
    screen_number: int = 0  # Default screen to present to
    
    # Stimulus presentation timing configuration
    stimulus_timing: Dict[str, float] = None  # Will be set in __post_init__

    def __post_init__(self):
        # Set default stimulus timing if not provided
        if self.stimulus_timing is None:
            self.stimulus_timing = {
                'instruction_duration': 15.0,   # 15s instructions for epilepsy patients
                'stimulus_duration': 2.0,       # 2.0s per word
                'isi_duration': 1.0,            # 1s between words
                'pre_stimulus_buffer': 3.0,     # 3s before first word
                'post_stimulus_buffer': 6.0     # 6s after last word
            }
        
        if self.modality.lower() == 'fmri':
            required = ['tr_in_seconds', 'n_dummy_trs', 'mask_binary_threshold']
            for param in required:
                if getattr(self, param) is None:
                    raise ValueError(f"fMRI requires parameter: {param}")
            self.points_per_task = int(self.task_duration / self.tr_in_seconds)
            self.points_per_rest = int(self.rest_duration / self.tr_in_seconds)
            self.expected_total_points = int(self.experiment_duration / self.tr_in_seconds)
        elif self.modality.lower() == 'eeg':
            required = ['eeg_sampling_rate', 'eeg_window_size', 'eeg_channels']
            for param in required:
                if getattr(self, param) is None:
                    raise ValueError(f"EEG requires parameter: {param}")
            windows_per_second = 1.0 / self.eeg_window_size
            self.points_per_task = int(self.task_duration * windows_per_second)
            self.points_per_rest = int(self.rest_duration * windows_per_second)
            self.expected_total_points = int(self.experiment_duration * windows_per_second)

    def load_task_space(self):
        """Load task space from JSON file."""
        if self.task_space_json_path:
            print(f"Loading task space from JSON: {self.task_space_json_path}")
            with open(self.task_space_json_path, 'r') as f:
                self.task_space = json.load(f)
        else:
            print(f"Error: No task space JSON path specified")
            raise ValueError("Task space JSON path is required")

    @classmethod
    def create_default(cls, load_task_space: bool = True) -> 'Config':
        # ============================================================================
        # CORE EXPERIMENT SETUP
        # ============================================================================
        modality = 'fmri'  # 'fmri' or 'eeg'
        current_file = os.path.abspath(__file__)
        autoNeuro_dir = os.path.dirname(os.path.dirname(current_file))
        project_root = os.path.dirname(autoNeuro_dir)
        task_space_directory = os.path.join(project_root, "tasks")
        base_dir = project_root
        
        # ============================================================================
        # PROCESSOR SETUP
        # ============================================================================
        if modality.lower() == 'fmri':
            proc = FMRIProcessor()
        else:
            proc = EEGProcessor()
        
        # ============================================================================
        # EEG CHANNEL CONFIGURATION
        # ============================================================================
        channel_rule = "1:-4"  # EEG channel selection rule
        
        # ============================================================================
        # CREATE CONFIG INSTANCE
        # ============================================================================
        config = cls(
            # ============================================================================
            # CORE EXPERIMENT PARAMETERS
            # ============================================================================
            modality=modality,
            offline_mode=True,
            base_dir=base_dir,
            
            # ============================================================================
            # TIMING PARAMETERS (in seconds)
            # ============================================================================
            experiment_duration=1200.0,  # Total experiment duration
            burn_in_duration=10.0,      # Initial burn-in period
            task_duration=90.0,         # 1.5 minutes for epilepsy patients
            rest_duration=30.0,         # 30 seconds rest between tasks
            
            # ============================================================================
            # fMRI-SPECIFIC PARAMETERS
            # ============================================================================
            tr_in_seconds=1.0,           # Repetition time (TR) in seconds
            n_dummy_trs=8,               # Number of dummy scans to discard
            mask_binary_threshold=2,     # Threshold for binary mask
            mask_img_name='MNI152_2mm.nii',  # Standard brain template
            
            # ============================================================================
            # EEG-SPECIFIC PARAMETERS
            # ============================================================================
            eeg_sampling_rate=1000.0,    # EEG sampling rate (Hz)
            eeg_window_size=0.1,         # EEG window size (seconds)
            eeg_channels=108,            # Number of EEG channels
            eeg_channel_slice_rule=channel_rule,  # Channel selection rule
            
            # ============================================================================
            # EEG DEVICE CONFIGURATION (for real-time streaming)
            # ============================================================================
            eeg_device_ip='192.168.1.199',  # Change this to your EEG device IP
            eeg_data_port=5599,             # Data streaming port
            eeg_info_port=5597,             # Info request port
            eeg_event_port=5598,            # Event port
            eeg_sdk_batch_size=100,         # Batch size for SDK
            eeg_channel_list=[0, 1, 2],    # Selected channels for analysis
            
            # ============================================================================
            # TIMING VALIDATION PARAMETERS
            # ============================================================================
            timing_tolerance=0.1,          # Maximum acceptable timing deviation (seconds)
            max_wait_time=300.0,           # Maximum time to wait for next data point
            
            # ============================================================================
            # NETWORK PARAMETERS
            # ============================================================================
            port_number=18000,             # Main communication port
            
            # ============================================================================
            # DATA PROCESSING PARAMETERS
            # ============================================================================
            preprocessor=proc,
            target_metric='mean_bold',  # 'mean_bold', 'shannon_entropy', 'von_neumann_entropy', 'permutation_entropy'
            preprocessing_mode='custom_masks',     # 'voxel_wise', 'parcellated', 'custom_masks'
            
            # ============================================================================
            # AGENT PARAMETERS
            # ============================================================================
            agent_type='bayesian',         # 'binary' or 'bayesian'
            agent_threshold=0.1,           # Decision threshold
            
            # ============================================================================
            # BAYESIAN OPTIMIZATION PARAMETERS
            # ============================================================================
            bayesian_min_samples=5,       # More samples before using GP
            
            # ============================================================================
            # BAYESIAN OPTIMIZATION DETAILED PARAMETERS (ANTI-OVERFITTING)
            # ============================================================================
            bayesian_optimization={
                # Kernel configuration - more regularization
                'kernel_type': 'matern',  # 'rbf', 'matern', 'white'
                'kernel_nu': 1.5,         # Lower nu for smoother functions (less overfitting)
                'white_noise': 0.1,       # Add white noise for regularization
                
                # Acquisition function - more exploration
                'acquisition_function': 'ei',  # 'ei', 'ucb', 'pi'
                'ei_xi': 0.1,                # Increased exploration for EI
                'ucb_kappa': 3.0,             # Higher confidence for UCB
                'pi_xi': 0.1,                # Increased exploration for PI
                
                # GP parameters - more regularization
                'gp_alpha': 1e-3,             # Higher noise level to prevent overfitting
                'gp_n_restarts': 50,          # More optimization restarts
                'min_samples_for_gp': 5       # More samples before GP training
            },
            
            # ============================================================================
            # TASK SPACE PARAMETERS
            # ============================================================================
            task_space_directory=task_space_directory,
            task_space_json_path=os.path.join(project_root, "tasks", "task_space_3d.json"),
            
            # ============================================================================
            # DISPLAY PARAMETERS
            # ============================================================================
            screen_number=1  # Screen number for stimulus presentation
        )
        # Load task space if requested
        if load_task_space:
            config.load_task_space()
            # Don't create TaskManager here - it will be created later with proper logging setup
        return config
    
    @staticmethod
    def _validate_project_paths(project_root: str) -> bool:
        """Validate that we have the correct project structure."""

        # Check DiRECtorY?!?!?!?
        
        if not os.path.basename(project_root) == 'AUTOMATIC_NEUROSCIENTIST':
            return False
        
        # Check if autoNeuro exists
        if not os.path.exists(os.path.join(project_root, 'autoNeuro')):
            return False
        
        return True


def load_config_from_file(filepath: Optional[str] = None) -> Config:
    if filepath is not None and os.path.exists(filepath):
        print(f"Loading configuration from {filepath} (not implemented yet).")
    return Config.create_default()
