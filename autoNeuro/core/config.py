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
    # Core parameters (no defaults)
    modality: str
    offline_mode: bool
    base_dir: str
    
    # Timing parameters (in seconds) (no defaults)
    experiment_duration: float
    burn_in_duration: float
    task_duration: float
    rest_duration: float
    
    # General parameters (no defaults)
    port_number: int
    preprocessor: Any
    target_metric: str
    preprocessing_mode: str  # 'voxel_wise', 'parcellated', 'custom_masks'
    agent_type: str
    agent_threshold: float
    
    # Bayesian optimization parameters (no defaults)
    bayesian_min_samples: int
    
    # Task space parameters (no defaults)
    task_space_directory: str
    task_space: Dict[str, Any]
    
    # Dynamic FC parameters (no defaults)
    use_dynamic_fc: bool
    fc_window_size: int
    fc_step_size: int

    # Metric configuration (no defaults)
    use_advanced_metrics: bool
    min_timepoints: int

    # Timing validation parameters (no defaults)
    timing_tolerance: float
    max_wait_time: float

    # Additional timing control parameters (no defaults)
    max_missing_points: int
    timing_recovery_threshold: float
    skip_advanced_metrics_threshold: float

    # Task space configuration (no defaults)
    task_space_type: str
    
    # Display configuration (no defaults)
    screen_number: int
    
    # fMRI-specific parameters (with defaults)
    tr_in_seconds: Optional[float] = None
    n_dummy_trs: Optional[int] = None
    mask_binary_threshold: Optional[float] = None
    mask_img_name: Optional[str] = None
    auditory_mask_path: Optional[str] = None
    visual_mask_path: Optional[str] = None
    
    # EEG-specific parameters (with defaults)
    eeg_sampling_rate: Optional[float] = None
    eeg_window_size: Optional[float] = None
    eeg_channels: Optional[int] = None
    eeg_channel_slice_rule: Optional[str] = None
    
    # EEG Device Configuration (for real-time streaming) (with defaults)
    eeg_device_ip: Optional[str] = None
    eeg_data_port: Optional[int] = None
    eeg_info_port: Optional[int] = None
    eeg_event_port: Optional[int] = None
    eeg_sdk_batch_size: Optional[int] = None
    eeg_channel_list: Optional[List[int]] = None
    
    # Bayesian optimization parameters (with defaults)
    bayesian_optimization: Optional[Dict[str, Any]] = None
    
    # Task space parameters (with defaults)
    task_space_json_path: Optional[str] = None
    
<<<<<<< HEAD
    # Great (Data point) expectations (with defaults)
=======
    task_space_directory: str = "tasks"
    # Set the default path to the JSON task space
    task_space_json_path: Optional[str] = "tasks/task_space.json"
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
>>>>>>> cf7e82b213e1a0b891bd748d98fea5d7e78dd969
    points_per_task: Optional[int] = None
    points_per_rest: Optional[int] = None
    expected_total_points: Optional[int] = None
    
    # Stimulus presentation timing configuration (with defaults)
    stimulus_timing: Optional[Dict[str, float]] = None
    
    # Experiment axes configuration (with defaults)
    experiment_axes: Optional[List[str]] = None

    def __post_init__(self):
        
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
    def load_from_json(cls, json_path: str) -> 'Config':
        """Load configuration from JSON file."""
        with open(json_path, 'r') as f:
            config_data = json.load(f)
        
        # Create preprocessor based on modality
        if config_data.get('modality', '').lower() == 'fmri':
            config_data['preprocessor'] = FMRIProcessor()
        elif config_data.get('modality', '').lower() == 'eeg':
            config_data['preprocessor'] = EEGProcessor()
        
        return cls(**config_data)
    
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
        return Config.load_from_json(filepath)
    # Default to default_config.json if no filepath provided
    default_config_path = "default_config.json"
    if os.path.exists(default_config_path):
        return Config.load_from_json(default_config_path)
    raise FileNotFoundError("No configuration file found. Please provide default_config.json")
