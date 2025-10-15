#!/usr/bin/env python3
"""
Configuration file for real-time processing.

This single Python module replaces both config.py and config.json.
Users can modify any parameter directly here — no need to edit JSON.

If you want to define new metrics, pre-processing modes, or acquisition
options, just add them as variables below.
"""

import os
from dataclasses import dataclass
from typing import Optional, Any, Dict, List
from processing.processing import FMRIProcessor, EEGProcessor

# ============================================================
# CORE EXPERIMENT PARAMETERS
# ============================================================

modality = "fmri"                       # "fmri" or "eeg"
offline_mode = True
base_dir = "."

# Timing (seconds)
experiment_duration = 1200.0
burn_in_duration = 10.0
task_duration = 90.0
rest_duration = 30.0

# Networking / acquisition
port_number = 18000

# ============================================================
# PREPROCESSING & METRICS
# ============================================================

preprocessor = FMRIProcessor() if modality == "fmri" else EEGProcessor()
target_metric = "mean_bold"
preprocessing_mode = "custom_masks"     # 'voxel_wise', 'parcellated', 'custom_masks'

# Agent configuration
agent_type = "bayesian"
agent_threshold = 0.1
bayesian_min_samples = 5
bayesian_optimization = { # see 
    "kernel_type": "matern",
    "kernel_nu": 1.5,
    "white_noise": 0.1,
    "acquisition_function": "ei",
    "ei_xi": 0.1,
    "ucb_kappa": 3.0,
    "pi_xi": 0.1,
    "gp_alpha": 0.001,
    "gp_n_restarts": 50,
    "min_samples_for_gp": 5
}

# ============================================================
# fMRI-SPECIFIC SETTINGS
# ============================================================

tr_in_seconds = 1.0
n_dummy_trs = 8

auditory_mask_path = "Data/mask/custom/speechPerception_ROI01.nii"
visual_mask_path = "Data/mask/custom/visualWords_ROI.nii"

# ============================================================
# EEG-SPECIFIC SETTINGS
# ============================================================

eeg_sampling_rate = 1000.0
eeg_window_size = 0.1
eeg_channels = 108
eeg_channel_slice_rule = "1:-4"
eeg_device_ip = "192.168.1.199"
eeg_data_port = 5599
eeg_info_port = 5597
eeg_event_port = 5598
eeg_sdk_batch_size = 100
eeg_channel_list = [0, 1, 2]

# ============================================================
# DYNAMIC FC / ADVANCED METRICS
# ============================================================

use_dynamic_fc = False
fc_window_size = 10
fc_step_size = 1
use_advanced_metrics = False
min_timepoints = 10

# ============================================================
# TIMING & TOLERANCES
# ============================================================

timing_tolerance = 0.1
max_wait_time = 300.0
max_missing_points = 5
timing_recovery_threshold = 0.5
skip_advanced_metrics_threshold = 0.2

# ============================================================
# TASK SPACE
# ============================================================

task_space_directory = "tasks/example_task_space"
task_space_file = "tasks/task_space.json"
task_space = {} # initialisation. Is loaded later

# ============================================================
# DISPLAY & STIMULUS
# ============================================================

screen_number = 1
stimulus_timing = {
    "instruction_duration": 15.0,
    "stimulus_duration": 2.0,
    "isi_duration": 1.0,
    "pre_stimulus_buffer": 3.0,
    "post_stimulus_buffer": 6.0
}

experiment_axes = ["cognitive_load", "modality_weight", "emotional_intensity"]

# ============================================================
# CONFIG CLASS — BUILD OBJECT FOR PIPELINE USE
# ============================================================

@dataclass
class Config:
    modality: str
    offline_mode: bool
    base_dir: str
    experiment_duration: float
    burn_in_duration: float
    task_duration: float
    rest_duration: float
    port_number: int
    preprocessor: Any
    target_metric: str
    preprocessing_mode: str
    agent_type: str
    agent_threshold: float
    bayesian_min_samples: int
    bayesian_optimization: Dict[str, Any]
    task_space_directory: str
    task_space_file: str
    task_space: Dict[str, Any]
    use_dynamic_fc: bool
    fc_window_size: int
    fc_step_size: int
    use_advanced_metrics: bool
    min_timepoints: int
    timing_tolerance: float
    max_wait_time: float
    max_missing_points: int
    timing_recovery_threshold: float
    skip_advanced_metrics_threshold: float
    screen_number: int
    tr_in_seconds: Optional[float] = None
    n_dummy_trs: Optional[int] = None
    auditory_mask_path: Optional[str] = None
    visual_mask_path: Optional[str] = None
    eeg_sampling_rate: Optional[float] = None
    eeg_window_size: Optional[float] = None
    eeg_channels: Optional[int] = None
    eeg_channel_slice_rule: Optional[str] = None
    eeg_device_ip: Optional[str] = None
    eeg_data_port: Optional[int] = None
    eeg_info_port: Optional[int] = None
    eeg_event_port: Optional[int] = None
    eeg_sdk_batch_size: Optional[int] = None
    eeg_channel_list: Optional[List[int]] = None
    stimulus_timing: Optional[Dict[str, float]] = None
    experiment_axes: Optional[List[str]] = None

    def __post_init__(self):
        if self.modality.lower() == "fmri":
            required = ['tr_in_seconds', 'n_dummy_trs']
        else:
            required = ['eeg_sampling_rate', 'eeg_window_size', 'eeg_channels']
        for param in required:
            if getattr(self, param) is None:
                raise ValueError(f"{self.modality} requires parameter: {param}")

    def load_task_space(self) -> None:
        """
        Load the task space definition from JSON.
    
        - Uses `self.task_space_file` directly (no assumptions about its relation to `task_space_directory`).
        - Validates existence and structure of the JSON.
        - Populates `self.task_space` with the parsed dictionary.
        """
        json_path = self.task_space_file
    
        if not os.path.exists(json_path):
            raise FileNotFoundError(
                f"Task space JSON not found at: {json_path}\n"
                f"Check that `task_space_file` is set correctly in your config."
            )
    
        import json as _json
        with open(json_path, "r") as f:
            self.task_space = _json.load(f)
    
        # Optional sanity check to catch malformed task space files early
        if "dimensions" not in self.task_space or "tasks" not in self.task_space:
            raise ValueError(
                f"Invalid task space JSON format in {json_path}.\n"
                f"Expected top-level keys: 'dimensions' and 'tasks'."
            )
    
        # Optional but nice for user feedback
        print(
            f"Task space loaded from {json_path} "
            f"with {len(self.task_space['tasks'])} tasks "
            f"and {len(self.task_space['dimensions'])} dimensions."
        )



def _warn_missing_required(values: dict):
    missing = []
    for name, field in Config.__dataclass_fields__.items():
        if field.default is field.default_factory is None and name not in values:
            missing.append(name)
    if missing:
        # replace with your logger if you prefer
        print(f"[config] Missing required fields (using defaults/None may error): {missing}")

def load_config() -> Config:
    valid_fields = set(Config.__dataclass_fields__.keys())
    values = {k: v for k, v in globals().items() if k in valid_fields}
    if values.get("preprocessor") is None:
        mod = str(values.get("modality", "fmri")).lower()
        values["preprocessor"] = FMRIProcessor() if mod == "fmri" else EEGProcessor()
    _warn_missing_required(values)
    return Config(**values)



