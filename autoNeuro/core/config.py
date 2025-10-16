# config.py -- all experiment/user-editable configuration in one place
# To add a new variable, just add it as a field in the Config dataclass below.
# To override a default, set it in the constructor at the bottom.
# Pass the `config` object everywhere in your pipeline.

from dataclasses import dataclass, field
from typing import Optional, Any, Dict, List

@dataclass
class Config:
    # Core experiment parameters
    offline_mode: bool = True
    base_dir: str = "."
    experiment_duration: float = 1200.0
    burn_in_duration: float = 10.0
    task_duration: float = 90.0
    rest_duration: float = 30.0
    
    # input port to receive volumes
    port_number: int = 18000

    # Preprocessing & metrics
    target_metric: str = "mean_bold"
    preprocessing_mode: str = "custom_masks"  # 'voxel_wise', 'parcellated', 'custom_masks'
    agent_type: str = "bayesian"
    agent_threshold: float = 0.1
    bayesian_min_samples: int = 5
    bayesian_optimization: Dict[str, Any] = field(default_factory=lambda: {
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
    })

    # Task space
    task_space_directory: str = "tasks/example_task_space"
    task_space_file: str = "tasks/task_space.json"
    task_space: Dict[str, Any] = field(default_factory=dict)

    # Timing & tolerances
    timing_tolerance: float = 0.1

    # Display & stimulus
    screen_number: int = 1
    stimulus_timing: Dict[str, float] = field(default_factory=lambda: {
        "instruction_duration": 15.0,
        "stimulus_duration": 2.0,
        "isi_duration": 1.0,
        "pre_stimulus_buffer": 3.0,
        "post_stimulus_buffer": 6.0
    })
    experiment_axes: List[str] = field(default_factory=lambda: [
        "cognitive_load",
        "modality_weight",
        "emotional_intensity"
    ])

    # fMRI-specific (set these if using fMRI)
    tr_in_seconds: Optional[float] = 1.0
    n_dummy_trs: Optional[int] = 8
    image_dimensions = (64, 64, 32)
    
    auditory_mask_path: Optional[str] = "Data/mask/custom/speechPerception_ROI01.nii"
    visual_mask_path: Optional[str] = "Data/mask/custom/visualWords_ROI.nii"
    
    
    # how long the acquisiton pipe will wait for the initial volume before it times out
    max_wait_time: float = 300.0

    def validate(self):
        """Quick validation for required fields."""
        if self.modality.lower() == "fmri":
            if self.tr_in_seconds is None or self.n_dummy_trs is None:
                raise ValueError("FMRI config requires tr_in_seconds and n_dummy_trs")
        elif self.modality.lower() == "eeg":
            if (
                self.eeg_sampling_rate is None
                or self.eeg_window_size is None
                or self.eeg_channels is None
            ):
                raise ValueError("EEG config requires eeg_sampling_rate, eeg_window_size, eeg_channels")
        # Add more checks as needed

# Instantiate a global config object below.
# Users can edit the values here or add new fields above as needed.

config = Config()
config.validate()

# Usage: import config from this module and pass it to all classes/functions that need it.
# Example:
# from core import config
# my_manager = BlockManager(config)