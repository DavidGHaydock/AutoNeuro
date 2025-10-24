# config.py -- all experiment/user-editable configuration in one place
# To add a new variable, just add it as a field in the Config dataclass below.
# To override a default, set it in the constructor at the bottom.
# Pass the `config` object everywhere in your pipeline.

from dataclasses import dataclass, field
from typing import Optional, Any, Dict
import json

@dataclass
class Config:
    # Core experiment parameters
    modality='fmri'
    offline_mode: bool = True
    base_dir: str = "."
    min_rest_s: float = 5.0 # minimum rest block duration between tasks
    total_task_blocks: int = 50 # how many blocks of task to run total
    instructions_duration: float = 8.0 # how long in seconds participant gets to read the task at the start of a block
    
    # input port to receive volumes
    port_number: int = 18000

    # Preprocessing & metrics
    target_metric: str = "two_regions_glm_diff"
    agent_type: str = "bayesian"
    agent_threshold: float = 0.1
    bayesian_min_samples: int = 5
    bayesian_optimisation: Dict[str, Any] = field(default_factory=lambda: {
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
    task_space_directory: str = "tasks/generated_test"
    task_space_file: str = "tasks/generated_test/task_space_summary.json"
    
    initial_samples_path: Optional[dict] = "tasks/example_initial_sampling.json" # or None for pseudo-random - set this to a path to a json file if you want to give a list of specific places to sample before training the model for task selection
    
    # this will grab the number of burn in tasks you have in your set of samples if you define it
    if not initial_samples_path == None:
        with open(initial_samples_path, "r") as f:
            samples = json.load(f)["tasks"]
            n_burn_in_tasks = len(samples)
    else:
        n_burn_in_tasks: int = 5 # set the number of pseudo-randomly selected tasks here if you don't want to supply your own initial samples of the space
    
    # Timing & tolerances
    timing_tolerance: float = 0.1

    # Display & stimulus
    screen_number: int = 0
    keypress_code: int = 54 # keycode for keyoboard number 6, which maps to right index finger for button box

    # fMRI-specific (set these if using fMRI)
    tr_in_seconds: Optional[float] = 1.0
    n_dummy_seconds: Optional[int] = 8
    image_dimensions = (64, 64, 32)
    
    # how long the acquisiton pipe will wait for the initial volume before it times out
    max_wait_time: float = 300.0
    
    # how much information you want printed to the terminal
    # all logs are always saved in the results folder
    verbosity: str = "info"  # options: "debug", "info", "warning", "error", "critical"


    def validate(self):
        """Quick validation for required fields."""
        if self.tr_in_seconds is None or self.n_dummy_seconds is None:
            raise ValueError("FMRI config requires tr_in_seconds and n_dummy_trs")
        # TODO add more checks

# Instantiate a global config object below.
# Users can edit the values here or add new fields above as needed.

config = Config()
config.validate()
