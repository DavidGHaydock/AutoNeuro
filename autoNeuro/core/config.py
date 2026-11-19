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
    modality: str = "fmri"
    offline_mode: bool = False
    base_dir: str = "."
    
    min_rest_s: float = 5.0  # minimum rest block duration between tasks
    total_task_blocks: int = 40  # how many blocks of task to run total

    # Input port to receive volumes
    port_number: int = 18000

    # Task space
    task_space_directory: str = "tasks/generated_test"
    task_space_file: str = "tasks/generated_test/task_space_summary.json"
    initial_samples_path: Optional[str] = "tasks/example_initial_sampling.json"
    freesurfer_path: str = "/Applications/freesurfer"

    # Timing & tolerances
    timing_tolerance: float = 0.1

    # Display & stimulus
    screen_number: int = 0
    keypress_code: int = 54 # keyboard number 6 → right index finger button box
    
    # fMRI-specific
    tr_in_seconds: Optional[float] = 1
    n_dummy_seconds: Optional[int] = 8
    image_dimensions: tuple = (106, 106, 48)
    epi_spacing = [2, 2, 2]

    if offline_mode:
        # WARNING - THIS IS ASSUMING
        direction = [[-1.,0.,0.],[0.,-1.,0.],[0.,0.,1.]] # for offline data that is correctly oriented (comes from the niftis)
    else:
        direction = [[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]] # USE THIS IN REAL TIME

    slice_reindex = [31,11,39,19,47,27,7,35,15,43,23,3,30,10,38,18,46,26,6,34,14,42,22,2,29,9,37,17,45,25,5,33,13,41,21,1,28,8,36,16,44,24,4,32,12,40,20,0]
    handoff_timeout_after_confirm: float = 30.0 # initial volume handoff timing
    
    max_wait_time: float = 300.0  # acquisition pipe timeout (seconds)
    
    # Logging
    verbosity: str = "info"  # options: debug, info, warning, error, critical
    
    # Preprocessing & metrics
    target_metric: str = "two_regions_glm_diff"
    poly_order: int = 2
    use_motion_regression: bool = True
    motion_reg_dof: int = 6 # 6 or 12 - number of motion parameters to use for regression - 6 for rigid, 12 for full. 6 needed if doing rigid transform to first volume, 12 for if doing registration to different space
    apply_segmentation: bool = True
    n_threads_seg: int = 5

    agent_threshold: float = 0.1  # only used if using random selector
    len_scale_init = 1
    len_scale_bounds = 'fixed'#(0.1, 1)
    initial_kappa_ucb = 50.0
    kappa_adaptation_heuristic = 'inv_log_decay'#'static' #'linear_decay' 'inv_log_decay'
    matern_nu = 1.5
    white_noise_weight: float = 0.1 
    
    # These are populated dynamically in __post_init__
    n_burn_in_tasks: int = field(init=False)
    bayesian_optimisation: Dict[str, Any] = field(init=False)
    
    def __post_init__(self):
        """Initialise derived parameters after core fields are set."""
        # --- Determine burn-in tasks ---
        try:
            if self.initial_samples_path is not None:
                with open(self.initial_samples_path, "r") as f:
                    samples = json.load(f).get("tasks", [])
                self.n_burn_in_tasks = len(samples)
            else:
                self.n_burn_in_tasks = 2
        except FileNotFoundError:
            print(f"⚠️  Initial samples file not found at {self.initial_samples_path}. Using 5 burn-in tasks.")
            self.n_burn_in_tasks = 2

        # --- Define Bayesian optimisation settings ---
        self.bayesian_optimisation = {
            "kernel_type": "matern",      
            "kernel_nu": 1.5,             
            "kernel_length_scale_bounds": [0.1, 1],
            "white_noise": 0.0,           
            "acquisition_function": "ucb", # Expected Improvement works well once GP has some data
            "ei_xi": 0.05,                # slightly exploratory EI (will decay; see schedule below)
            "ucb_kappa": 2.5,             # used only if you switch to UCB
            "pi_xi": 0.05,                # not used unless you try PI
            "gp_alpha": 0.02,             # assume noisy metric (fMRI); more stable fits
            "gp_n_restarts": 15,          # a good balance
            "min_samples_for_gp": self.n_burn_in_tasks,  # keep as you have it
        }
        
        
    def validate(self):
        """Quick validation for required fields."""
        if self.tr_in_seconds is None or self.n_dummy_seconds is None:
            raise ValueError("FMRI config requires tr_in_seconds and n_dummy_seconds.")
        # Add more checks if needed


# Instantiate a global config object below
config = Config()
config.validate()
