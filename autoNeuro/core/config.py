"""Config for the updated AutoNeuro seams (mirror). Original pipeline fields retained as defaults."""
from dataclasses import dataclass, field
from typing import Optional, Any, Dict


@dataclass
class Config:
    # --- default fields ---
    modality: str = "fmri"
    offline_mode: bool = True
    base_dir: str = "."
    min_rest_s: float = 5.0
    total_task_blocks: int = 50
    port_number: int = 18000
    task_space_file: str = "tasks/generated_test/task_space_summary.json"
    initial_samples_path: Optional[str] = "tasks/example_initial_sampling.json"
    tr_in_seconds: Optional[float] = 1.0
    n_dummy_seconds: Optional[int] = 8
    poly_order: int = 2
    use_motion_regression: bool = True
    motion_reg_dof: int = 6
    apply_segmentation: bool = True
    target_metric: str = "two_regions_glm_diff"   # two_regions_glm_diff | two_regions_glm_kalman | two_regions_glm_prewhitened | glm_contrast | percent_signal_change | pair_correlation | dysco_entropy | weighted_sum | decoding_accuracy | rsa_dissimilarity | behavioral_accuracy | behavioral_d_prime | behavioral_tap_rate
    initial_kappa_ucb: float = 50.0
    kappa_adaptation_heuristic: str = "inv_log_decay"
    matern_nu: float = 2.0
    len_scale_init: float = 1.0
    len_scale_bounds: tuple = (0.1, 1.0)
    white_noise_weight: float = 0.1

    # --- search strategy ---
    search_strategy: str = "gp_ucb"   # gp_ucb | gp_temporal | gp_fixednoise | deep_mlp | lucb | successive_elimination | safe | portfolio | random | balanced | optuna_tpe | optuna_nsga2
    strategy_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "kappa_schedule": "log",      # log | static | linear
        "kappa0": 50.0,
        "nu": 2.0,
        "fix_amplitude": True,        # intended kernel (avoids the online amplitude-collapse degeneracy)
        "selection_policy": "ucb",              # ucb | ei | thompson | bald | kg
    })

    # --- preprocessing module slot ---
    preprocessing: str = "pipeline"     # pipeline | rigid_realign | mask | smoothing | nuisance_regressors
    preprocessing_kwargs: Dict[str, Any] = field(default_factory=lambda: {})

    # --- new: metric kwargs (P0) ---
    metric_kwargs: Dict[str, Any] = field(default_factory=lambda: {"region_order": "cminusf"})

    # --- new: task space (P0) ---
    task_space_type: str = "discrete"   # discrete | continuous | embedded
    task_space_kwargs: Dict[str, Any] = field(default_factory=dict)

    # --- new: stopping rule  ---
    stopping_rule: str = "none"         # none | stable_argmax | posterior_variance | posterior_argmax
    stopping_kwargs: Dict[str, Any] = field(default_factory=lambda: {"k": 3})

    # --- new: volume source  ---
    volume_source: str = "offline"      # offline | directory_watcher | bids_replay | nitorch | gadgetron
    volume_source_kwargs: Dict[str, Any] = field(default_factory=dict)

    # --- new: task-source adapter  ---
    task_source: str = "generated"      # generated | bids_events | battery | cognitive_atlas
    task_source_kwargs: Dict[str, Any] = field(default_factory=dict)


# global config object (mirror)
config = Config()
