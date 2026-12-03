# config.py -- all experiment/user-editable configuration in one place
# To add a new variable, just add it as a field in the Config dataclass below.
# To override a default, set it in the constructor at the bottom.
# Pass the `config` object everywhere in your pipeline.

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any, Dict, List
import json

import yaml

from agent.agent import Agent, make_agent
from core.experiment import DiscreteSpace


@dataclass
class Config:
    # Core experiment parameters
    modality: str = "fmri"
    offline_mode: bool = True
    acquisition_source: str = "offline"
    simulated_effects: Dict[str, Any] = field(default_factory=lambda: {
        "high_opac_checker": (0.03, 0.0), "low_opac_checker": (0.015, 0.0), "rest": (0.0, 0.0),
        "slow_tap": (0.0, 0.015), "fast_tap": (0.0, 0.03)})
    simulated_noise_fraction: float = 0.01
    base_dir: str = "."
    
    min_rest_s: float = 5.0  # minimum rest block duration between tasks
    total_task_blocks: int = 50  # how many blocks of task to run total

    # Input port to receive volumes
    port_number: int = 18000

    # Task space
    task_library_dir: str = "tasks"
    run_config_path: Optional[str] = None
    space_file: str = "spaces/default_1d.yaml"
    offline_data_dir: str = "Data/testData"
    mask_file: Optional[str] = "visual_motor_parcellation.nii.gz"
    synthseg: bool = False  # optional SynthSeg GM/WM/CSF segmentation of the first EPI volume
    reference_image: Optional[str] = None
    voxel_size_mm: float = 4.0
    simulated_participant: Optional[dict] = None
    initial_samples_path: Optional[str] = "tasks/example_initial_sampling.json"

    # Timing & tolerances
    timing_tolerance: float = 0.1

    # Display & stimulus
    screen_number: int = 1
    keypress_code: int = 54 # keyboard number 6 → right index finger button box
    
    # fMRI-specific
    tr_in_seconds: Optional[float] = 1
    n_dummy_seconds: Optional[int] = 8
    image_dimensions: tuple = (106, 106, 48)
    epi_spacing = [2, 2, 2]
    direction = [[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]]
    slice_reindex = [31,11,39,19,47,27,7,35,15,43,23,3,30,10,38,18,46,26,6,34,14,42,22,2,29,9,37,17,45,25,5,33,13,41,21,1,28,8,36,16,44,24,4,32,12,40,20,0]
    handoff_timeout_after_confirm: float = 30.0 # initial volume handoff timing
    
    max_wait_time: float = 300.0  # acquisition pipe timeout (seconds)
    
    # Logging
    verbosity: str = "info"  # options: debug, info, warning, error, critical
    
    # Preprocessing & metrics
    target_metric: str = "two_regions_glm_diff"
    metric_params: Dict[str, Any] = field(default_factory=dict)
    logged_metrics: List[str] = field(default_factory=list)
    standardize_block_regressor: bool = True
    motion_threshold_mm: Optional[float] = None
    motion_action: str = "drop"
    motion_measure: str = "fd_max"
    warm_start_folder: Optional[str] = None
    warm_start_noise_scale: float = 2.0
    simulated_motion_mm: float = 0.0
    simulated_motion_every: int = 3
    poly_order: int = 2
    use_motion_regression: bool = True
    motion_reg_dof: int = 6 # 6 or 12 - number of motion parameters to use for regression - 6 for rigid, 12 for full. 6 needed if doing rigid transform to first volume, 12 for if doing registration to different space
    
    agent_threshold: float = 0.1  # only used if using random selector
    len_scale_init = 1
    len_scale_bounds = (0.1, 1)
    initial_kappa_ucb = 50.0
    kappa_adaptation_heuristic = 'inv_log_decay'
    matern_nu = 2.0
    white_noise_weight: float = 0.1 

    agent_name: str = "gp"
    agent_params_override: Optional[Dict[str, Any]] = None
    burn_in_tasks: Optional[List[str]] = None
    stimulus_duration: Optional[float] = None
    isi: Optional[float] = None
    instructions_duration: Optional[float] = None

    @property
    def agent_params(self) -> dict:
        """Constructor parameters for the chosen agent, mapped from the legacy GP fields."""
        if self.agent_params_override is not None:
            return dict(self.agent_params_override)
        if self.agent_name == "gp":
            return dict(
                acquisition="ucb",
                kappa0=float(self.initial_kappa_ucb),
                kappa_heuristic=self.kappa_adaptation_heuristic,
                len_scale_init=float(self.len_scale_init),
                len_scale_bounds=tuple(self.len_scale_bounds),
                matern_nu=float(self.matern_nu),
                white_noise=float(self.white_noise_weight),
            )
        return {}
    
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
        if self.acquisition_source not in ("offline", "simulated", "online"):
            raise ValueError(f"acquisition_source must be offline, simulated or online, not {self.acquisition_source!r}")
        self.offline_mode = self.acquisition_source != "online"

    def apply_run_config(self, path) -> None:
        """Overlay a run config file (core/run_config.py) on this object."""
        rc = RunConfig.from_file(path)
        self.run_config_path = str(Path(path).resolve())
        self.space_file = str(rc.space_path())
        self.agent_name = rc.agent.name
        self.agent_params_override = dict(rc.agent.params)
        self.target_metric = rc.metric.name
        self.metric_params = dict(rc.metric.params)
        run = rc.run or {}
        if "total_task_blocks" in run:
            self.total_task_blocks = int(run["total_task_blocks"])
        if "burn_in" in run:
            self.burn_in_tasks = list(run["burn_in"])
            self.n_burn_in_tasks = len(self.burn_in_tasks)
        if "logged_metrics" in run:
            self.logged_metrics = list(run["logged_metrics"])
        for key in ("stimulus_duration", "isi", "instructions_duration"):
            if key in run:
                setattr(self, key, None if run[key] is None else float(run[key]))
        for key in ("motion_threshold_mm", "motion_action", "motion_measure", "warm_start_folder", "warm_start_noise_scale"):
            if key in run:
                setattr(self, key, run[key])
        if "block_regressor" in run:
            if run["block_regressor"] not in ("standardised", "standardized", "level"):
                raise ValueError("run.block_regressor must be 'standardised' or 'level'")
            self.standardize_block_regressor = run["block_regressor"] != "level"
        mod = rc.modality or {}
        for key in ("tr_in_seconds", "n_dummy_seconds", "acquisition_source", "task_library_dir",
                    "simulated_noise_fraction", "offline_data_dir", "port_number", "reference_image",
                    "simulated_motion_mm", "simulated_motion_every", "voxel_size_mm", "simulated_participant"):
            if key in mod:
                setattr(self, key, mod[key])
        if "simulated_effects" in mod:
            self.simulated_effects = {k: tuple(v) for k, v in mod["simulated_effects"].items()}
        if "mask" in mod:
            self.mask_file = "none" if mod["mask"] in (None, "", "none", "None") else mod["mask"]
        if "synthseg" in mod:
            self.synthseg = bool(mod["synthseg"])
        pres = rc.presentation or {}
        for key in ("screen_number", "keypress_code"):
            if key in pres:
                setattr(self, key, pres[key])
        self.validate()


@dataclass
class ComponentSpec:
    name: str
    params: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, raw, what: str) -> "ComponentSpec":
        if isinstance(raw, str):
            return cls(raw, {})
        if isinstance(raw, dict) and "name" in raw:
            return cls(str(raw["name"]), dict(raw.get("params", {})))
        raise ValueError(f"{what} must be a name or {{name, params}}; got {raw!r}")


@dataclass
class RunConfig:
    space: str
    agent: ComponentSpec
    metric: ComponentSpec
    run: dict = field(default_factory=dict)
    modality: dict = field(default_factory=dict)
    presentation: dict = field(default_factory=dict)
    source: Path | None = None

    @classmethod
    def from_dict(cls, d: dict, source: Path | None = None) -> "RunConfig":
        missing = [k for k in ("space", "agent", "metric") if k not in d]
        if missing:
            raise ValueError(f"run config missing {missing}")
        agent = ComponentSpec.parse(d["agent"], "agent")
        if isinstance(agent.params.get("len_scale_bounds"), (list, tuple)):
            agent.params["len_scale_bounds"] = tuple(agent.params["len_scale_bounds"])
        return cls(
            space=str(d["space"]),
            agent=agent,
            metric=ComponentSpec.parse(d["metric"], "metric"),
            run=dict(d.get("run", {})),
            modality=dict(d.get("modality", {})),
            presentation=dict(d.get("presentation", {})),
            source=Path(source) if source else None,
        )

    @classmethod
    def from_file(cls, path) -> "RunConfig":
        path = Path(path)
        text = path.read_text()
        if path.suffix in (".yaml", ".yml"):
            d = yaml.safe_load(text)
        elif path.suffix == ".json":
            d = json.loads(text)
        else:
            raise ValueError(f"run config must be .yaml/.yml or .json, not '{path.suffix}'")
        return cls.from_dict(d, source=path)

    def space_path(self) -> Path:
        p = Path(self.space)
        if p.is_absolute() or self.source is None:
            return p
        return (self.source.parent / p).resolve()


def load_space(cfg: RunConfig) -> DiscreteSpace:
    return DiscreteSpace.from_file(cfg.space_path())


def build_agent(cfg: RunConfig) -> Agent:
    return make_agent(cfg.agent.name, **cfg.agent.params)


# Instantiate a global config object below
config = Config()
config.validate()

import os as _os  # noqa: E402
if _os.environ.get("AUTONEURO_RUN_CONFIG"):
    config.apply_run_config(_os.environ["AUTONEURO_RUN_CONFIG"])


def region_names_for(mask_path) -> list[str] | None:
    from pathlib import Path as _P
    if mask_path is None or str(mask_path).lower() in ("none", ""):
        return None
    p = _P(str(mask_path))
    stem = p.name[:-7] if p.name.endswith(".nii.gz") else p.stem
    side = p.with_name(stem + ".tsv")
    if not side.exists():
        return None
    rows = []
    for line in side.read_text().splitlines()[1:]:
        parts = line.strip().split("\t")
        if len(parts) >= 2 and parts[0].strip():
            rows.append((int(float(parts[0])), parts[1].strip()))
    rows.sort()
    return [name for _, name in rows] or None
