# Running AutoNeuro

This page walks you through running AutoNeuro for the first time, and then through the three places you edit to adapt it to your own experiment: the experiment space, the search metric, and the agent.

# Initial Testing

Before implementing your own experiment, we recommend you first test the default implementation of AutoNeuro. Two modes let you do this without a scanner: the **simulated scanner**, which needs no data at all, and **offline mode**, which replays your own NIfTI volumes as if they were arriving from the scanner.

## 1. Install AutoNeuro

First download the repository:

```
git clone https://github.com/DavidGHaydock/AutoNeuro.git
```

(This repository continues the original AutoNeuro project, first released as Mimbero/AutoNeuro.)

The project runs in Python 3.10 or newer (the README targets Python 3.10; our own development environment runs it under Python 3.12). Navigate to the root of the project folder, and create a virtual environment:

```
python -m venv .venv
```

Then activate the environment:

```
source .venv/bin/activate
```

and install dependencies from the requirements list in the project:

```
pip install -r requirements.txt
```

Our pinned reference environment (numpy 1.26.4, scipy 1.11.4, scikit-learn ≥ 1.2) is what we develop and test against.

## 2. Run the simulated demo

The quickest way to see AutoNeuro work is the simulated demo. It replaces the scanner with a stand-in that synthesises volumes (a standard brain plus noise plus a task effect per task), so it needs **no scanner and no data**. From the repo root:

```
python run_experiment.py --config configs/demo_simulated.yaml
```

This runs the paper's experiment — the five tasks of `spaces/default_1d.yaml`, the `two_regions_glm_diff` metric, and a GP agent with Expected Improvement — for 20 blocks on the simulated scanner. The results and behaviour will of course be synthetic, but you can get a feel of how the system operates in real time for the user, and what you can expect outputs to be.

### The web console

You can run the same experiment (or edit a config first) from the web console:

```
python autoNeuro/console/server.py 8901
```

then open http://127.0.0.1:8901/ in your browser. (The port is the first argument; without one, the console uses 8765.) The console has four pages:

1. **Tasks** - the task folders in `tasks/`; you can add and edit tasks.
2. **Agent** - the agent settings for the run config.
3. **Run** - pick a config from `configs/` and start or stop a run; the log streams into the page.
4. **Monitor** - watch a run live (or replay a past one): task per block, metric per block, the agent's estimate across the space, and per-volume timings.

The Monitor can also display the recorded pilot runs and replays: `research/scripts/replay_live.py` re-runs a design block by block against one of the recorded runs (in `research/recorded_runs/`) and writes it into a results folder that the Monitor reads as it goes.

## 3. Check the results

After AutoNeuro runs, see the folder `results/results_YYYYMMDD_HHMMSS` — the timestamp corresponding to when you ran it. It holds the visited coordinates and metrics, the per-block GLM values, the agent's decisions, and the logs. The console's Monitor page renders the same folder as charts.

## Offline Mode

To allow you to test the system with your own data without being connected to a scanner, you can run offline mode: AutoNeuro pulls volumes from a folder of NIfTI files on your PC instead of listening for slices coming in from the scanner.

1. In `autoNeuro/core/config.py`, set `acquisition_source` to `"offline"` (the `offline_mode` flag is derived from this - offline mode is any source that is not `"online"`). Offline mode changes the acquisition process so that instead of listening for slices coming in from the scanner, it pulls in volumes from `Data/testData` (configurable via `offline_data_dir`).
2. Set `tr_in_seconds` in `core/config.py` (or in the `modality` section of your run config) to your desired TR - offline mode uses this value to dictate how often it forwards volumes into the system.
3. Take your own existing 4D NIfTI file, separate it into individual volumes using these commands depending on your preference:

| **Pipeline** | **Command / Code** |
|---------------|--------------------|
| **FSL** | `fslsplit input_func.nii.gz output_prefix -t` |
| **AFNI** | `3dTsplit4D -prefix volume -suffix .nii input_func.nii.gz` |
| **SPM (MATLAB)** | ```V = spm_vol('input_func.nii'); for i = 1:numel(V)<br> spm_write_vol(V(i), spm_read_vols(V(i)));end``` |
| **Python (nibabel)** | ```img = nib.load('input_func.nii.gz') data = img.get_fdata() for i in range(data.shape[3]): nib.save(nib.Nifti1Image(data[..., i], img.affine, img.header), f'volume_{i:04d}.nii.gz')``` |

and store the output in the `Data/testData` folder. Then run AutoNeuro (a run config whose `modality` section does not set `acquisition_source` defaults to offline, as `default_run.yaml` does):

```
python run_experiment.py --config configs/default_run.yaml
```

This will execute the default implementation of AutoNeuro. The results and behaviour of AutoNeuro will of course be nonsensical, as it applies the design of our demonstration study to your own NIfTI images. Regardless, you can get a feel of how the system operates in real time for the user, and what you can expect outputs to be.

Note: we recommend where possible you use a PC that has two screens, and set `screen_number` (in the `presentation` section of the run config, or in `core/config.py`) to 1. The default is 1 in `core/config.py`; the simulated demo sets it to 0. If you only have a single screen on your PC, the real time running and the presentation of stimuli will happen on the same screen.

# Primary Set-up points

There are three main areas in which edits need to be made to run your own experiments using AutoNeuro.

1. experiment space
2. search metric
3. agent and its hyper-parameters

Here, we will go through each of these points in detail, and explain how you can set-up AutoNeuro to read your own search space and use your own search metric.  

We strongly encourage you to test your experiment in [Offline Mode](#offline-mode) before running any of this with connection to the scanner.

## Search Space

The search space is defined by the multiple axes that we are varying our experiment along. It is declared as a YAML file in `spaces/`, with a `"dimensions"` list and a `"tasks"` list in which each task is placed with its coordinates (`"at"`). To save computational load during recording, we create the task space before scanning begins.

- The task space can have as many dimensions as you would like it to, but in our worked example here, we will use one.

### The space file

- In the example, the task blocks vary along a single axis (`task_dimension`) from tapping to checkerboard watching. Set blocks of a task configuration will be presented, and following the task block, brain response will be recorded by AutoNeuro and used to change the task of the next block:

```yaml
dimensions: [task_dimension]
tasks:
  - {task: fast_tap,          at: [-1.0]}
  - {task: slow_tap,          at: [-0.5]}
  - {task: rest,              at: [ 0.0]}
  - {task: low_opac_checker,  at: [ 0.5]}
  - {task: high_opac_checker, at: [ 1.0]}
```

- `fast_tap` and `slow_tap` are tapping tasks (tap with your right index finger at a fast or slow pace).
- `rest` is passive fixation.
- `low_opac_checker` and `high_opac_checker` present a flickering checkerboard at low or high opacity.
- For each dimension, we assign a value that indicates where on the given axis the given task sits. A two-dimensional version of this study (`checkerboard_opacity` × `tapping_speed`) is provided in `spaces/default_2d.yaml`, and a self-contained n-back example with its own spaces and configs lives in `examples/example_2/`.

This is the space that our agent will search during the scanning session.

### Task directories

With the space file defined, we now need to provide the stimuli that will populate the task space.

For each "task" named in the space file, there must be at least one folder with that id in `tasks/`. A few example files have been placed in `tasks/` to show you how things are structured.

As an example, for the `high_opac_checker` task id shown above, the folder `tasks/high_opac_checker` contains the stimulus plus a `manifest.yaml`:

```yaml
task_id: high_opac_checker
type: visual
instructions: "Focus on the fixation cross in the centre of the screen."
instructions_duration: 4
stimuli:
  - {file: checkerboard_flicker_opacity_high_with_cross.gif, duration: 12.0, isi: 1.0}
```

- The manifest names the task (`task_id`), its `type` (`visual` or `auditory`), the instructions shown before the block and for how long, and the `stimuli` to present in order (each with a `file`, a `duration` and an inter-stimulus `isi`, in seconds).
- Optionally, a `response` section turns the task into a response task: `targets` (press for target stimuli; scored as hits, false alarms, d' and reaction time) or `rate` (tapping; scored as presses per second against `expected_rate`). With no `response` section, the task is passive.
- The block design (the HRF-convolved regressor used by the GLM) is computed from the timings in the manifest when the run starts.

You can generate as many variants of each task as you would like. If several folders share a `task_id` (as in `examples/example_2/`, where variants are named `nback_0_letters_a`, `nback_0_letters_b` and so on), AutoNeuro will randomly select a variant when it selects that given task.

And that's everything! With each of these steps followed, you should have a working task space that AutoNeuro can navigate. We suggest you run offline testing to check your task space works before running this on expensive scanner time. See [Offline Mode](#offline-mode) for how to test your system without being connected to a scanner.

## Search Metric

The search metric is the value that we are mapping across the search space during the experiment. The agent takes this metric value as input, and uses it to choose the next point in the space to sample.  

1. Given that the target metric depends upon what is targeted in the participant brain, before changing the code, go to the `Data` folder. 
2. In the `Data/mask` folder by default is the `visual_motor_parcellation.nii.gz` mask - the two-region (visual and motor) mask used by our default metrics. If you would prefer to use a different parcellation to compute your metrics upon, swap out this parcellation with your own mask (and set `modality.mask` in the run config). 
> We recommend that you run testing in [offline mode](#offline-mode) to make sure your metric value is what you would expect.  
> ** IMPORTANT - To apply registration, when AutoNeuro receives the first volume, it computes a transform from the brain in `Data/standardImage`. This is the transform used to project the parcellation in `Data/mask` onto the native space. Hence, ensure that the mask and standardImage are both in the same standard space - be it MNI or otherwise.

3. Now, to change the metric you use, go to `autoNeuro/processing/metrics.py`.
4. The metrics are registered classes there: `region_contrast` (any regions, z or beta, optional AR(1) prewhitening), `two_regions_glm_diff` (the paper's two-region contrast, the default), `percent_signal_change`, `pair_correlation`, `dysco_entropy`, `behaviour` (from participant responses) and `weighted_sum` (a sum of other metrics), plus `two_regions_glm_kalman` (a sequential AR(1)-noise Kalman-GLM variant of the paper metric). To add your own, simply add a class that subclasses `Metric`, is decorated with `@register_metric`, and implements `compute`. **Note, for the function to work with the built-in agents, the value outputted must be a single float value per block of recording (an overview of the block structure of task presentation can be found [here](./AutoNeuro's-Design.md)).
5. Then, in your run config (`configs/*.yaml`), set the `metric` section to your metric's name and parameters, for example:

```yaml
metric: {name: dysco_entropy, params: {lag_volumes: 2}}
```

And that's it! AutoNeuro will now use your function to compute your metric, and search the task space with it. The program will also log your metric during runtime.

## Search-Model Parameters

The agent and its hyper-parameters are set in the `agent` section of the run config. The built-in agents (in `autoNeuro/agent/agent.py`) are:

- `gp` - the Gaussian Process. `acquisition` is `ucb` (Upper Confidence Bound, as in the paper), `ei` (Expected Improvement), or `variance` / `ivr` (to map the space rather than maximise). The kernel is a Matern kernel; the parameters are `kappa0` and `kappa_heuristic` (UCB confidence and its schedule), `len_scale_init` and `len_scale_bounds` (length scale; `auto` derives bounds from the space's nearest-neighbour distance), `matern_nu` (smoothness), and `white_noise`. `noise` can be `fitted` (the default) or `given`.
- `bandit` - one arm per task, no model between arms; `policy` is `ucb1` or `thompson`.
- `fixed_sequence` - cycle through the tasks in a fixed order (the space's own order by default).
- `random` - any task, uniformly.

The extended catalogue in `autoNeuro/agent/adapters.py` registers further agents, each requiring its optional package: `optuna_tpe` and `optuna_nsga2` (Optuna tree-structured Parzen estimator and NSGA-II multi-objective selection; `pip install optuna`), `botorch` (BoTorch single-task GP with qUCB/qEI; `pip install botorch torch`), and `deep_surrogate` (a bootstrap-ensemble MLP with UCB; scikit-learn, already a dependency).

For the GP in the demonstration study, UCB's `kappa0` and its schedule weight the extent to which the model's uncertainty about the brain-experiment relationship influences the next experiment to select. Kernel settings worth knowing:

- length scale - controls how similarity between points falls off with distance; keep the bounds in mind for a discrete sample space.
- matern nu - smoothness parameter; lower values allow rougher functions.
- white noise - amount of noise added to the model to regularise and avoid overfitting.

Each acquisition function has its own exploration factor (for example `xi` for Expected Improvement), which you can ignore unless you use that acquisition.

# Configuration Variables

There are multiple Configuration variables that you need to be aware of when running AutoNeuro.

## The run config

We have divided the configuration into small categories for ease of navigation. A run config in `configs/` has six sections:

- `space` - the space file in `spaces/` to search (e.g. `../spaces/default_1d.yaml`).
- `agent` - the agent name and its parameters (see [Search-Model Parameters](#search-model-parameters)).
- `metric` - the metric name and its parameters (see [Search Metric](#search-metric)).
- `run` - experiment parameters: `total_task_blocks`, `burn_in` (the initial tasks sampled before the agent takes over), `logged_metrics`, `motion_threshold_mm` / `motion_action` / `motion_measure` (the high-motion rule - off unless `motion_threshold_mm` is set), `warm_start_folder`, `block_regressor` (`standardised`, the paper default, or `level`), and per-task overrides (`stimulus_duration`, `isi`, `instructions_duration`).
- `modality` - the acquisition and fMRI settings: `acquisition_source` (`simulated`, `offline` or `online`), `tr_in_seconds`, `n_dummy_seconds`, `offline_data_dir`, `port_number`, `mask`, `simulated_effects` and `simulated_noise_fraction` (for the simulated scanner), `simulated_motion_mm` / `simulated_motion_every` (to simulate head motion), `synthseg` (optional GM/WM/CSF segmentation regressors).
- `presentation` - `screen_number` and `keypress_code`.

Five run configs ship with the repository: `default_run.yaml` (the February pilot), `demo_simulated.yaml` (the paper's experiment on the simulated scanner, no data needed), `example_entropy.yaml` (DySCo entropy), `example_motion.yaml` (the motion rule with a simulated head shift) and `2d_run.yaml` (the two-dimensional space). Each is commented with options or useful information.

## core/config.py

The defaults for everything above live in `autoNeuro/core/config.py` (as the `Config` dataclass), and a run config simply overlays them. Edit `config.py` when you want to change the default behaviour everywhere; edit a `configs/*.yaml` when you want to change one run.

# Secondary Editing Options

There are also some other points at which you can make your own edits to the structure of the project. These edits are for those interested in tweaking the design of AutoNeuro, rather than those that want to run the same structure we introduced but with their own task space and search metric.

## The "Agent"
By default the agent that decides which part of the space to sample next is a Gaussian Process. Whilst this approach allows a balance of exploration and exploitation of the space, there is no reason why AutoNeuro *must* use the GP. You can use heuristic or rule based agents, finite state machines, reinforcement learning agents, regressions, whatever you would like! 
> 1. To add an agent, subclass `Agent` in `autoNeuro/agent/agent.py` (or add it to `autoNeuro/agent/adapters.py` if it depends on an optional package), decorate the class with `@register_agent`, give it a `name`, and implement `propose`. 
> 2. Then, in your run config, set the `agent` section's `name` to your agent's name, with any parameters it takes.
> That's it! AutoNeuro will now use your agent to search the space with the metric you defined. You may benefit from adding hyper-parameter config options for the agent to make it easier to tune the agent during testing.

## Preprocessing Steps
By default when volumes come into AutoNeuro from the scanner, they are registered to the first volume, masked, and motion-corrected, and drift polynomials, constants and motion parameters are regressed out of the analysis. We found that these steps were sufficient in our testing, but you may wish to add or remove these steps. You can edit these points in `autoNeuro/processing/processing.py` in the `preprocess` function of the `FMRIProcessor`.
> NOTE: We strongly recommend that you leave the registration the way that it is. Fast and reliable registration is an essential part of real-time analysis, and our testing landed us on this method. Edit it with this in mind. 
