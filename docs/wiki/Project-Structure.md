# AutoNeuro Project Structure

AutoNeuro has been designed to be modular, to make using it as simple as possible. This page is the reference for the folder hierarchy: it maps each module to where it lives in the code base, so you can find the part you want to edit without digging through internal scripts.

```mermaid
graph TD

%% Top Level Entry Point
subgraph MAIN["Main Process"]
    A["User Config<br/>(AutoNeuro Configuration Settings)"]
    B["Master Run Loop<br/>(Real-Time Loop Process)"]
    A --> B

    C["Task Loader<br/>(Loads Selected Task to Presentation Child Process)"]
    B --> C

    D["Compute Metric<br/>(Computes Brain Metric per Task Block)"]
    E["Agent<br/>(Chooses Next Task based on Mapping)"]
    D --> E

    E --> B

    S["Utils<br/>(Logs program behaviour, saves results, handles errors)"]
    B --> S
end

%% Acquisition Process
subgraph ACQ["Acquisition Child Process"]
    F["Acquisition<br/>(Obtains Volumes from Scanner)"]
    G["Volume Preprocessing<br/>(Preprocess volumes from acquisition)"]
    F --> G
end

%% Presentation Process
subgraph PRES["Presentation Child Process"]
    H["Presentation<br/>(Stimulus Presenter, Window Renderer, Participant Response Logger)"]
end

%% Cross-process relationships
B --> F
G --> D

C --> H
H --> B

```

The tree above shows how the basic modules of the project interact: a main process orchestrating the loop, with the acquisition and the stimulus presentation running as separate child processes. Here, we will give a basic overview of each module.  
For pointers to where you can edit the modules to run your own experiments, see [Running AutoNeuro](./Running-AutoNeuro.md).

# Module Overview

| **Module** | **Codebase** | **Process** | **Description** |
|------------|-------------|-----------------|-----------------|
| **User Config** | `autoNeuro/core/config.py` + `configs/*.yaml` | Main | Defaults live in `config.py`; each run is configured by a run config (`space`, `agent`, `metric`, `run`, `modality`, `presentation`). |
| **Master Run Loop** | `autoNeuro/core/main.py` | Main | Main orchestrator of the program (the real-time loop). |
| **Task Loader** | `autoNeuro/core/experiment.py` | Main | Loads tasks (one `manifest.yaml` folder each in `tasks/`) and situates them in a space from `spaces/*.yaml`. |
| **Metrics** | `autoNeuro/processing/metrics.py` | Main | Computes the brain metric for a given task block (seven metrics plus the Kalman-GLM variant). |
| **Agent** | `autoNeuro/agent/agent.py` (+ `agent/adapters.py`) | Main | Chooses the next task based on the task space and brain metric mapping. |
| **Presentation** | `autoNeuro/presentation/presentation_manager.py` | Presentation | Presents the loaded task to the participant (pyglet window, audio, response logging). |
| **Acquisition** | `autoNeuro/processing/acquisition.py` | Acquisition | Receives volumes: offline files from `Data/testData`, a simulated scanner, or live Gadgetron. |
| **Volume Processing** | `autoNeuro/processing/processing.py` | Acquisition | Applies preprocessing to received volumes (registration, masking, motion correction) and sends them to the main process. |
| **Motion** | `autoNeuro/processing/motion.py` | Main | Framewise displacement per block and the rule for high-motion blocks. |
| **Web Console** | `autoNeuro/console/server.py` | Console | The local web console (Tasks, Agent, Run and Monitor pages) served at http://127.0.0.1:8901/ in our usage. |
| **Results & Utils** | `autoNeuro/utils/` | Main | Logging, saving and error handling; every run writes `results/results_YYYYMMDD_HHMMSS/`. |
| **Run Configs** | `configs/` | — | Ready-made run configs: `default_run.yaml` (the February pilot), `demo_simulated.yaml`, `example_entropy.yaml`, `example_motion.yaml`, `2d_run.yaml`. |
| **Spaces** | `spaces/` | — | Experiment spaces as YAML: `default_1d.yaml`, `default_2d.yaml`. |
| **Tasks** | `tasks/` | — | One folder per task (`manifest.yaml` + stimuli), plus example initial sampling. |
| **Examples** | `examples/` | — | Self-contained example experiments (e.g. `example_2`, an n-back study with its own configs and spaces). |
| **Research** | `research/` | — | The recorded pilot runs, the offline agent benchmark, and the paper's scripts (figures, replays). |
| **Tests** | `tests/` | — | The `pytest` suite, including the exact replay of the February runs. |
| **Wiki** | `docs/wiki/` | — | These pages, vendored with the repository. |
