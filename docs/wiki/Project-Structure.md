# AutoNeuro Project Structure

AutoNeuro has been designed to be modular, to make using it as simple as possible.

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

The tree above shows how the basic modules of the project interact. Here, we will give a basic overview of each module.  
For pointers to where you can edit the modules to run your own experiments, see [here](./Integrating_own_Experiment).

# Module Overview

| **Module** | **Codebase** | **Process** | **Description** |
|------------|-------------|-----------------|-----------------|
| **User Config** | `autoNeuro/core/config.py` | Main | User configuration settings for program. |
| **Master Run Loop** | `autoNeuro/core/main.py` | Main | Main Orchestrator of program. |
| **Task Loader** | `autoNeuro/core/task_loader.py` | Main | Loads chosen task from `tasks/` to send to presentation process. |
| **Metrics** | `autoNeuro/processing/metrics.py` | Main | Computes brain metric for given task block. |
| **Agent** | `autoNeuro/agent/agent.py` | Main | Chooses next task based on task space and brain metric mapping. |
| **Presentation** | `autoNeuro/presentation/presentation_manager.py` | Presentation | Presents the loaded task to the participant. |
| **Acquisition** | `autoNeuro/processing/acquisition.py` | Acquisition | Receives volumes from the scanner. |
| **Volume Processing** | `autoNeuro/processing/processing.py` | Acquisition | Applies preprocessing to received volumes and sends them to main process. |
