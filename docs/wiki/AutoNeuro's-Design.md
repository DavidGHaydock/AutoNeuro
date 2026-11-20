# AutoNeuro's Design

This page explains what AutoNeuro does at the most basic level: the closed loop it closes between the scanner, the analysis, and the task being presented to the participant. We will also introduce the three modules you can change to investigate your own hypotheses.

## Moving through the closed loop

- We begin in the "experiment space", shown on the left of the diagram below. This is the set of possible experimental conditions, all of which are situated in a shared space. From our set of possible tasks, an initial task is chosen by the user, or can be chosen randomly. 

```mermaid
graph LR
    subgraph ES["Experiment space"]
        T0["Chosen task"]
    end
    P["Participant performs the task"]
    SC["Scanner (real or simulated)"]
    PP["Preprocessing: registration, masking, motion correction"]
    M["Brain metric per block (GLM)"]
    A["Agent"]
    T0 --> P --> SC --> PP --> M --> A --> T0
```
 
- Upon starting scanning, the participant is presented with the chosen task. 
- As they are participating in the task, volumes are subject to real time reconstruction, and fed into AutoNeuro. For each new volume, the preprocessing is applied, masks are applied to isolate ROIs, and the user-defined brain metric is computed to summarise brain activity for the current experimental block.
- Following completion of a block, observed brain metrics are fed to the "agent" with their associated experimental conditions. 
- The mapping of brain metric to experiment space is what the agent uses to choose where in the experiment space to sample next. 
- As this loop continues, the agent will search the task space until a manifold of metric values is mapped onto the experiment space. This effectively provides the user with an overview, across the task space, of how the given metric varies. 

# General Design

Any prospective users of AutoNeuro need to understand that there are three main means by which they can modify the system to investigate their own hypotheses:
1. the experiment space
> - The experiment space is what it is that the user wants to search across in the closed loop system. It is made up by a user defined number of dimensions along which variation in the experiment presented to the participant can vary. Stimuli/tasks are embedded in a shared space.
2. the brain metric
> - This is the brain measure it is that the user wants to search the task space with. It is the metric taken from fMRI recording that is mapped onto the experiment space.
3. the agent and its configuration
> - The agent is the part of the system that chooses which stimulus and/or task to sample next. It takes the observed relationship between the experiment space (1) and the measured brain metric (2) and suggests the next task/stimulus to present to the participant based on its internal modelling and user-defined parameters.

The following sections will provide a conceptual overview of each of these three modules.

## 1. Experiment Space

- The set of stimuli and tasks that the participant can be exposed to is predefined before the experiment takes place. We create a structure that situates all these experimental conditions in a shared space - the "experiment space".
- To do this, we define a set of dimensions along which the proposed tasks and/or stimuli vary. We situate every experimental condition within a space that is defined by these dimensions. 
- If we had 3 dimensions for example, then each experimental condition would have 3 coordinates to describe its location in the experiment.
- In the current code base, the experiment space is declared as a YAML file in `spaces/` (for example `spaces/default_1d.yaml`), and the tasks themselves live in `tasks/`, one folder per task. [Running AutoNeuro](./Running-AutoNeuro.md) shows you how to define your own.

## 2. Brain Metric

- The metric used to measure brain response to the presented task.
- To obtain the target brain metric, incoming volumes are first preprocessed. By default, preprocessing steps include registration, optional ROI masking and segmentation and motion correction. The segmentation and motion correction, along with drift polynomials and constants, are regressed out during analysis.
- In our default implementation, data is analysed via a general linear model (GLM). The chosen measure from the brain (say, the average activation in an ROI) is measured per task block, with one HRF convolved regressor used per block. Nuisance metrics (see point above) are also included to regress them out of the signal. 
- In our demonstration study (see paper), we took the difference between the z-statistic of two different ROIs in the brain. In practice, this metric can be anything the user would like; connectivity measures, model outputs, whatever.
- Seven metrics are built in (plus a sequential Kalman-GLM variant); they are registered in `autoNeuro/processing/metrics.py` and chosen from the run config. 

## 3. Surrogate

- The surrogate (or "agent") is the model used to choose the next experimental block based on the brain metric to experiment space mapping. The main points to consider when designing the agent are; the model used, the internal configuration of the model, and the acquisition function.
- The model used can be anything that would model the relationship between experiment and brain response. 
- The default implementation is a Gaussian Process, which uses a covariance model called a Matern kernel. The Matern kernel is well suited for small, discrete space modelling. Other Gaussian Process covariance models could be used here (say a model better suited for modelling continuous spaces), or entirely different models (such as say, multi-armed bandits) based on the objective of the experiment.
- The hyper-parameters that define how the model behaves need to be configured to the space and metric used. In the default implementation of the GP, these are things like the length scale, extent of noise modelling, or the smoothness of the kernel.
- Finally, the search protocol (or acquisition function). Following the fitting of the covariance model onto the observed relationship, the model predicts brain metric values across the whole experiment space. 
- This output is used in the acquisition function to choose the next task. In the default implementation, the Upper Confidence Bound (UCB) is used. In the demonstration study, the UCB can be altered by the user to weight the extent to which the models uncertainty about the brain-experiment relationship influences the next experiment to select. Note that again, any function can be used in place of UCB, depending on the goals of the user.
- Besides the GP, the system ships with bandit, fixed-sequence and random agents, and an extended catalogue (Optuna TPE/NSGA-II, BoTorch, and a deep surrogate) that is enabled by installing the optional packages. See [Running AutoNeuro](./Running-AutoNeuro.md) for the details.

# Worked Example

We'll now walk through definition of each of the three main modules in a worked example - the pilot study that ships as the default configuration.

In our basic example, we are interested in how brain activity varies across tasks that differ in how visual or how motor they are. The experiment space is therefore defined by one dimension - `task_dimension` - and five tasks are placed along it: `fast_tap` (-1.0), `slow_tap` (-0.5), `rest` (0.0), `low_opac_checker` (0.5) and `high_opac_checker` (1.0). This space is declared in `spaces/default_1d.yaml`:

```yaml
dimensions: [task_dimension]
tasks:
  - {task: fast_tap,          at: [-1.0]}
  - {task: slow_tap,          at: [-0.5]}
  - {task: rest,              at: [ 0.0]}
  - {task: low_opac_checker,  at: [ 0.5]}
  - {task: high_opac_checker, at: [ 1.0]}
```

For each task block presented to the participant, the summary metric is taken from the participant's brain. In this example, the brain metric is the difference between the z-statistics of two ROIs - one visual and one motor, defined by the default mask `Data/mask/visual_motor_parcellation.nii.gz` - computed by a general linear model with one HRF-convolved regressor per block. This is the `two_regions_glm_diff` metric.

The observation of an experimental condition and a given brain metric is used as input to the agent. Here, we use the default Gaussian Process with a Matern kernel and an Upper Confidence Bound acquisition function. The process chooses the next point in the experiment space to sample. That task is then presented to the participant, and the process repeats, closing the neuroadaptive loop.

You can watch this exact loop animate live: run the simulated demo and open the console's Monitor page ([Running AutoNeuro](./Running-AutoNeuro.md)). A two-dimensional version of the same study (`checkerboard_opacity` × `tapping_speed`) is provided in `spaces/default_2d.yaml`.
