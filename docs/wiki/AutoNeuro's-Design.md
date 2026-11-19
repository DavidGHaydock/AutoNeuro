## Moving through the closed loop

- We begin in the "experiment space", shown on the left side of the figure below. This is the set of possible experimental conditions, all of which are situated in a shared space. From our set of possible tasks, an initial task is chosen by the user, or can be chosen randomly. 

<img width="1214" height="1094" alt="autoneuro_overview" src="https://github.com/user-attachments/assets/a6f4278d-29c3-4d01-82f5-351b534a2bff" />
 
- Upon starting scanning, the participant is presented with the chosen task (top). 
- As they are participating in the task, volumes are subject to real time reconstruction, and fed into AutoNeuro. For each new volume, the preprocessing is applied, masks are applied to isolate ROIs, and the user-defined brain metric is computed to summarise brain activity for the current experimental block (right).
- Following completion of a block, observed brain metrics are fed to the "agent" with their associated experimental conditions. 
- The mapping of brain metric to experiment space is what the agent uses to choose where in the experiment space to sample next (bottom). 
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

## 2. Brain Metric

- The metric used to measure brain response to the presented task.
- To obtain the target brain metric, incoming volumes are first preprocessed. By default, preprocessing steps include registration, optional ROI masking and segmentation and motion correction. The segmentation and motion correction, along with drift polynomials and constants, are regressed out during analysis.
- In our default implementation, data is analysed via a general linear model (GLM). The chosen measure from the brain (say, the average activation in an ROI) is measured per task block, with one HRF convolved regressor used per block. Nuisance metrics (see point above) are also included to regress them out of the signal. 
- In our demonstration study (see paper), we took the difference between the z-statistic of two different ROIs in the brain. In practice, this metric can be anything the user would like; connectivity measures, model outputs, whatever.

## 3. Agent

- The agent is the model used to choose the next experimental block based on the brain metric to experiment space mapping. The main points to consider when designing the agent are; the model used, the internal configuration of the model, and the acquisition function.
- The model used can be anything that would model the relationship between experiment and brain response. 
- The default implementation is a Gaussian Process, which uses a covariance model called a Matern kernel. The Matern kernel is well suited for small, discrete space modelling. Other Gaussian Process covariance models could be used here (say a model better suited for modelling continuous spaces), or entirely different models (such as say, multi-armed bandits) based on the objective of the experiment.
- The hyper-parameters that define how the model behaves need to be configured to the space and metric used. In the default implementation of the GP, these are things like the length scale, extent of noise modelling, or 
- Finally, the acquisition function. Following the fitting of the covariance model onto the observed relationship, the model predicts brain metric values across the whole experiment space. 
- This output is used in the acquisition function to choose the next task. In the default implementation, the Upper Confidence Bound (UCB) is used. In the demonstration study, the UCB can be altered by the user to weight the extent to which the models uncertainty about the brain-experiment relationship influences the next experiment to select. Note that again, any function can be used in place of UCB, depending on the goals of the user.

# Worked Example

We'll now walk through definition of each of the three main modules in a worked example.

In our basic example, we are interested in how the brain responds to words that vary by emotional intensity and their presented stimulus type (whether they heard the word spoken, whether they read the word on the screen, or both). We also want to know how this varies across tasks of different cognitive loads (so target detection, 1-back, 2-back).

The experiment space is therefore defined by three dimensions that have discrete points on their dimesnions. The three dimensions would be emotional intensity, stimulus type, and cognitive load. 

![task_selection(1)](https://github.com/user-attachments/assets/0636bbcc-b3bb-471d-bc90-3b16d796d43c)

The animation uses simulated data. The top left figure is the defined experiment space, with the block line indicating the chosen task trajectory over time. Each experimental condition on each axis is given a single coordinate on that dimension. The cross sections of each of the dimensions defines a single experimental condition that could be presented to the participant.

For each task block presented to the participant (bottom figure), the summary metric is taken from the participant's brain. In this example, the brain metric is arbitrary. What is important in this example is AutoNeuro preprocesses and analyses the fMRI data recorded during each task block, and summarises each experimental block with a brain metric.

The observation of an experimental condition and a given brain metric is used as input to the agent (top right). Here, we use the default Gaussian Process. The process chooses the next point in the experiment space to sample. That task is then presented to the participant, and the process repeats, closing the neuroadaptive loop.
