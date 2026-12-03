# Welcome to AutoNeuro!

<p align="center">
  <img src="logo.png" alt="Project Logo" width="700">
</p>

# What is AutoNeuro?

AutoNeuro is intended as a real-time fMRI analysis system, where the brain is used in a closed loop system. The system uses Bayesian optimisation to intelligently interact with the participant based on a metric response.

# How does AutoNeuro Work?

The conventional workflow for an fMRI experiment is as follows:

Create a hypothesis about how you believe the brain works $\rightarrow$
	Design an experiment to test the hypothesis $\rightarrow$
		Run the experiment on a participant in the scanner $\rightarrow$
			Apply preprocessing and analysis post-experiment to test hypothesis $\rightarrow$
				Use result to decide what experiment to do next $\rightarrow$
					Repeat ad infinitum.

AutoNeuro utilises a closed loop approach that is present in many "[neuro-feedback](https://pmc.ncbi.nlm.nih.gov/articles/PMC4892319/)" studies. Brain activity is used in some way to inform the experiment in real-time. This benefits hypothesis testing in two key ways:
1. It allows for a searching of a large experimental space. Multiple hypotheses that would have to be tested one after the other in the conventional approach can be filtered through in real-time with AutoNeuro to find significant or interesting signals.
2. Measurement and analysis operate in a closed loop system, meaning that there is less room for human error, and issues such as the reproducibility crisis can better be circumvented.


AutoNeuro utilises [Bayesian Optimisation](https://www.mit.edu/~gfarina/2024/67220s24_L16_bayesian_optimization/L16.pdf) across a user defined experiment space, and aims to maximise (or minimise) some target metric.

# Quick Start

You will need to first download the repository onto your own computer. You can either do this via command line with:

```
git clone https://github.com/Mimbero/AutoNeuro.git
```
or you can download the zip from the GitHub webpage you're on now.

The project runs in Python 3.10, so ensure you have python3.10 installed on your PC (in an environment or otherwise).

Following download, navigate to the root project folder, and create a virtual environment using your instance of python 3.10:

```
python -m venv .venv
```

Then, activate the environment:

```
source .venv/bin/activate
```

And install dependencies the from the requirements list in the project:

```
pip install -r requirements.txt
```

To actually run the scripts, we strongly recommend the uninitiated refer to our [wiki](https://github.com/Mimbero/AutoNeuro/wiki) to get started.  
A full guide for setup, integrating your own experiments, and an overview of project structure can be found there.  
A copy of the wiki is also vendored in this repository at [`docs/wiki/Home.md`](docs/wiki/Home.md).  
  
The project runs with:
```
python run_experiment.py
```
from the root folder, but will require configurations beforehand (hence why we strongly recommend the [wiki](https://github.com/Mimbero/AutoNeuro/wiki)!)

If you have any problems navigating the wiki don't hesitate to reach out to us.

# Cite Us

If you use AutoNeuro in your own work, please cite our paper that shows AutoNeuro as a proof of concept [here]():
BIBTEXT CITATION TO GO HERE

This work is a development upon the Automatic Neuroscientist:  
*Lorenz, R., Monti, R. P., Violante, I. R., Anagnostopoulos, C., Faisal, A. A., Montana, G., & Leech, R. (2016). The Automatic Neuroscientist: A framework for optimizing experimental design with closed-loop real-time fMRI. NeuroImage, 129, 320-334.*  
https://www.sciencedirect.com/science/article/pii/S1053811916000380

# Revision code (2026)

This is the code as it stands for the revision. The paper's agent and loop are unchanged and are still the
defaults; everything else is optional and set from a run config.

Main files:

- `autoNeuro/agent/agent.py`: the agents. `gp` (UCB as in the paper, or EI; variance and ivr for mapping
  the space), `bandit` (UCB1 or Thompson), `fixed_sequence`, `random`.
- `autoNeuro/processing/motion.py`: framewise displacement per block and the rule for high-motion blocks
  (drop them or trust them less). Off unless `motion_threshold_mm` is set.
- `autoNeuro/processing/metrics.py`: the metrics. The paper's two-region GLM contrast, `region_contrast`
  (any regions, z or beta, optional AR(1) prewhitening), percent signal change, pair correlation, DySCo
  entropy, weighted sums.
- `autoNeuro/processing/processing.py`: preprocessing and the block design. `run.block_regressor: level`
  switches to an unscaled block regressor; the default is still the paper's.
- `autoNeuro/core/main.py`: the scanner loop. The GLM is now fitted without the dummy volumes.
- `autoNeuro/core/experiment.py`: tasks (a folder each in `tasks/`) and spaces (`spaces/*.yaml`).
- `configs/*.yaml`: run configs. `configs/default_run.yaml` is the February pilot.
- `research/benchmark.py`: replay of the recorded runs and the agent benchmark. `research/scripts/` has the
  paper figures, the regressor and AR(1) refits, and the mapping and space-size runs. Recorded runs are in `research/recorded_runs/`.

Run on the simulated scanner (no data needed):

```
python run_experiment.py --config configs/demo_simulated.yaml
```

or use the console, `python autoNeuro/console/server.py`, which opens on http://127.0.0.1:8765.

`tests/test_exact_replay.py` checks that the GP still makes every decision of the eight February runs
(`pip install pytest`, then `pytest`).
