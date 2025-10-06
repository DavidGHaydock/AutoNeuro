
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

AutoNeuro utilises a closed loop approach that is present in many "[neuro-feedback](https://pmc.ncbi.nlm.nih.gov/articles/PMC4892319/)" studies. Brain activity is used in some way to inform the experiment in real-time. This benefits the hypothesis testing in two key ways:
1. It allows for a searching of a large experimental space. Multiple hypotheses that would have to be tested one after the other in the conventional approach can be searched through in real-time with AutoNeuro.
2. Measurement and analysis operate in a closed loop system, meaning that there is less room for human error, and issues such as the reproducibility crisis can better be circumvented.


AutoNeuro utilises [Bayesian Optimisation](https://www.mit.edu/~gfarina/2024/67220s24_L16_bayesian_optimization/L16.pdf) across a user defined experiment space, and aims to maximise (or minimise) some target metric.

# Quick Start




# Cite Us



This work is a development upon the Automatic Neuroscientist:  
*Lorenz, R., Monti, R. P., Violante, I. R., Anagnostopoulos, C., Faisal, A. A., Montana, G., & Leech, R. (2016). The Automatic Neuroscientist: A framework for optimizing experimental design with closed-loop real-time fMRI. NeuroImage, 129, 320-334.*
https://www.sciencedirect.com/science/article/pii/S1053811916000380


