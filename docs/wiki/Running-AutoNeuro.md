# Initial Testing

Before implementing your own experiment, we recommend you first test the default implementation of AutoNeuro using offline mode.

## Offline Mode
  
To allow you to test the system without having to be connected to a scanner, you can enable offline mode and run AutoNeuro using NifTI files from a folder on your PC. 

1. In `core/config.py`, set the `offline_mode` variable to `True`. Offline mode changes the acquisition process so that instead of listening for slices coming in from the scanner, it pulls in volumes from `Data/testData`.
3. set tr_in_seconds in `core/config.py` to your desired TR - offline mode uses this value to dictate how often it forwards volumes into the system.
4. Take your own existing 4D NifTi file, separate it into individual volumes using these commands depending on your preference:

| **Pipeline** | **Command / Code** |
|---------------|--------------------|
| **FSL** | `fslsplit input_func.nii.gz output_prefix -t` |
| **AFNI** | `3dTsplit4D -prefix volume -suffix .nii input_func.nii.gz` |
| **SPM (MATLAB)** | ```V = spm_vol('input_func.nii'); for i = 1:numel(V)<br> spm_write_vol(V(i), spm_read_vols(V(i)));end``` |
| **Python (nibabel)** | ```img = nib.load('input_func.nii.gz') data = img.get_fdata() for i in range(data.shape[3]): nib.save(nib.Nifti1Image(data[..., i], img.affine, img.header), f'volume_{i:04d}.nii.gz')``` |

and store the output in the `Data/testData` folder. 

5. if you haven't set up the virtual environment (venv). The project runs in Python 3.10, so ensure you have python3.10 installed on your PC.

Following download, navigate to the root project folder, and create a virtual environment using your instance of python 3.10: then execute the following commands:
`python -m venv .venv`
Then, activate the environment:
`source .venv/bin/activate'
And install dependencies the from the requirements list in the project:
`pip install -r requirements.txt'

To run AutoNeuro, execute:
`python run_experiment.py'.

This will execute the default implementation of AutoNeuro. The results and behaviour of AutoNeuro will of course be nonsensical, as it applies the design of our demonstration study to your own NifTI images. Regardless, you can get a feel of how the system operates in real time for the user, and what you can expect outputs to be.

Note: we recommend where possible you use a PC that has two screens, and set screen_number in `core/config.py' to 1. The default screen is 0. If you only have a single screen on your PC, the real time running and the presentation of stimuli will happen on the same screen.

6. To check results after AutoNeuro runs, see the folder results/results_YYYYMMDD_HHMMSS, the time stamp of course corresponding to when you ran it.

# Primary Set-up points

There are three main areas in which edits need to be made to run your own experiments using AutoNeuro.

1. experiment space
2. search metric
3. hyper-parameters

Here, we will go through each of these points in detail, and explain how you can set-up AutoNeuro to read your own search space and use your own search metric.  

We strongly encourage you to test your experiment in [Offline Mode](#offline-mode) before running any of this with connection to the scanner.

## Search Space

The search space is defined by the multiple axes that we are varying our experiment along. It is required that tasks be created with a specific structure so that AutoNeuro can read the tasks and select them effectively. To save computational load during recording, we create the task space before scanning begins.

- The task space can have as many dimensions as you would like it to, but in our worked example here, we will use three.

### task_space.json

- In the example, the task will be using words that will be used in various ways. Set blocks of a task configuration will presented, and following the task block, brain response will be recorded by AutoNeuro and used to change the task of the next block. The task block can vary on three different axes (3D task space):

1. task type (audio or visual)
- the word presented to the participant will either be spoken (audio) or presented on the screen (visual) depending on the task block
2. emotional intensity (neutral or emotional)
- the words presented in a task block will be from a list of words that have an emotional intensity rating from 0 to 1, 1 being the most intense.
3. cognitive load (target detection to n-back)
- during a task block, participants will either have to do a target detection, 1-back or 2-back task.

For each dimension, we assign a value between 0 and 1 that indicates where on the given axis the given task sits.
- For the audio/visual dimension the difference is a arbitrary binary, so audio is given the value of 0, and visual the value of 1.
- For cognitive load, there are three discrete instances that increase in difficulty of task, so we give them values of 0.2, 0.5 and 0.8.
- For emotional intensity we have 2 levels - either neutral or emotional - so we assign these values of 0.1 and 0.9 respectively.

If we plot out these dimensions, then they will look like this:

<img width="524" height="515" alt="Screenshot 2025-10-08 at 11 30 50" src="https://github.com/user-attachments/assets/1616bff3-df3b-497a-8678-8b0c1ce0321f" />

This is the space that our Bayesian optimiser will search during the scanning session.

We now need to create this task structure so that AutoNeuro can read it. First, we need to create a `task_space.json` file, and store it in `/tasks`. An example of the `task_space.json` file can be found in `tasks/example_tasks_structure`.

The `.json` is formatted as in the example file in `/tasks`. The file requires a `"dimensions"` list, and a `"tasks"` list, with each entry in the task having the following format:

```
{
    "id": "1back_auditory_neutral",
    "type": "auditory",
    "cognitive_load": 0.5,
    "modality_weight": 0.6,
    "emotional_intensity": 0.1,
    "description": "In this task, you will hear a series of words. Press the spacebar when you hear a word that matches the one from one word ago. For example, if you hear A-B-B-C, you would press the button when you hear the second B."
        }
```
The id, type, user defined dimensions, and description must be given in each element of the "tasks" list.  
  
**NOTE Since the `task_space.json` file is what the Optimiser uses to determine where tasks are in the search space, there must be one of these elements per point in the space you are searching - i.e., one "tasks" entry for every point on the 3D space above.  
> Note also, that when making a more "discretised" version of the space such as this one, a Matern BOpt kernel is best suited for the search, which is used by default. If the values you use are more abundant and continuous (say, some property of the presented stimuli) then an RBF kernel is likely better suited. You can change the kernel type in `tasks/config.json` by changing the `kernel_type` variable to those listed. If you would prefer, you can also add your own kernel type in `managers/bayesian_optimizer.py`. Search the file for `if self.kernel_type` and add your kernel to the end of the `elif` train.

### Task directories

With `task_space.json` defined, we now need to provide the stimuli that will populate the task space.

For each "id" provided in the `task_space.json`, there must be at least one folder with that id. A few example files have been placed in `tasks/example_tasks_structure` to show you how things are structured.

As an example, for the "1back_auditory_neutral" task id shown above, there must be a folder "1back_auditory_neutral_variant_1". 
- Within this folder will be the list of stimuli that will be presented for this task, in order, labelled with "stimulus_n" as a suffix, where n is the number of the stimulus. 
- There then must also be a `metadata.json` file, which provides information about the sequence used for the given task variant. You can find examples of this in `tasks/example_tasks_structure/generated`. 

You can generate as many variants of each task as you would like. Since all variants will have the same task_space values, AutoNeuro will randomly select a variant when it selects that given task.

### task_index.json

Finally, we need a task_index, so that the task_space knows where to look for the stimuli. Once you have made your Task directory, run `tasks/create_task_index.py` in its root folder, changing the "index" dimension names to those you have chosen. This will generate the `task_index.json` file for you.

And that's everything! With each of these steps followed, you should have a working task space that AutoNeuro can navigate. We suggest you run offline testing to check your task space works before running this on expensive scanner time. See [Offline Mode](#offline-mode) for how to test your system without being connected to a scanner.

## Search Metric

The search metric is the value that we are mapping across the search space during the experiment. The Bayesian Optimiser takes this metric value as input, and uses it to choose the next point in the space to sample.  

1. Given that the target metric depends upon what is targeted in the participant brain, before changing the code, go to the `Data` folder. 
2. In the `Data/mask` folder by default is the Schaefer 200 parcellation. This is used in our default metrics for a global FC computations between the parcels. If you would prefer to use a different parcellation to compute your metrics upon, swap out this parcellation with your own mask. 
> We recommend that you run testing in [offline mode](#offline-mode) to make sure your metric value is what you would expect.  
** IMPORTANT - To apply registration, when AutoNeuro receives the first volume, it computes a transform from the brain in `Data/standardImage`. This is the transform used to project the parcellation in `Data/mask` onto the native space. Hence, ensure that the mask and standardImage are both in the same standard space - be it MNI or otherwise.

3. Now, to change the metric you use in the code, first go to `processing/metrics.py`. 
4. The class "MetricsCalculator" contains built-in functions for various options for metrics. To add your own, simply add a function inside MetricsCalculator that computes your metric. **Note, for the function to work with the built-in Bayesian Optimiser, the value outputted must be a single float value per block of recording (an overview of the block structure of task presentation can be found [here](./AutoNeuro_Design).
5. Then, in the same class, navigate to the `compute_target_metric` function. In the set of if statements, add your function in the same fashion as those found here, with an appropriate `metric_func_name` as an identifier.
6. Then, in `tasks/config.json`, edit the `target_metric` variable to be the metric_func_name that you labelled your function with previously.  

And that's it! AutoNeuro will now use your function to compute your metric, and search the task space with it. The program will also log your metric during runtime.

## Search-Model Parameters

Found in the `Bayesian optimiser parameters` section of `tasks/config.json`, these are the parameters and settings that alter the optimisers behaviour:
- bayesian_min_samples - the number of random samples of the space that will be taken before for initial optimiser training before it kicks in and starts selecting points in the space.

### Kernel Settings 

- kernel type - the optimisation kernel type to use; controls how similarity between points is computed. Research each to pick which works best for you, but in general Matern is better for a more discrete sample space, RBF for a more continuous one.
- kernel nu - smoothness parameter; lower values allow rougher functions.
- white noise - amount of noise added to the model to regularise and avoid overfitting.

### Acquisition Function

- acquisition function (AF) - Strategy used to choose the next sample (`ei`, `ucb`, or `pi`).  
> Each of these is the factor used for each of the AF options, can ignore those related to the AF's that you don't use.
> - ei_xi - exploration factor for Expected Improvement; higher = more exploration.  
> - ucb kappa - Confidence level for Upper Confidence Bound; higher = more exploratory.
> - pi_xi - Exploration factor for Probability of Improvement; higher = more exploratory.

### Gaussian Process Settings

- gp_alpha - Noise term added to the GP’s diagonal; improves stability and reduces overfitting.  
- gp_n_restarts — number of optimiser restarts during GP fitting; helps find better hyperparameters.


# Configuration Variables

There are multiple Configuration variables that you need to be aware of when running AutoNeuro.



## Misc Configs
We have divided the config into small categories for ease of navigation in the `tasks/config.json` file. They are as follows:

- core experiment parameters
- timing parameters
- fMRI-specific parameters
- timing validation parameters
- network parameters
- agent parameters
- bayesian optimisation parameters
- task space parameters
- display parameters
- rest duration (by default AutoNeuro has a block of rest between each task block. If you want there to be no rest between tasks, just set this to 1 second).

Each is relatively self explanatory (the optimiser parameters are explained in more detail above in the [Search-Model Parameters](#search-mode-parameters) section), and each is commended with other options or useful information.

# Secondary Editing Options

There are also some other points at which you can make your own edits to the structure of the project. These edits are for those interested in tweaking the design of AutoNeuro, rather than those that want to run the same structure we introduced but with their own task space and search metric.

## The "Agent"
By default the agent that decides which part of the space to sample next is a Bayesian Optimiser (BOpt). Whilst this approach allows a balance of exploration and exploitation of the space, there is no reason why AutoNeuro *must* use BOpt. You can use Heuristic or rule based agents, finite state machines, reinforcement learning agents, regressions, whatever you would like! 
> 1. To change the agent, go to `/managers/agent.py`, and insert a function which performs the task selection the space in the same way that the example agents in the file already do. 
> 2. In the same file, go to the "`choose_next_task`" function, and add an if statement in the same style as those already there, and set the config.agent_type name to an appropriate name for your added agent, with the return being use of the given agent function that you just wrote. 
> 3. Then in `tasks/config.json` change the "agent_type" variable to the name you have set in step 2.
> That's it! AutoNeuro will now use your agent to search the space with the metric you defined. You may benefit from adding hyper-parameter config options for the agent to make it easier to tune the agent during testing.

## Preprocessing Steps
By default when volumes come into AutoNeuro from the scanner, they are a high pass filter, low freq drift removal and skull stripping. We found that these steps were sufficient in our testing, but you may wish to add or remove these steps. You can edit these points in /`processing/processing.py` in the `preprocess` function.
> NOTE: We strongly recommend that you leave the registration the way that it is. Fast and reliable registration is an essential part of real-time analysis, and our testing landed us on this method. Edit it with this in mind. 