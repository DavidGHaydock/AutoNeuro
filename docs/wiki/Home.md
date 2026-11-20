<p align="center">
  <img src="logo_wiki.png" alt="Wiki Logo" width="600">
</p>

# Welcome to the AutoNeuro wiki!

This page is the front door of the wiki: it tells you what AutoNeuro is, and points you to the four pages that explain how to use it.

AutoNeuro is a system for real-time neuroadaptive fMRI analysis. The data is taken from the scanner in real-time, and following analysis, is used by AutoNeuro to change the experiment that is being delivered to the participant.

Because the neuroadaptive approach requires experiment presentation, image capture, preprocessing and analysis all in one ecosystem, we have opted not to make this a Python package that you'd install with pip. Instead, we provide a default set-up that operates in a modular system. This allows the system to be a framework for neuroadaptive experiment design that is flexible to different user goals.

We provide this wiki to explain the different modular parts of the system, and where they are situated in the code base. This allows you as the user to adjust the system to your needs, without having to dig through internal scripts.

The repository lives at https://github.com/DavidGHaydock/AutoNeuro — a continuation of the original AutoNeuro project by Oli Sherwood and David Haydock (first released as Mimbero/AutoNeuro).

## Start here

If you simply want to see AutoNeuro run before reading the rest of the wiki:

1. Clone the repository and install the dependencies (see [Running AutoNeuro](./Running-AutoNeuro.md)).
2. Run the simulated demo — it needs no scanner and no data:
   `python run_experiment.py --config configs/demo_simulated.yaml`
3. Watch a run happen live in the web console:
   `python autoNeuro/console/server.py 8901`, then open http://127.0.0.1:8901/ in your browser.

Once you have seen it run, read [AutoNeuro's Design](./AutoNeuro's-Design.md) to understand the closed loop, then [Running AutoNeuro](./Running-AutoNeuro.md) to adapt it to your own experiment. [Hardware Set‐up](./Hardware-Set‐up.md) is the step-by-step guide for when you are ready to move to the scanner, and [Project Structure](./Project-Structure.md) is the reference for where everything lives in the code base.

# 📚 Wiki Contents

The wiki is divided into four sections:

1.  [AutoNeuro Design](./AutoNeuro's-Design.md)
> What AutoNeuro does at the most basic level - overview of how it interacts with the scanner and participant.


2. [Project Structure](./Project-Structure.md)
> Specifics of the AutoNeuro folder hierarchy, key modules, how data flows through the system, where you can configure AutoNeuro settings. 


3. [Hardware Set‐up](./Hardware-Set‐up.md)
> Step-by-step systems-level guide to replicating the real-time system used in our pilot study. Scanner connection, experiment delivery. 


4. [Running AutoNeuro](./Running-AutoNeuro.md)
> Example of how to run AutoNeuro with the default configuration, and how to adapt AutoNeuro to your own experimental design, including where to insert task logic.

# Contact Us
Oli Sherwood: oliver.sherwood@kcl.ac.uk
David Haydock: d.haydock@ucl.ac.uk
