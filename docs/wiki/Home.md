<p align="center">
  <img src="https://github.com/Mimbero/AutoNeuro/blob/main/logo_wiki.png" alt="Wiki Logo" width="600">
</p>

# Welcome to the AutoNeuro wiki!
AutoNeuro is a system for real-time neuroadaptive fMRI analysis. The data is taken from the scanner in real-time, and following analysis, is used by AutoNeuro to change the experiment that is being delivered to the participant.

Because the neuroadaptive approach requires experiment presentation, image capture, preprocessing and analysis all in one ecosystem, we have opted not to make this a Python package that you'd install with pip. Instead, we provide a default set-up that operates in a modular system. This allows the system to be a framework for neuroadaptive experiment design that is flexible to different user goals.

We provide this wiki to explain the different modular parts of the system, and where they are situated in the code base. This allows you as the user to adjust the system to your needs, without having to dig through internal scripts.

# 📚 Wiki Contents

The wiki is divided into four sections:

1.  [AutoNeuro Design](./AutoNeuro's-Design)
> What AutoNeuro does at the most basic level - overview of how it interacts with the scanner and participant.


2. [Project Structure](./Project-Structure)
> Specifics of the AutoNeuro folder hierarchy, key modules, how data flows through the system, where you can configure AutoNeuro settings. 


3. [Hardware Set‐up](./Hardware-Set‐up)
> Step-by-step systems-level guide to replicating the real-time system used in our pilot study. Scanner connection, experiment delivery. 


4. [Running AutoNeuro](./Running-AutoNeuro)
> Example of how to run AutoNeuro with the default configuration, and how to adapt AutoNeuro to your own experimental design, including where to insert task logic.

# Contact Us
Oli Sherwood: oliver.sherwood@kcl.ac.uk
David Haydock: d.haydock@ucl.ac.uk