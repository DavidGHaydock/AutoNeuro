#!/usr/bin/env python3
"""
entry point for running the Automatic Neuroscientist.

This script will:
1. Load the configuration
2. Initialise the pipeline
3. Run the experiment

To modify settings, edit the config.py file in the autoNeuro/core directory.
"""

import argparse
import sys
import os

# Add the autoNeuro directory to the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
autoNeuro_dir = os.path.join(current_dir, 'autoNeuro')
sys.path.append(autoNeuro_dir)

_ap = argparse.ArgumentParser(description="Run AutoNeuro. Settings: core/config.py, optionally overlaid by --config.")
_ap.add_argument("--config", default=None, help="run config YAML/JSON (e.g. configs/demo_simulated.yaml)")
_args = _ap.parse_args()
if _args.config:
    os.environ["AUTONEURO_RUN_CONFIG"] = os.path.abspath(_args.config)

# Import and run the main application
from core.main import run_script


if __name__ == '__main__':

    print("""
             _    _ _______ ____  _   _ ______ _    _ _____   ____  
        /\  | |  | |__   __/ __ \| \ | |  ____| |  | |  __ \ / __ \ 
       /  \ | |  | |  | | | |  | |  \| | |__  | |  | | |__) | |  | |
      / /\ \| |  | |  | | | |  | | . ` |  __| | |  | |  _  /| |  | |
     / ____ \ |__| |  | | | |__| | |\  | |____| |__| | | \ \| |__| |
    /_/    \_\____/   |_|  \____/|_| \_|______|\____/|_|  \_\\____/ 
    """)
    
    print("Starting Automatic Neuroscientist Experiment...")
    print(f"Working directory: {os.getcwd()}")
    print(f"AutoNeuro directory: {autoNeuro_dir}")
    if _args.config:
        print(f"Run config: {_args.config}")
    run_script()
    