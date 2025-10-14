#!/usr/bin/env python3
"""
Main script for real‐time processing.
Loads the configuration, initialises the pipeline, and runs it.....
"""

import os
import sys
from pathlib import Path
from typing import Optional
import warnings
import logging
# from psychopy import logging as psychopy_logging

# Configure warning filters
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*Conversion of an array with ndim > 0 to a scalar.*")
warnings.filterwarnings("ignore", message=".*alltrue.*")
warnings.filterwarnings("ignore", message=".*t of last frame.*")

# # Configure PsychoPy logging
# psychopy_logging.console.setLevel(logging.WARNING) #=Ignore...
# psychopy_logging.console.setLevel(logging.ERROR)  #=Panic...


# Custom warning handler
def warning_handler(message, category, filename, lineno, file=None, line=None):
    """Custom warning handler that logs to our logger."""
    if hasattr(warning_handler, 'logger'):
        warning_handler.logger.warning(f"{category.__name__}: {message}")
    else:
        warnings.showwarning(message, category, filename, lineno, file, line)

warnings.showwarning = warning_handler

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from core.config import load_config_from_file
from core.pipeline import Pipeline
from processing.acquisition import get_base_directory
from utils.logging_utils import LoggerSetup
from utils.error_handling import ErrorHandler
from utils.experiment_manager import ExperimentManager
from presentation.StimPresenter import StimPresenter
from time import strftime, time

class MainApplication:
    """
    MainApplication requires an experiment_manager for all logging. No fallback logger creation is allowed.
    """
    def __init__(self):
        self.base_dir = get_base_directory()
        # Initialize experiment manager first (this sets up logging)
        self.experiment_manager = ExperimentManager(self.base_dir)
        # Set up logger using the experiment manager
        self.logger = self.experiment_manager.setup_logging_for_component("MainApplication")
        self.error_handler = ErrorHandler(self.logger)
        self.config = None
        self.pipeline = None
        self.logger.info("MainApplication initialized")
        self.logger.info(f"Experiment ID: {self.experiment_manager.get_experiment_id()}")

    def initialize(self) -> bool:
        try:
            self.logger.info("Starting application initialization...")
            warning_handler.logger = self.logger
            # Load configuration
            self.config = load_config_from_file()
            if not self.config:
                raise ValueError("Failed to load configuration")
            self.logger.info("Configuration loaded successfully")
            
            # put the output results folder into the config
            self.config.experiment_folder = self.experiment_manager.experiment_folder
            
            # Load task space
            self.config.load_task_space()
            self.logger.info("Task space loaded successfully")
            # Initialize pipeline with experiment manager
            self.pipeline = Pipeline(self.config, self.base_dir, self.experiment_manager)
            if not self.pipeline:
                raise ValueError("Failed to initialize pipeline")
            self.logger.info("Pipeline initialized")
            return True
        except Exception as e:
            self.logger.error(f"Error in initialize: {str(e)}")
            self.error_handler.log_critical(e, "application initialization")
            return False

    def run(self) -> None:
        """Run the main application."""
        try:
            if not self.initialize():
                self.logger.error("Initialization failed, exiting...")
                return

            # Initialize pipeline and get initial volume
            initial_volume = self.pipeline.initialise()
            if initial_volume is None:
                raise ValueError("Failed to get initial volume")

            # Log initialization time if available
            if self.pipeline.init_time is not None:
                self.logger.info(f"Initial volume processed at: {self.pipeline.init_time:.3f}s")

            # Inform user about quit functionality
            print("\n" + "="*50)
            print("EXPERIMENT STARTED")
            print("Press 'Q' in the presentation window to quit")
            print("="*50 + "\n")

            # Run the pipeline
            self.pipeline.run()

        except Exception as e:
            self.error_handler.log_critical(e, "main execution")
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        """Cleanup resources."""
        try:
            if self.pipeline:
                self.pipeline.cleanup()
            self.logger.info("Application cleanup completed")
        except Exception as e:
            self.error_handler.log_critical(e, "cleanup")


def run_script():
    """Entry point for the script."""

    try:
        app = MainApplication()
        app.run()
    except Exception as e:
        # Use print for critical errors if logger is not available
        print(f"Critical error in run_script: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    run_script()
