#!/usr/bin/env python3
"""
===========================================================
Main entry point for real-time processing pipeline
===========================================================

This script:
1. Loads the experiment configuration.
2. Initializes the experiment manager (handles logging, metadata).
3. Sets up the real-time processing pipeline.
4. Runs the pipeline and manages lifecycle events.
"""

import os
import sys
import warnings

# ---------------------------------------------------------------------
# Warning handling configuration
# ---------------------------------------------------------------------
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*Conversion of an array with ndim > 0 to a scalar.*")
warnings.filterwarnings("ignore", message=".*alltrue.*")
warnings.filterwarnings("ignore", message=".*t of last frame.*")

def plain_warning_handler(message, category, filename, lineno, file=None, line=None):
    print(f"{category.__name__}: {message} (from {filename}:{lineno})")

warnings.showwarning = plain_warning_handler

_original_showwarning = warnings.showwarning

def warning_handler(message, category, filename, lineno, file=None, line=None):
    if hasattr(warning_handler, 'logger') and warning_handler.logger is not None:
        warning_handler.logger.warning(f"{category.__name__}: {message}")
    else:
        _original_showwarning(message, category, filename, lineno, file, line)

# ---------------------------------------------------------------------
# Add project root to sys.path for absolute imports
# ---------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

# ---------------------------------------------------------------------
# Import project modules
# ---------------------------------------------------------------------
from core.config import config
from core.pipeline import Pipeline
from utils.error_handling import ErrorHandler
from utils.experiment_manager import ExperimentManager

import json

def load_task_space(task_space_file):
    """
    Loads and returns the task space dictionary from a JSON file.
    """
    if not os.path.exists(task_space_file):
        raise FileNotFoundError(
            f"Task space JSON not found at: {task_space_file}\n"
            "Check that `task_space_file` is set correctly in your config."
        )
    with open(task_space_file, "r") as f:
        task_space = json.load(f)
    # Optional validation
    if "dimensions" not in task_space or "tasks" not in task_space:
        raise ValueError(
            f"Invalid task space JSON format in {task_space_file}.\n"
            "Expected top-level keys: 'dimensions' and 'tasks'."
        )
    print(
        f"Task space loaded from {task_space_file} "
        f"with {len(task_space['tasks'])} tasks "
        f"and {len(task_space['dimensions'])} dimensions."
    )
    return task_space

# ---------------------------------------------------------------------
# Main Application Class
# ---------------------------------------------------------------------
class MainApplication:
    """
    Main entry point for the real-time processing pipeline.

    Responsibilities:
    - Initialise logging and experiment metadata via ExperimentManager
    - Load and store configuration
    - Initialize and run the processing pipeline
    - Handle errors and clean up resources
    """

    def __init__(self):
        """Initialize core components and logging."""
        # Determine base directory for experiment data/output
        self.base_dir = config.base_dir

        # Initialise experiment manager first (sets up logging, IDs, etc.)
        self.experiment_manager = ExperimentManager(base_dir=self.base_dir,
                                                    verbosity=config.verbosity
                                                    )

        # Configure logger and error handler
        self.logger = self.experiment_manager.setup_logging_for_component("MainApplication")
        self.error_handler = ErrorHandler(self.logger)
        
        self.pipeline = None

        self.logger.info("MainApplication initialized")
        self.logger.info(f"Experiment ID: {self.experiment_manager.get_experiment_id()}")

    # -----------------------------------------------------------------
    # Initialisation phase
    # -----------------------------------------------------------------
    def initialize(self) -> bool:
        """
        Load configuration, initialise the pipeline, and prepare everything
        needed before the experiment starts.
        """
        try:
            self.logger.info("Starting application initialisation...")

            # Route Python warnings into our logger
            warning_handler.logger = self.logger

            # Step 1: Load experiment configuration (already imported as config)
            # Config is now read-only and not mutated.
            self.config = config
            if not self.config:
                raise ValueError("Failed to load configuration")
            self.logger.info("Configuration loaded successfully")

            # Step 2: Get experiment folder from ExperimentManager
            experiment_folder = self.experiment_manager.experiment_folder

            # Step 3: Load task space (stimulus design, etc.)
            task_space = load_task_space(self.config.task_space_file)
            self.logger.info("Task space loaded successfully")

            # Step 4: Initialize real-time processing pipeline
            # Pass config, experiment_folder, task_space explicitly
            self.pipeline = Pipeline(
                config=self.config,
                base_dir=self.base_dir,
                experiment_manager=self.experiment_manager,
                experiment_folder=experiment_folder,
                task_space=task_space
            )
            if not self.pipeline:
                raise ValueError("Failed to initialise pipeline")
            self.logger.info("Pipeline initialised successfully")

            return True

        except Exception as e:
            self.logger.error(f"Error during initialisation: {e}")
            self.error_handler.log_critical(e, "application initialisation")
            return False

    # -----------------------------------------------------------------
    # Execution phase
    # -----------------------------------------------------------------
    def run(self) -> None:
        """
        Run the real-time processing pipeline.
        Handles initialisation, execution, and cleanup.
        """
        try:
            # Initialise components
            if not self.initialize():
                self.logger.error("Initialisation failed. Exiting...")
                return

            # Initialise pipeline (no longer expect initial volume here)
            init_success = self.pipeline.initialise()
            if not init_success:
                raise ValueError("Pipeline initialisation failed")

            # Log the initialisation time if available
            if hasattr(self.pipeline, "init_time") and self.pipeline.init_time is not None:
                self.logger.info(f"Pipeline initialised at: {self.pipeline.init_time:.3f}s")

            # Inform the user that the experiment is live
            print("\n" + "=" * 50)
            print("   EXPERIMENT STARTED")
            print("   Press 'Q' in the presentation window to quit")
            print("=" * 50 + "\n")

            # Run the main pipeline loop (blocks until experiment ends)
            self.pipeline.run()

        except Exception as e:
            self.error_handler.log_critical(e, "main execution")
        finally:
            # Always perform cleanup, even on failure
            self.cleanup()

    # -----------------------------------------------------------------
    # Cleanup phase
    # -----------------------------------------------------------------
    def cleanup(self) -> None:
        """Clean up resources, stop acquisition, and finalise logs."""
        try:
            if self.pipeline:
                self.pipeline.cleanup()
            self.logger.info("Application cleanup completed successfully")
        except Exception as e:
            self.error_handler.log_critical(e, "cleanup")


# ---------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------
def run_script():
    """Entry point for the script."""
    try:
        app = MainApplication()
        app.run()
    except Exception as e:
        # Use print fallback if logger failed before initialization
        print(f"Critical error in run_script: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    run_script()