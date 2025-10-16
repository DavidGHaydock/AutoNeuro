"""
===============================================================
Pipeline: Core experiment orchestration class
===============================================================

This module defines the Pipeline class, which orchestrates the
entire real-time experiment flow. It manages data acquisition,
processing, block transitions, display updates, and experiment
lifecycle events.

It is organized into 5 main sections:

1. INITIALIZATION - Set up all managers, logging, and data sources
2. MAIN LOOP - Core run() method that controls experiment flow
3. DATA ACQUISITION - Methods for receiving and preprocessing data
4. BLOCK MANAGEMENT - Task/rest block transitions, metric calculation
5. UTILITIES - Saving results, cleanup, and support functions
"""

import os
import time
import json
import numpy as np
from typing import Optional
from multiprocessing.connection import wait
import pyglet

from core.data_structures import DataPoint

from managers.block_manager import BlockManager
from managers.task_manager import TaskManager
from managers.timing_manager import TimingManager

from processing.acquisition import DataAcquisition
from processing.metrics import MetricsCalculator
from processing.processing import FMRIProcessor

from presentation.presentation_manager import run_presentation_manager_process
from utils.error_handling import ErrorHandler
from multiprocessing import Pipe, Process

class Pipeline:
    """
    Main orchestration class for real-time experiments.

    Responsibilities:
    - Initialize acquisition, display, and task/metric managers
    - Acquire and preprocess data streams from scanner
    - Manage experimental blocks (burn-in, task, rest)
    - Compute metrics and communicate with the agent
    - Save all experiment results on completion
    """

    # =========================================================
    # 1. INITIALISATION
    # =========================================================

    def __init__(self, config, base_dir, experiment_manager, experiment_folder, task_space):

        self.config = config
        self.base_dir = base_dir
        self.experiment_manager = experiment_manager
        self.experiment_folder = experiment_folder
        self.task_space = task_space

        self.init_time = None
        self.conn1 = None
        self.next_task_name_chosen_by_agent: Optional[str] = None
        self.metric_from_prior_task: Optional[float] = None
        self.quit_requested = False

        # -----------------------------------------------------
        # Display initialisation (NEW: uses PresentationManager)
        # -----------------------------------------------------
        display = pyglet.canvas.get_display()
        screens = display.get_screens()
        screen = screens[config.screen_number]
        window_size = (screen.width, screen.height)

        # Setup pipes for PresentationManager process
        self._cmd_parent, self._cmd_child = Pipe()
        self._status_parent, self._status_child = Pipe()
        self._presentation_proc = Process(
            target=run_presentation_manager_process,
            args=(self._cmd_child, self._status_child, window_size, config)
        )
        self._presentation_proc.start()

        # Wait for process ready signal
        ready_msg = self._status_parent.recv()
        assert ready_msg["status"] == "ready"
        self.logger = experiment_manager.setup_logging_for_component("Pipeline", add_console_handler=True)
        self.logger.info("PresentationManager process started.")

        # -----------------------------------------------------
        # Logging and managers
        # -----------------------------------------------------
        self.data_logger = experiment_manager.setup_logging_for_component("DataDebug", add_console_handler=False)
        self.agent_logger = experiment_manager.setup_logging_for_component("AgentDecisions", add_console_handler=False)
        self.error_handler = ErrorHandler(self.logger)

        self.metrics = MetricsCalculator(config, experiment_manager=experiment_manager)

        self.task_manager = TaskManager(
            config,
            experiment_manager=experiment_manager,
            task_space=task_space
        )

        self.block_manager = BlockManager(
            config,
            metrics_calculator=self.metrics,
            presentation_manager_cmd_pipe=self._cmd_parent,
            presentation_manager_status_pipe=self._status_parent,
            experiment_manager=experiment_manager,
            task_space=task_space,
            logger=self.logger
        )
        self.timing_manager = TimingManager(config, self.logger)

        # -----------------------------------------------------
        # Data acquisition and preprocessing
        # -----------------------------------------------------
        self.preprocessor = FMRIProcessor(logger=self.data_logger)
        self.preproc_state = None

        if self.preprocessor:
            self.preprocessor.logger = self.data_logger
            if hasattr(self.preprocessor, 'error_handler') and self.preprocessor.error_handler:
                self.preprocessor.error_handler.logger = self.data_logger

        self.acquisition = DataAcquisition(
            self.config, logger=self.data_logger, experiment_manager=experiment_manager
        )

    # =========================================================
    # 1.1 INITIALISATION ROUTINE
    # =========================================================

    def initialise(self):
        """Initialize the full pipeline: connections, display, timing, and initial data point."""
        try:
            self.logger.info("\n=== Pipeline Initialization ===")
            start_time = time.time()

            self._log_experiment_configuration()
            self._validate_task_space()

            brain_connection = self._establish_brain_connection()
            if brain_connection is None:
                return None

            # get the first volume and do registrations etc for incoming vols
            reference_data = self._initialize_preprocessing(brain_connection)
            if reference_data is None:
                return None

            self._initialize_timing_system()

            if not self._start_display_system():
                return None

            initial_point = self._create_initial_data_point(reference_data)
            self._start_experiment_tracking()

            self.init_time = time.time() - start_time
            self.logger.info(f"Pipeline initialized successfully in {self.init_time:.2f}s")
            self.logger.info("===========================\n")

            return initial_point

        except Exception as e:
            self.error_handler.log_critical(e, "pipeline initialization")
            return None

    def _log_experiment_configuration(self):
        if self.experiment_manager:
            self.experiment_manager.log_experiment_info(self.config)
        self.logger.info(f"Mode: {self.config.modality} ({'offline' if self.config.offline_mode else 'online'})")
        self.logger.info(f"Task duration: {self.config.task_duration}s")
        self.logger.info(f"Rest duration: {self.config.rest_duration}s")

    def _validate_task_space(self):
        self.logger.info(f"Task space directory: {self.config.task_space_directory}")
        self.logger.info(f"Directory exists: {os.path.exists(self.config.task_space_directory)}")
        if os.path.exists(self.config.task_space_directory):
            for modality in os.listdir(self.config.task_space_directory):
                modality_path = os.path.join(self.config.task_space_directory, modality)
                if os.path.isdir(modality_path):
                    self.logger.info(f"Contents of {modality}: {os.listdir(modality_path)}")
        self.logger.info(f"Task space loaded: {bool(self.task_space)}")

    def _establish_brain_connection(self):
        self.logger.info("Establishing brain data connection...")
        brain = self.acquisition.establish_connection()
        if brain is None:
            self.error_handler.log_critical(ValueError("Failed to establish brain data connection"), "initialization")
            return None
        self.conn1 = self.acquisition.connection
        self.logger.info("Brain data connection established successfully")
        return brain

    def _initialize_preprocessing(self, brain_connection):
        self.logger.info("Initializing data preprocessing...")

        try:
            initial_volume, self.preproc_state = self.preprocessor.initialise(
                brain_connection,
                base_dir=self.base_dir,
                experiment_folder=self.experiment_manager.experiment_folder
            )
            return initial_volume

        except Exception as e:
            self.error_handler.log_critical(e, "preprocessing initialization")
            return None

    def _initialize_timing_system(self):
        self.logger.info("Initializing timing system...")
        self.timing_manager.initialize()
        self.logger.info("Timing system initialized successfully")

    def _start_display_system(self):
        self.logger.info("Starting display system...")
        # Already started in __init__, so just return True
        self.logger.info("Display system started successfully (PresentationManager)")
        return True

    def _create_initial_data_point(self, reference_data):
        self.logger.info("Creating initial data point...")
        preproc = self.preprocessor

        processed = preproc.preprocess(reference_data, self.preproc_state)

        return DataPoint(
            timestamp=self.timing_manager.start_time,
            data=processed,
            modality=self.config.modality
        )

    def _start_experiment_tracking(self):
        self.logger.info("Starting experiment tracking...")
        self.experiment_manager.start_experiment(self.config)
        self.logger.info("Experiment tracking started successfully")

    # =========================================================
    # 2. MAIN EXPERIMENT LOOP (USES STEPS 3 TO 5)
    # =========================================================

    def run(self):
        """Main experiment loop: acquire data, manage blocks, and control flow."""
        while time.time() < self.timing_manager.start_time + self.config.experiment_duration:
            try:
                # 1. Check for quit signals
                if self.quit_requested or self._check_quit_signal():
                    break

                # 2. Acquire next *preprocessed* data point
                data_point = self.get_next_data_point()
                if data_point is None:
                    continue

                processing_start = time.time()

                # 3. Handle burn-in if we're still in that period
                if self.timing_manager.in_burn_in_period():
                    self.handle_burn_in(data_point)
                    continue

                # 4. Process current block (task or rest)
                self.process_current_block(data_point)

                # 5. Timing + periodic health checks
                self.timing_manager.update_timing_stats(time.time() - processing_start)
                self._periodic_health_check()

            except Exception as e:
                self._handle_loop_error(e, data_point)

        # Experiment finished → save results
        self._save_experiment_results()

    # ---------------------------------------------------------
    # MAIN SUPPORT METHODS
    # ---------------------------------------------------------

    def _check_quit_signal(self) -> bool:
        """
        Check whether a quit signal has been received from the display system
        or other experiment components.
        """
        try:
            if self._status_parent and self._status_parent.poll():
                status = self._status_parent.recv()
                if status.get('status') == 'quit_requested':
                    self.logger.info("Quit signal received from PresentationManager.")
                    self.quit_requested = True
                    return True
        except Exception as e:
            self.logger.warning(f"Error checking quit signal: {e}")
        return False

    def _handle_loop_error(self, error: Exception, data_point: Optional[DataPoint]) -> None:
        """
        Handle errors during the main processing loop.
        Attempts to recover timing deviations if possible.
        """
        self.logger.error(f"Exception in main processing loop: {error}", exc_info=True)

        def recovery_action():
            if hasattr(self.timing_manager, 'handle_timing_deviation'):
                self.timing_manager.handle_timing_deviation(data_point)

        # Attempt recovery; if that fails, log and continue
        if not self.error_handler.handle_error(error, "main processing loop", recovery_action):
            self.logger.warning("Continuing to next iteration after failed recovery attempt.")

    def _periodic_health_check(self) -> None:
        """
        Perform periodic timing health checks every 50 data points.
        """
        if not hasattr(self, '_data_point_count'):
            self._data_point_count = 0
        self._data_point_count += 1

        if self._data_point_count % 50 == 0:
            current_block_type = self.block_manager.current_block.block_type if self.block_manager.current_block else "unknown"
            self.logger.info(
                f"Timing health check at data point {self._data_point_count} "
                f"(current block: {current_block_type})"
            )

            if not self.timing_manager.check_timing_health():
                self.logger.warning(
                    f"Timing health check failed at data point {self._data_point_count} "
                    f"(block: {current_block_type}) - potential system delays detected."
                )

    # =========================================================
    # 3. DATA ACQUISITION
    # =========================================================

    def get_next_data_point(self) -> Optional[DataPoint]:
        """Receive the next data sample from the scanner and preprocess it."""

        try:
            if wait([self.conn1], timeout=1.0):
                data_received = self.conn1.recv()
                if data_received is None:
                    return None

                processed = self.preprocessor.preprocess(
                    data_received,
                    self.preproc_state
                    )

                return DataPoint(timestamp=time.time(), data=processed, modality=self.config.modality)
            return None
        except Exception as e:
            self.error_handler.handle_error(e, "data point acquisition")
            return None

    # =========================================================
    # 4. BLOCK MANAGEMENT
    # =========================================================

    def handle_burn_in(self, data_point: DataPoint) -> None:
        """
        Manage the burn-in phase of the experiment.
        - Starts a 'burn-in' block if none exists.
        - Collects baseline data during this period.
        - Keeps the display neutral (handled by PresentationManager).
        """
        try:
            elapsed = time.time() - self.timing_manager.start_time
            self.logger.info(f"Burn-in: {elapsed:.2f}s / {self.config.burn_in_duration:.2f}s")

            if not self.block_manager.current_block:
                self.block_manager.start_new_block('burn-in', None)
                self.logger.info("Started burn-in block (no task presented)")

            if data_point is not None:
                self.block_manager.add_data_point(data_point)

        except Exception as e:
            self.error_handler.handle_error(e, "burn-in period handling")

    def process_current_block(self, data_point: DataPoint) -> None:
        """
        Main block-processing routine. Called on every data point.
        Responsible for:
          1. Transitioning from burn-in to first task.
          2. Adding data points to the current block.
          3. Checking block completion and triggering transitions.
        """
        try:
            current_block = self.block_manager.current_block

            # 1. Transition out of burn-in if needed
            if current_block and current_block.block_type == 'burn-in':
                self._start_first_task_block()

            # 2️. Add the incoming data point to the block
            if data_point is not None:
                self.block_manager.add_data_point(data_point)

            # 3️. If block duration is reached → complete it
            if self.block_manager.check_block_duration():
                self.complete_block()

        except Exception as e:
            self.error_handler.handle_error(e, "block processing")

    def complete_block(self) -> None:
        """
        Handle block completion:
          - Compute metrics
          - Save results
          - Transition to the next block (task ↔ rest)
        """
        try:
            completed_block = self.block_manager.current_block
            if completed_block is None:
                self.logger.error("Tried to complete a block, but no current_block exists.")
                return

            self.data_logger.debug(f"Completing block: {completed_block.block_type}")

            # 1️. Retrieve block data
            block_data = self.block_manager.get_block_data()

            # 2️. Compute metric (may include preprocessing)
            metric_value = self._finalize_block_metrics(block_data)

            # 3️. Record block result for experiment tracking
            self._record_block_result(completed_block, metric_value, block_data)

            # 4️. Transition based on block type
            if completed_block.block_type == 'task':
                self._transition_after_task_block(metric_value)
            elif completed_block.block_type == 'rest':
                self._transition_after_rest_block()
            else:
                self._recover_from_unexpected_block()

        except Exception as e:
            self.error_handler.handle_error(e, "block completion handling")
            # Fallback attempt: start a rest block to keep the experiment alive
            try:
                self.logger.error("Critical error during block completion. Attempting to start a rest block...")
                self.block_manager.start_new_block('rest', None)
            except Exception:
                self.logger.critical("Failed even to start fallback rest block.")

    # ---------------------------------------------------------
    # BLOCK SUPPORT METHODS
    # ---------------------------------------------------------

    def _start_first_task_block(self) -> None:
        """Transition from burn-in → first task block."""
        self._ensure_task_space_ready()
        task_name = self.task_manager.select_task(in_burning_phase=True)
        self.block_manager.start_new_block('task', task_name)
        self.logger.info(f"Transitioned from burn-in to first task: {task_name}")

    def _ensure_task_space_ready(self) -> None:
        """Check task space exists, and attempt to rebuild from JSON if missing."""
        if self.task_space:
            return

        self.logger.error("Task space is empty during transition from burn-in.")
        task_dir = self.config.task_space_directory
        self.logger.info(f"Task directory path: {task_dir}")
        self.logger.info(f"Directory exists: {os.path.exists(task_dir)}")

        # Try rebuilding from task_space_3d.json
        json_path = os.path.join(task_dir, "task_space_3d.json")
        if os.path.exists(json_path):
            self.logger.info("Attempting to rebuild task space from JSON...")
            with open(json_path, 'r') as f:
                self.task_space = json.load(f)

        if not self.task_space:
            raise ValueError("Task space is still empty after rebuild attempt.")

    def _finalize_block_metrics(self, block_data: Optional[np.ndarray]) -> float:
        """
        Preprocess block data if needed and compute the performance metric.
        Returns NaN if no valid data is available.
        """
        if block_data is None or block_data.size == 0:
            self.data_logger.warning("No data available for metric calculation.")
            return np.nan

        # Log raw stats
        self.data_logger.debug(f"Data shape: {block_data.shape}")
        self.data_logger.debug(f"Data mean: {np.mean(block_data):.4f}")
        self.data_logger.debug(f"Data std: {np.std(block_data):.4f}")

        # EEG block-level preprocessing
        preproc = self.preprocessor or self.config.preprocessor
        if self.config.modality.lower() == 'eeg':
            block_data = self._preprocess_eeg_block(block_data, preproc)

        # Compute the metric
        metric_value = self.metrics.compute_target_metric(block_data)
        self.data_logger.debug(f"Computed metric: {metric_value}")
        return metric_value

    def _preprocess_eeg_block(self, block_data: np.ndarray, preproc) -> np.ndarray:
        """Apply EEG-specific block-level preprocessing."""
        try:
            self.logger.info(f"Preprocessing EEG block data: {block_data.shape}")
            processed = preproc.preprocess(block_data, self.config)
            self.logger.info(f"EEG preprocessing complete: {processed.shape}")
            return processed
        except Exception as e:
            self.error_handler.handle_error(e, "EEG block-level preprocessing")
            self.logger.warning("Falling back to raw EEG data due to preprocessing error.")
            return block_data

    def _transition_after_task_block(self, metric_value: float) -> None:
        """Handle transition from TASK → REST."""
        completed_block = self.block_manager.current_block
        self.logger.info(f"Task '{completed_block.task_name}' finished with metric: {metric_value:.4f}")

        previous_metric = self.metric_from_prior_task
        try:
            self.next_task_name_chosen_by_agent = self.task_manager.select_task(
                in_burning_phase=False,
                previous_metric=previous_metric,
                completed_task_name=completed_block.task_name,
                completed_task_metric=metric_value
            )
            if self.next_task_name_chosen_by_agent is None:
                self.logger.error("TaskManager returned None; will choose a random task after rest.")
        except Exception as e:
            self.error_handler.handle_error(e, "next task selection")
            self.logger.warning("Falling back to random task after rest.")
            self.next_task_name_chosen_by_agent = None

        # Save metric for future decisions and start a rest block
        self.metric_from_prior_task = metric_value
        self.block_manager.start_new_block('rest', None)

    def _transition_after_rest_block(self) -> None:
        """Handle transition from REST → TASK."""
        self.logger.info("Rest block finished.")

        # Use pre-selected task if available, otherwise pick a random one
        task_to_start = self.next_task_name_chosen_by_agent or self.task_manager.select_task(in_burning_phase=True)
        if self.next_task_name_chosen_by_agent is None:
            self.agent_logger.warning("No task pre-selected by agent. Selecting random task.")

        self.block_manager.start_new_block('task', task_to_start)
        self.next_task_name_chosen_by_agent = None

    def _recover_from_unexpected_block(self) -> None:
        """Fallback recovery if block type is neither 'task' nor 'rest'."""
        current_block = self.block_manager.current_block
        self.logger.error(f"Unexpected block type: {current_block.block_type}. Starting a random task block.")
        task_name = self.task_manager.select_task(in_burning_phase=True)
        self.block_manager.start_new_block('task', task_name)

    def _record_block_result(self, completed_block, metric_value: float, block_data: Optional[np.ndarray]) -> None:
        """Record the results of a completed block into the experiment manager."""
        block_info = {
            'block_type': completed_block.block_type,
            'task_name': completed_block.task_name,
            'start_time': completed_block.start_time,
            'end_time': completed_block.end_time,
            'duration': completed_block.get_duration(),
            'metric': metric_value,
            'data_points_count': len(completed_block.data_points),
            'metadata': getattr(completed_block, 'metadata', {})
        }
        self.experiment_manager.add_block_result(block_info)
        self.logger.debug(f"Added block result: {completed_block.block_type}")

    # =========================================================
    # 5. UTILITIES
    # =========================================================

    def _save_experiment_results(self):
        """Save all experiment results when experiment finishes."""
        try:
            self.logger.info("Saving experiment results...")

            agent_history = self.task_manager.get_task_history() if hasattr(self, 'task_manager') else None
            final_timing_stats = self.timing_manager.get_timing_stats()
            self.logger.info(f"Final timing statistics: {final_timing_stats}")

            saved_files = self.experiment_manager.save_all_results(agent_history)
            if saved_files:
                self.logger.info("Experiment results saved successfully:")
                for file_type, file_path in saved_files.items():
                    if isinstance(file_path, list):
                        self.logger.info(f"  {file_type}: {len(file_path)} files")
                    else:
                        self.logger.info(f"  {file_type}: {file_path}")
            else:
                self.logger.warning("No experiment results were saved")

        except Exception as e:
            self.error_handler.handle_error(e, "saving experiment results")

    def cleanup(self):
        """Clean up pipeline resources."""
        try:
            self._save_experiment_results()

            # Shutdown PresentationManager process cleanly
            try:
                self._cmd_parent.send({"command": "shutdown"})
                self._presentation_proc.join(timeout=5)
            except Exception as e:
                self.logger.warning(f"Error shutting down PresentationManager: {e}")

            if hasattr(self, 'block_manager'):
                self.block_manager.cleanup()
            if hasattr(self, 'acquisition'):
                self.acquisition.cleanup()

            self.logger.info("Pipeline cleanup completed")
        except Exception as e:
            self.error_handler.handle_error(e, "pipeline cleanup")