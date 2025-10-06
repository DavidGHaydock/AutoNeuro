"""
Core Pipeline module that orchestrates the experiment flow using manager scripts.
"""

import time
from pathlib import Path
from datetime import datetime
from multiprocessing.connection import wait
import numpy as np
from typing import Optional
import os
import pyglet


from core.data_structures import Block, DataPoint
from managers.block_manager import BlockManager
from managers.task_manager import TaskManager
from managers.timing_manager import TimingManager

from processing.acquisition import DataAcquisition
from processing.metrics import MetricsCalculator
from processing.processing import FMRIProcessor, EEGProcessor
from presentation.persistent_window_manager import PersistentWindowManager
from utils.error_handling import ErrorHandler
from utils.logging_utils import LoggerSetup
from utils.experiment_manager import ExperimentManager


class Pipeline:
    """
    Pipeline requires an experiment_manager for all logging. No fallback logger creation is allowed.
    """
    def __init__(self, config, base_dir, experiment_manager):
        self.config = config
        self.base_dir = base_dir
        self.init_time = None
        self.conn1 = None
        self.next_task_name_chosen_by_agent: Optional[str] = None 
        self.metric_from_prior_task: Optional[float] = None
        self.quit_requested = False 
        
        self.experiment_manager = experiment_manager
        display = pyglet.canvas.get_display()
        screens = display.get_screens()
        # THIS NEEDS to be changed here and in the persistent window manager!!!
        screen = screens[0]
        window_size = (screen.width, screen.height)
        
        self.persistent_window_manager = PersistentWindowManager(window_size, config=self.config, experiment_manager=experiment_manager)
        
        # Set up loggers using experiment manager 
        # This could maybe be changed as is a bit convoluted - but works...
        self.logger = experiment_manager.setup_logging_for_component("Pipeline", add_console_handler=True)
        self.data_logger = experiment_manager.setup_logging_for_component("DataDebug", add_console_handler=False)
        self.agent_logger = experiment_manager.setup_logging_for_component("AgentDecisions", add_console_handler=False)
        self.error_handler = ErrorHandler(self.logger)
        self.metrics = MetricsCalculator(config, experiment_manager=experiment_manager)
        self.task_manager = TaskManager(config, experiment_manager=experiment_manager)
        self.block_manager = BlockManager(config, metrics_calculator=self.metrics, persistent_window_manager=self.persistent_window_manager, experiment_manager=experiment_manager)
        self.timing_manager = TimingManager(config, self.logger)
        
        if self.config.preprocessor:
            self.config.preprocessor.logger = self.data_logger 
            if hasattr(self.config.preprocessor, 'error_handler') and self.config.preprocessor.error_handler:
                self.config.preprocessor.error_handler.logger = self.data_logger 
        self.acquisition = DataAcquisition(self.config, logger=self.data_logger, experiment_manager=experiment_manager)

    def initialise(self):
        """Initialize the pipeline"""
        try:
            self.logger.info("\n=== Pipeline Initialization ===")
            
            # Log experiment information if experiment manager is available
            if self.experiment_manager:
                self.experiment_manager.log_experiment_info(self.config)
            
            self.logger.info(f"Mode: {self.config.modality} ({'offline' if self.config.offline_mode else 'online'})")
            self.logger.info(f"Task duration: {self.config.task_duration}s")
            self.logger.info(f"Rest duration: {self.config.rest_duration}s")
            
            # Add diagnostic logging for task space
            self.logger.info(f"Task space directory: {self.config.task_space_directory}")
            self.logger.info(f"Does directory exist? {os.path.exists(self.config.task_space_directory)}")
            
            # Check directory contents
            if os.path.exists(self.config.task_space_directory):
                top_level_contents = os.listdir(self.config.task_space_directory)
                self.logger.info(f"Top level contents: {top_level_contents}")
                
                # Checksubdirectories
                for modality in top_level_contents:
                    modality_path = os.path.join(self.config.task_space_directory, modality)
                    if os.path.isdir(modality_path):
                        self.logger.info(f"Contents of {modality}: {os.listdir(modality_path)}")
            
            self.logger.info(f"Task space empty? {not bool(self.config.task_space)}")
            
            start_time = time.time()
            
            brain = self.acquisition.establish_connection()
            if brain is None:
                self.error_handler.log_critical(ValueError("Failed to establish connection"), "initialization")
                return None
            
            self.conn1 = self.acquisition.connection
            
            reference_data = self.config.preprocessor.initialise(brain, self.base_dir, self.config)
            
            self.timing_manager.initialize()
            
            if not self.persistent_window_manager.start_persistent_window():
                self.logger.error("Failed to start persistent window manager")
                return None
            self.logger.info("Persistent window manager started")
            
            # ONLY preprocess fMRI reference data individually
            # EEG reference data will be preprocessed at the BLOCK LEVEL
            if self.config.modality.lower() == 'fmri':
                initial_processed = self.config.preprocessor.preprocess(reference_data, self.config)
                initial_point = DataPoint(
                    timestamp=self.timing_manager.start_time,
                    data=initial_processed,
                    modality=self.config.modality
                )
            else:
                # For EEG, store raw reference data and preprocess later at block level
                initial_processed = reference_data
                self.logger.debug(f"Storing raw EEG reference data for block-level preprocessing: {reference_data.shape}")
                initial_point = DataPoint(
                    timestamp=self.timing_manager.start_time,
                    data=initial_processed,
                    modality=self.config.modality
                )
            
            self.init_time = time.time() - start_time
            
            # Start experiment tracking
            self.experiment_manager.start_experiment(self.config)
            
            self.logger.info("Pipeline initialized successfully")
            self.logger.info("===========================\n")
            return initial_point
            
        except Exception as e:
            self.error_handler.log_critical(e, "pipeline initialization")
            return None

    def run(self):
        """Main processing loop"""
        while (time.time() < self.timing_manager.start_time + self.config.experiment_duration):
            try:
                # DIRECT CHECK - Likely Legacy TODO: Remove
                if self.quit_requested:
                    self.logger.info("Quit requested - stopping experiment")
                    break
                
                # Check for quit signal from persistent window manager
                if hasattr(self.persistent_window_manager, '_status_conn') and self.persistent_window_manager._status_conn:
                    if self.persistent_window_manager._status_conn.poll():
                        try:
                            status = self.persistent_window_manager._status_conn.recv()
                            if status.get('status') == 'quit_requested':
                                self.logger.info("Quit signal received from persistent window manager")
                                self.quit_requested = True
                                break
                        except Exception as e:
                            self.logger.debug(f"Error checking status connection: {e}")
                
                # Get and process data
                data_point = self._get_next_data_point()
                if data_point is None:
                    continue

                if self.timing_manager.in_burn_in_period():
                    self._handle_burn_in_period(data_point)
                    continue

                self._process_block(data_point)

            except Exception as e:
                def recovery_action():
                    self.timing_manager.handle_timing_deviation(data_point)
                
                if not self.error_handler.handle_error(e, "main processing loop", recovery_action):
                    self.logger.warning("Continuing to next iteration after failed recovery")
                continue
        
        # Save all results when experiment finishes
        self._save_experiment_results()

    def _get_next_data_point(self) -> DataPoint:
        """Get and process next data point"""
        try:
            if wait([self.conn1], timeout=1.0):
                data_received = self.conn1.recv()
                if data_received is None:
                    return None

                # Only preprocess fMRI data points individually
                # EEG data will be preprocessed at the block level
                # self.logger.debug(f"Modality check: {self.config.modality.lower()} == 'fmri'? {self.config.modality.lower() == 'fmri'}")
                if self.config.modality.lower() == 'fmri':
                    processed_data = self.config.preprocessor.preprocess(data_received, self.config)
                else:
                    # For EEG, store raw data and preprocess later at block level
                    processed_data = data_received
                
                return DataPoint(
                    timestamp=time.time(),
                    data=processed_data,
                    modality=self.config.modality
                )
            return None
            
        except Exception as e:
            self.error_handler.handle_error(e, "data point acquisition")
            return None

    def _handle_burn_in_period(self, data_point: DataPoint):
        """Handle burn-in period processing: start a 'burn-in' block with no task, display is idle/neutral."""
        try:
            current_time = time.time()
            self.logger.info(f"Burn-in: {current_time - self.timing_manager.start_time:.2f}s / {self.config.burn_in_duration:.2f}s")

            # Start a 'burn-in' block with no task if not already started
            if not self.block_manager.current_block:
                self.block_manager.start_new_block('burn-in', None)
                self.logger.info("Started burn-in block (no task presented)")

            # Collect baseline data if needed
            if data_point is not None:
                self.block_manager.add_data_point(data_point)
        except Exception as e:
            self.error_handler.handle_error(e, "burn-in period handling")

    def _process_block(self, data_point: DataPoint):
        """Process data point in current block"""
        try:
            # Check if we need to transition from burn-in
            if (self.block_manager.current_block and 
                self.block_manager.current_block.block_type == 'burn-in'):
                try:
                    if not self.config.task_space:
                        self.logger.error("Task space is empty during post-burn-in transition")                       
                        # diagnostics
                        task_dir = self.config.task_space_directory
                        self.logger.info(f"Task directory path: {task_dir}")
                        self.logger.info(f"Task directory exists: {os.path.exists(task_dir)}")
                        # try rebuild
                        self.logger.info("Final attempt to rebuild task space")
                        # Load task space from JSON file
                        json_path = os.path.join(self.config.task_space_directory, "task_space_3d.json")
                        if os.path.exists(json_path):
                            with open(json_path, 'r') as f:
                                import json
                                self.config.task_space = json.load(f)
                        # crit error
                        if not self.config.task_space:
                            raise ValueError("Cannot proceed: task space is empty after multiple rebuild attempts")
                    
                    task_name = self.task_manager.select_task(in_burning_phase=True)
                    self.block_manager.start_new_block('task', task_name)
                except Exception as e:
                    self.error_handler.handle_error(e, "post-burn-in task selection")
                    # Never back down, never give up, never surrender
                    raise e

            if data_point is not None:
                self.block_manager.add_data_point(data_point)

            # Check block completion - do this regardless of whether we have data
            if self.block_manager.check_block_duration():
                self._handle_block_completion()
                
        except Exception as e:
            self.error_handler.handle_error(e, "block processing")

    def _handle_block_completion(self):
        """Handle completion of current block and decide next steps."""
        try:
            completed_block = self.block_manager.current_block 
            if completed_block is None:
                 self.logger.error("Attempted to handle block completion, but current_block is None.")
                 return 

            block_data = self.block_manager.get_block_data()
            metric_value = np.nan 

            # --- Log Data Stats ---
            self.data_logger.debug(f"Handling completion for block type: {completed_block.block_type}")
            if block_data is not None and block_data.size > 0:
                 self.data_logger.debug(f"Data shape from get_block_data: {block_data.shape}")
                 self.data_logger.debug(f"Data mean from get_block_data: {np.mean(block_data):.4f}")
                 self.data_logger.debug(f"Data std dev from get_block_data: {np.std(block_data):.4f}")
                 

                 # --- EEG Block-Level Preprocessing ---
                ########################################################

                 if self.config.modality.lower() == 'eeg':
                     self.logger.info(f"Applying block-level preprocessing to EEG data: {block_data.shape}")
                     try:
                         processed_block_data = self.config.preprocessor.preprocess(block_data, self.config)
                         self.logger.info(f"EEG preprocessing completed: {processed_block_data.shape}")
                         # Use processed data for metric calculation
                         block_data = processed_block_data
                         self.data_logger.debug(f"Using processed EEG data for metrics: {block_data.shape}")
                     except Exception as e:
                         self.error_handler.handle_error(e, "EEG block-level preprocessing")
                         self.logger.warning("Using raw EEG data due to preprocessing error")
                 
                 # Log data stats just before metric calculation
                 self.data_logger.debug(f"Data shape for metric calc: {block_data.shape}")
                 self.data_logger.debug(f"Data mean for metric calc: {np.mean(block_data):.4f}")
                 self.data_logger.debug(f"Data std dev for metric calc: {np.std(block_data):.4f}")
                 metric_value = self.metrics.compute_target_metric(block_data)
            else:
                self.data_logger.warning("get_block_data() returned empty or None data. Skipping metric calc.")
            # --- End Log Data Stats ---

            # Update the completed block's metric in BlockManager
            self.block_manager.update_block_metric(metric_value)

            # Add block result to experiment manager
            self._add_block_to_experiment_manager(completed_block, metric_value, block_data)

            # --- Decide and Start Next Block ---
            if completed_block.block_type == 'task':
                # TASK just finished. Decide the *next* task, then start REST.
                self.logger.info(f"Task block '{completed_block.task_name}' finished with metric: {metric_value:.4f}")
                
                # Get info needed by the agent
                # Use the metric stored from the *prior* task block completion
                previous_task_metric_for_agent = self.metric_from_prior_task 
                completed_task_name = completed_block.task_name       
                completed_task_metric = metric_value # Metric for the task that just finished

                self.agent_logger.debug(f"Choosing next task AFTER this rest. Prev Task Metric (for agent): {previous_task_metric_for_agent}, Completed Task: {completed_task_name}, Completed Metric: {completed_task_metric}")

                try:
                    # Choose the task for *after* the upcoming rest using TaskManager
                    self.next_task_name_chosen_by_agent = self.task_manager.select_task(
                        in_burning_phase=False,
                        previous_metric=previous_task_metric_for_agent,
                        completed_task_name=completed_task_name,
                        completed_task_metric=completed_task_metric
                    )
                    if self.next_task_name_chosen_by_agent is None:
                         self.logger.error("TaskManager.select_task returned None unexpectedly, will select random after rest.")
                         # Keep self.next_task_name_chosen_by_agent as None

                except Exception as e:
                    self.error_handler.handle_error(e, "next task selection")
                    self.logger.warning("Error during task selection, will select random task after rest.")
                    self.next_task_name_chosen_by_agent = None # Explicitly set to None on error

                # IMPORTANT: update prior task metric
                self.metric_from_prior_task = metric_value 

                self.block_manager.start_new_block('rest', None)
                
            elif completed_block.block_type == 'rest':
                # REST just finished. Start the TASK chosen previously.
                self.logger.info(f"Rest block finished.")
                
                task_to_start = self.next_task_name_chosen_by_agent
                if task_to_start is None:
                    self.agent_logger.warning("No task pre-selected by agent (or error occurred), selecting random task.")
                    task_to_start = self.task_manager.select_task(in_burning_phase=True)

                # Start the chosen/random TASK block
                self.block_manager.start_new_block('task', task_to_start)
                self.next_task_name_chosen_by_agent = None # Clear the stored name

            else: # Should not happen after burn-in
                 self.logger.error(f"Unexpected block type completed: {completed_block.block_type}")
                 # Decide how to recover - maybe start a random task?
                 next_task_name = self.task_manager.select_task(in_burning_phase=True)
                 self.block_manager.start_new_block('task', next_task_name)

        except Exception as e:
            self.error_handler.handle_error(e, "block completion handling in Pipeline")
            try:
                 self.logger.error("Critical error in block completion, attempting to start a rest block.")
                 self.block_manager.start_new_block('rest', None)
            except:
                 self.logger.critical("Failed even to start fallback rest block.")

    def _add_block_to_experiment_manager(self, completed_block, metric_value: float, block_data: Optional[np.ndarray]):
        """Add completed block to experiment manager."""
        try:
            # Prepare block data for experiment manager
            block_data_dict = {
                'block_type': completed_block.block_type,
                'task_name': completed_block.task_name,
                'start_time': completed_block.start_time,
                'end_time': completed_block.end_time,
                'duration': completed_block.get_duration(),
                'metric': metric_value,
                'data_points_count': len(completed_block.data_points),
                'metadata': getattr(completed_block, 'metadata', {})
            }
            
            # Add to experiment manager
            self.experiment_manager.add_block_result(block_data_dict)
            self.logger.debug(f"Added block to experiment manager: {completed_block.block_type}")
            
        except Exception as e:
            self.error_handler.handle_error(e, "adding block to experiment manager")

    def _save_experiment_results(self):
        """Save all experiment results when experiment finishes."""
        try:
            self.logger.info("Saving experiment results...")
            
            # Get agent history if available
            agent_history = None
            if hasattr(self, 'task_manager') and self.task_manager:
                agent_history = self.task_manager.get_task_history()
            
            # Save all results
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
            # Save results if not already saved
            if hasattr(self, 'experiment_manager'):
                self._save_experiment_results()
            
            # Clean up managers
            if hasattr(self, 'block_manager'):
                self.block_manager.cleanup()
            
            if hasattr(self, 'persistent_window_manager'):
                self.persistent_window_manager.cleanup()
            
            if hasattr(self, 'acquisition'):
                self.acquisition.cleanup()
            
            self.logger.info("Pipeline cleanup completed")
            
        except Exception as e:
            self.error_handler.handle_error(e, "pipeline cleanup") 