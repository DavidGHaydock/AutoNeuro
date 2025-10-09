"""
BlockManager class responsible for handling experimental blocks.
This includes block transitions, duration checking, data collection, and task presentation.
"""

import time
import os
import numpy as np
import random
from typing import List, Optional, Dict, Any
from core.data_structures import Block, DataPoint
from presentation.StimPresenter import StimPresenter
from presentation.task_loader import TaskLoader
from presentation.persistent_window_manager import PersistentWindowManager
from utils.error_handling import ErrorHandler

class BlockManager:
    """
    BlockManager requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self, config, logger=None, metrics_calculator=None, persistent_window_manager=None, experiment_manager=None):
        self.config = config
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("BlockManager")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("BlockManager requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        self.metrics = metrics_calculator
        self.experiment_manager = experiment_manager
        self.task_loader = TaskLoader(config, self.logger, experiment_manager=experiment_manager)
        self._persistent_window_manager = persistent_window_manager
        self.blocks: List[Block] = []
        self.current_block: Optional[Block] = None
        self.block_start_time: Optional[float] = None
        self._presenter = None

    def start_new_block(self, block_type: str, task_name: str = None) -> None:
        """Start a new block with non-blocking task presentation"""
        try:
            # -------------------------------------------------------------
            # Cleanup existing presenter if it exists
            # -------------------------------------------------------------
            if hasattr(self, '_presenter') and self._presenter:
                self._presenter.cleanup()
            
            if self.current_block:
                self.current_block.end_time = time.time()
                self._log_block_completion()
                self.blocks.append(self.current_block)
            
            # -------------------------------------------------------------
            # Create new block
            # -------------------------------------------------------------
            self.current_block = Block(
                block_type=block_type,
                task_name=task_name,
                start_time=None  # set after stimulus initialization
            )
            
            # Reset presentation flags
            self._presentation_started = False
            self._presentation_completed = False
            
            # Log and present task
            self.logger.info(f"\n=== Starting new {block_type} block ===")
            
            # -------------------------------------------------------------
            # Handle different block types
            # -------------------------------------------------------------
            

            # Handle burn-in block
            # -------------------------------------------------------------
            if block_type == 'burn-in':
                if self._persistent_window_manager:
                    # Create a simple burn-in block
                    burn_in_task = {
                        'type': 'burn_in'
                    }
                    window_size = getattr(self.config, 'window_size', (800, 600))
                    temp_presenter = StimPresenter(
                        window_size=window_size,
                        config=self.config,
                        experiment_manager=self.experiment_manager,
                        persistent_window_manager=self._persistent_window_manager
                    )
                    # present burn-in task via StimPresenter
                    temp_presenter.present_task(burn_in_task)

                self.block_start_time = time.time()
                self.current_block.start_time = self.block_start_time
            

            # Handle rest block
            # -------------------------------------------------------------
            elif block_type == 'rest':
                if self._persistent_window_manager:
                    # Create a simple rest task and use StimPresenter
                    rest_task = {
                        'type': 'rest'
                    }
                    window_size = getattr(self.config, 'window_size', (800, 600))
                    temp_presenter = StimPresenter(
                        window_size=window_size,
                        config=self.config,
                        experiment_manager=self.experiment_manager,
                        persistent_window_manager=self._persistent_window_manager
                    )

                    # present rest task via StimPresenter
                    temp_presenter.present_task(rest_task)

                self.block_start_time = time.time()
                self.current_block.start_time = self.block_start_time
            

            # Handle task block
            # -------------------------------------------------------------
            elif task_name:  # Task blocks
                self.logger.info(f"Task: {task_name}")
                try:
                    # Load task and get task parameters
                    # -------------------------------------------------------------
                    task_params = self._get_task_file_path(task_name)
                    
                    if task_params:
                        # Store task parameters in block metadata for post-hoc analysis
                        if not hasattr(self.current_block, 'metadata'):
                            self.current_block.metadata = {}
                        self.current_block.metadata['task_params'] = task_params
                        
                        window_size = getattr(self.config, 'window_size', (800, 600))
                        self._presenter = StimPresenter(
                            window_size=window_size, 
                            config=self.config,
                            experiment_manager=self.experiment_manager,
                            persistent_window_manager=self._persistent_window_manager  # NEW: Pass manager
                        )
                        
                        # Start task presentation and wait for initialization
                        self.logger.info(f"Starting task presentation for {task_name}...")
                        success = self._presenter.present_task(task_params)
                        
                        if success:
                            # Wait for presentation to be ready
                            max_wait_time = 10.0  # Maximum time to wait for initialization
                            start_wait = time.time()
                            while time.time() - start_wait < max_wait_time:
                                status = self._presenter.check_presentation_status()
                                if status == 'started':
                                    self.logger.info("Task presentation initialized successfully")
                                    self._presentation_started = True
                                    self.current_block.presentation_started = True
                                    self.block_start_time = time.time()
                                    self.current_block.start_time = self.block_start_time
                                    break
                                elif status == 'failed':
                                    self.error_handler.log_warning(f"Task presentation failed to initialize for {task_name}")
                                    break
                                elif status == 'running':
                                    self.logger.info("Task presentation is running")
                                    self._presentation_started = True
                                    self.current_block.presentation_started = True
                                    self.block_start_time = time.time()
                                    self.current_block.start_time = self.block_start_time
                                    break
                                time.sleep(0.1)  # Small delay - this is a hack
                            else:
                                self.error_handler.log_warning(f"Task presentation initialization timed out for {task_name}")
                        else:
                            self.error_handler.log_warning(f"Task presentation failed to start for {task_name}")
                    else:
                        self.error_handler.log_warning(f"Could not find task parameters for {task_name}")
                except Exception as e:
                    self.error_handler.handle_error(e, "task presentation")
            
            self.logger.info("=====================================")
            
        except Exception as e:
            self.error_handler.handle_error(e, "block start")

    def check_block_duration(self) -> bool:
        """Check if current block has reached its target duration"""
        try:

            # Check if current block and block start time are set
            # -------------------------------------------------------------
            if not self.current_block or not self.block_start_time:
                return False
            

            # Time criterion check
            # -------------------------------------------------------------
            # Determines expected duration of the block based on the block type and values in the config
            
            time_elapsed = time.time() - self.block_start_time
            expected_duration = (self.config.task_duration 
                               if self.current_block.block_type == 'task' 
                               else self.config.rest_duration)
            time_criterion = time_elapsed >= expected_duration
            
            # Data criterion check
            # -------------------------------------------------------------
            # Determines expected number of data points based on the block type and values in the config (and based on modality)
            
            points_received = len(self.current_block.data_points)
            expected_points = (self.config.points_per_task 
                             if self.current_block.block_type == 'task'
                             else self.config.points_per_rest)
            data_criterion = points_received >= expected_points

            # For TASK blocks, check presentation status
            # -------------------------------------------------------------

            presentation_criterion = True # assume true for non-task blocks

            if self.current_block.block_type == 'task' and hasattr(self, '_presenter') and self._presenter is not None:
                
                presentation_status = self._presenter.check_presentation_status() # check presentation status via StimPresenter
                
                # IF 'failed' or 'quit_requested' requested quit immediately
                if presentation_status == 'failed':
                    self.logger.error("Task presentation failed")
                    return True 
                elif presentation_status == 'quit_requested':
                    self.logger.info("Quit requested during presentation")
                    return True
                
                # Handle user response, continue with the block
                elif presentation_status == 'spacebar_pressed':
                    print("*** RECEIVED BUTTON PRESS ***")  # Direct print for debugging
                    self.logger.info("Button 6 pressed during presentation")
                    
                    if hasattr(self._presenter, '_feedback_handler') and self._presenter._feedback_handler:
                        try:
                            response_type = self._presenter._feedback_handler.handle_button_press('SPACE')  # Keep SPACE for compatibility
                            self.logger.info(f"Feedback handler processed button press: {response_type}")
                        except Exception as e:
                            self.logger.error(f"Error processing button press in feedback handler: {e}")
                    else:
                        self.logger.warning("No feedback handler available for button press")
                        print("*** NO FEEDBACK HANDLER AVAILABLE ***")  # Direct print for debugging
                    
                # Handle 'running presentation' criterion
                elif presentation_status == 'running':
                    presentation_criterion = False 
                elif presentation_status == 'completed':
                    presentation_criterion = True
                    self.current_block.presentation_started = True
                else:
                    self.logger.warning(f"Unknown presentation status: {presentation_status}")


            # Display status updates to console (remove for less verbose output - not recommended ;))
            # -------------------------------------------------------------
            if not hasattr(self, '_last_print_time') or time.time() - self._last_print_time >= 0.5:
                status_msg = f"\rBlock timing check - Time: {time_elapsed:.2f}/{expected_duration:.2f}s [{'✓' if time_criterion else '×'}], "
                status_msg += f"Points: {points_received}/{expected_points} [{'✓' if data_criterion else '×'}]"
                
                # Add presentation status for task blocks
                if self.current_block.block_type == 'task':
                    status_msg += f", Presentation: [{'✓' if presentation_criterion else '×'}]"
                
                print(status_msg, end='', flush=True)
                self._last_print_time = time.time()
            
            # -------------------------------------------------------------
            # FINAL DECISION - all criteria met for block to end
            # -------------------------------------------------------------
            if time_criterion and data_criterion and presentation_criterion:
                print()  # New line when complete

                # Get comprehensive feedback from FeedbackHandler if available
                # -------------------------------------------------------------
                if self.current_block.block_type == 'task' and hasattr(self, '_presenter') and self._presenter:
                    # Get comprehensive feedback from FeedbackHandler if available
                    if hasattr(self._presenter, '_feedback_handler') and self._presenter._feedback_handler:
                        comprehensive_feedback = self._presenter._feedback_handler.get_comprehensive_feedback_dict()
                        if comprehensive_feedback:
                            self.logger.info(f"Comprehensive task feedback received: {comprehensive_feedback}")
                            # Store comprehensive feedback in block metadata
                            if not hasattr(self.current_block, 'metadata'):
                                self.current_block.metadata = {}
                            self.current_block.metadata['feedback'] = comprehensive_feedback
                            self.current_block.feedback_collected = True
                
                return True
                
            return False
            
        except Exception as e:
            self.error_handler.handle_error(e, "block duration check")
            return False

    # -------------------------------------------------------------
    
    def add_data_point(self, data_point: DataPoint) -> None:
        """Add a data point to the current block"""
        try:
            if self.current_block and self.current_block.block_type != 'burn-in':
                self.current_block.add_data_point(data_point)
        except Exception as e:
            self.error_handler.handle_error(e, "data point addition")

    def update_block_metric(self, metric: float) -> None:
        """Update the metric for the current block"""
        try:
            if self.current_block:
                self.current_block.metric = metric
                if self.current_block.block_type == 'task':
                    self.last_metric = metric
                    self.logger.debug(f"Updated last_metric to: {metric:.4f} after task block")
                else:
                    self.logger.debug(f"Not updating last_metric after rest block (current metric: {metric:.4f})")
        except Exception as e:
            self.error_handler.handle_error(e, "metric update")

    def get_block_data(self) -> Optional[np.ndarray]:
        """Get all data points from current block"""
        try:
            if self.current_block and self.current_block.data_points:
                # Handle different modalities differently
                if self.config.modality.lower() == 'eeg':
                    # For EEG: concatenate time series to create continuous data
                    # Each data point is (channels, samples), concatenate along time axis
                    # Then transpose to match fMRI format: (timepoints, channels)
                    concatenated = np.concatenate([dp.data for dp in self.current_block.data_points], axis=1)
                    return concatenated.T  # Transpose to (timepoints, channels)
                else:
                    # For fMRI: stack volumes to create time series of volumes
                    # Each data point is a 3D volume, stack along time axis
                    return np.stack([dp.data for dp in self.current_block.data_points])
            return None
        except Exception as e:
            self.error_handler.handle_error(e, "block data retrieval")
            return None

    def get_block_history(self) -> List[Dict[str, Any]]:
        """Return history of all completed blocks"""
        try:
            return [
                {
                    'block_type': block.block_type,
                    'task_name': block.task_name,
                    'start_time': block.start_time,
                    'end_time': block.end_time,
                    'metric': block.metric,
                    'duration': block.get_duration(),
                    'metadata': getattr(block, 'metadata', {})
                }
                for block in self.blocks
            ]
        except Exception as e:
            self.error_handler.handle_error(e, "block history retrieval")
            return []

    def _log_block_completion(self) -> None:
        """Log completion of current block"""
        try:
            duration = self.current_block.get_duration()
            self.logger.info(f"\n=== Completed {self.current_block.block_type} block ===")
            self.logger.info(f"Duration: {duration:.2f}s")
            if self.current_block.metric is not None:
                self.logger.info(f"Metric value: {self.current_block.metric:.3f}")
                
            metadata = getattr(self.current_block, 'metadata', {})
            if metadata and 'feedback' in metadata:
                feedback = metadata['feedback']
                if isinstance(feedback, dict) and 'value' in feedback:
                    response_time = feedback.get('response_time')
                    if response_time is not None:
                        self.logger.info(f"Feedback: {feedback['value']} (response time: {response_time:.2f}s)")
                    else:
                        self.logger.info(f"Feedback: {feedback['value']} (response time: unknown)")
                
            self.logger.info("=====================================")
        except Exception as e:
            self.error_handler.handle_error(e, "block completion logging")


# -------------------------------------------------------------
# Helper methods
# -------------------------------------------------------------

    def _get_task_file_path(self, task_name: str) -> Optional[Dict[str, Any]]:
        """Get task parameters for a given task name using pre-generated tasks only 
        THIS is basically just a wrapper for the task_loader.load_task method."""
        try:
            # Only use pre-generated tasks
            task_data = self.task_loader.load_task(task_name)
            if task_data:
                self.logger.info(f"Loaded pre-generated task: {task_name}")
                return task_data
            else:
                self.logger.error(f"No pre-generated variants found for task: {task_name}. Skipping this task.")
                return None
        except Exception as e:
            self.error_handler.handle_error(e, "task parameter resolution")
            return None

    def cleanup(self):
        """Clean up resources"""
        try:
            if hasattr(self, '_presenter') and self._presenter:
                self._presenter.cleanup()
        except Exception as e:
            self.error_handler.handle_error(e, "block manager cleanup")