"""
BlockManager class responsible for handling experimental blocks.
This includes block transitions, duration checking, data collection, and task presentation.
"""

import time
import numpy as np
from typing import List, Optional, Dict, Any

from core.data_structures import Block, DataPoint
from presentation.StimPresenter import StimPresenter
from presentation.task_loader import TaskLoader
from presentation.persistent_window_manager import PersistentWindowManager
from utils.error_handling import ErrorHandler


class BlockManager:
    """
    BlockManager requires a logger or experiment_manager for logging. No fallback logger creation is allowed.

    Now requires task_space as an explicit argument.
    """

    def __init__(
        self,
        config,
        logger=None,
        metrics_calculator=None,
        persistent_window_manager=None,
        experiment_manager=None,
        task_space=None,
    ):
        self.config = config
        self.task_space = task_space  # <- explicit, do not use config.task_space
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

    # ============================================================
    # BLOCK LIFECYCLE
    # ============================================================

    def start_new_block(self, block_type: str, task_name: str = None) -> None:
        """Start a new block with non-blocking task presentation."""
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

            self.logger.info(f"\n=== Starting new {block_type} block ===")

            # -------------------------------------------------------------
            # Handle different block types
            # -------------------------------------------------------------

            # Handle burn-in block
            if block_type == 'burn-in':
                if self._persistent_window_manager:
                    burn_in_task = {'type': 'burn_in'}
                    window_size = getattr(self.config, 'window_size', (800, 600))
                    temp_presenter = StimPresenter(
                        window_size=window_size,
                        config=self.config,
                        experiment_manager=self.experiment_manager,
                        persistent_window_manager=self._persistent_window_manager
                    )
                    temp_presenter.present_task(burn_in_task)

                self.block_start_time = time.time()
                self.current_block.start_time = self.block_start_time

            # Handle rest block
            elif block_type == 'rest':
                if self._persistent_window_manager:
                    rest_task = {'type': 'rest'}
                    window_size = getattr(self.config, 'window_size', (800, 600))
                    temp_presenter = StimPresenter(
                        window_size=window_size,
                        config=self.config,
                        experiment_manager=self.experiment_manager,
                        persistent_window_manager=self._persistent_window_manager
                    )
                    temp_presenter.present_task(rest_task)

                self.block_start_time = time.time()
                self.current_block.start_time = self.block_start_time

            # Handle task block
            elif task_name:  # Task blocks
                self.logger.info(f"Task: {task_name}")
                try:
                    task_params = self._get_task_file_path(task_name)
                    if task_params:
                        if not hasattr(self.current_block, 'metadata'):
                            self.current_block.metadata = {}
                        self.current_block.metadata['task_params'] = task_params

                        window_size = getattr(self.config, 'window_size', (800, 600))
                        self._presenter = StimPresenter(
                            window_size=window_size,
                            config=self.config,
                            experiment_manager=self.experiment_manager,
                            persistent_window_manager=self._persistent_window_manager
                        )

                        self.logger.info(f"Starting task presentation for {task_name}...")
                        success = self._presenter.present_task(task_params)

                        if success:
                            max_wait_time = 10.0
                            start_wait = time.time()
                            while time.time() - start_wait < max_wait_time:
                                status = self._presenter.check_presentation_status()
                                if status in ('started', 'running'):
                                    self.logger.info("Task presentation initialized successfully")
                                    self.current_block.presentation_started = True
                                    self.block_start_time = time.time()
                                    self.current_block.start_time = self.block_start_time
                                    break
                                elif status == 'failed':
                                    self.error_handler.log_warning(f"Task presentation failed to initialize for {task_name}")
                                    break
                                time.sleep(0.1)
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

    # ============================================================
    # BLOCK DURATION CHECKING
    # ============================================================

    def check_block_duration(self) -> bool:
        """Check if current block has reached its target duration."""
        try:
            if not self.current_block or not self.block_start_time:
                return False

            time_elapsed = time.time() - self.block_start_time

            # Safely get task_params, fallback to {}
            task_params = self.current_block.metadata.get("task_params", {}) if self.current_block.metadata else {}
            
            if self.current_block.block_type == "task": # TODO: add task_params to metadata files for reading from
                # Attempt to extract from task_params, fallback to other metadata keys or sensible defaults
                stimulus_durations = task_params.get("stimulus_durations")
                isis = task_params.get("inter_stimulus_intervals")
                # If not in task_params, try the block metadata directly (for legacy support)
                if stimulus_durations is None:
                    stimulus_durations = self.current_block.metadata.get("stimulus_durations", [])
                if isis is None:
                    isis = self.current_block.metadata.get("inter_stimulus_intervals", [])
            
                if stimulus_durations and isis:
                    expected_duration = sum(stimulus_durations) + sum(isis)
                    expected_points = len(stimulus_durations)
                    self.logger.info(
                        f"Derived block duration from stimuli: {expected_duration:.2f}s "
                        f"({expected_points} stimuli)"
                    )
                else:
                    # fallback to config or generic values if nothing is found
                    expected_duration = task_params.get("task_duration") \
                        or self.current_block.metadata.get("task_duration") \
                        or getattr(self.config, "task_duration", 90.0)
                    expected_points = task_params.get("expected_points_task") \
                        or self.current_block.metadata.get("expected_points_task") \
                        or 60  # or any sensible default
                    self.logger.info(
                        f"Block duration fell back to task_duration {expected_duration})"
                    )

            elif self.current_block.block_type == "rest":
                expected_duration = task_params.get("rest_duration") \
                    or self.current_block.metadata.get("rest_duration") \
                    or getattr(self.config, "rest_duration", 30.0)
                expected_points = task_params.get("expected_points_rest") \
                    or self.current_block.metadata.get("expected_points_rest") \
                    or getattr(self.config, "points_per_rest", 0)
            else:
                expected_duration = getattr(self.config, "burn_in_duration", 8.0)
                expected_points = 0
            
            # Now you can safely use expected_duration and expected_points
            time_criterion = time_elapsed >= expected_duration
            points_received = len(self.current_block.data_points)
            data_criterion = points_received >= expected_points

            # -------------------------------------------------------------
            # Presentation criterion (task blocks)
            # -------------------------------------------------------------
            presentation_criterion = True
            if self.current_block.block_type == 'task' and hasattr(self, '_presenter') and self._presenter is not None:
                presentation_status = self._presenter.check_presentation_status()

                if presentation_status == 'failed':
                    self.logger.error("Task presentation failed")
                    return True
                elif presentation_status == 'quit_requested':
                    self.logger.info("Quit requested during presentation")
                    return True
                elif presentation_status == 'spacebar_pressed':
                    print("*** RECEIVED BUTTON PRESS ***")
                    self.logger.info("Button pressed during presentation")
                    if hasattr(self._presenter, '_feedback_handler') and self._presenter._feedback_handler:
                        try:
                            response_type = self._presenter._feedback_handler.handle_button_press('SPACE')
                            self.logger.info(f"Feedback handler processed button press: {response_type}")
                        except Exception as e:
                            self.logger.error(f"Error processing button press in feedback handler: {e}")
                elif presentation_status == 'running':
                    presentation_criterion = False
                elif presentation_status == 'completed':
                    presentation_criterion = True
                    self.current_block.presentation_started = True
                else:
                    self.logger.warning(f"Unknown presentation status: {presentation_status}")

            # -------------------------------------------------------------
            # Verbose status updates (optional)
            # -------------------------------------------------------------
            if not hasattr(self, '_last_print_time') or time.time() - self._last_print_time >= 0.5:
                status_msg = f"\rBlock timing check - Time: {time_elapsed:.2f}/{expected_duration:.2f}s [{'✓' if time_criterion else '×'}], "
                status_msg += f"Points: {points_received}/{expected_points} [{'✓' if data_criterion else '×'}]"
                if self.current_block.block_type == 'task':
                    status_msg += f", Presentation: [{'✓' if presentation_criterion else '×'}]"
                print(status_msg, end='', flush=True)
                self._last_print_time = time.time()

            # -------------------------------------------------------------
            # Final decision
            # -------------------------------------------------------------
            if time_criterion and data_criterion and presentation_criterion:
                print()
                if self.current_block.block_type == 'task' and hasattr(self, '_presenter') and self._presenter:
                    if hasattr(self._presenter, '_feedback_handler') and self._presenter._feedback_handler:
                        comprehensive_feedback = self._presenter._feedback_handler.get_comprehensive_feedback_dict()
                        if comprehensive_feedback:
                            self.logger.info(f"Comprehensive task feedback received: {comprehensive_feedback}")
                            if not hasattr(self.current_block, 'metadata'):
                                self.current_block.metadata = {}
                            self.current_block.metadata['feedback'] = comprehensive_feedback
                            self.current_block.feedback_collected = True

                return True

            return False

        except Exception as e:
            self.error_handler.handle_error(e, "block duration check")
            return False

    # ============================================================
    # DATA & METRICS
    # ============================================================

    def add_data_point(self, data_point: DataPoint) -> None:
        """Add a data point to the current block."""
        try:
            if self.current_block and self.current_block.block_type != 'burn-in':
                self.current_block.add_data_point(data_point)
        except Exception as e:
            self.error_handler.handle_error(e, "data point addition")

    def get_block_data(self) -> Optional[np.ndarray]:
        """Get all data points from current block."""
        try:
            if self.current_block and self.current_block.data_points:
                if self.config.modality.lower() == 'eeg':
                    concatenated = np.concatenate([dp.data for dp in self.current_block.data_points], axis=1)
                    return concatenated.T
                else:
                    return np.stack([dp.data for dp in self.current_block.data_points])
            return None
        except Exception as e:
            self.error_handler.handle_error(e, "block data retrieval")
            return None

    # ============================================================
    # LOGGING & HISTORY
    # ============================================================

    def get_block_history(self) -> List[Dict[str, Any]]:
        """Return history of all completed blocks."""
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
        """Log completion of current block."""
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

    # ============================================================
    # HELPERS
    # ============================================================

    def _get_task_file_path(self, task_name: str) -> Optional[Dict[str, Any]]:
        """Get task parameters for a given task name using pre-generated tasks only."""
        try:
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
        """Clean up resources."""
        try:
            if hasattr(self, '_presenter') and self._presenter:
                self._presenter.cleanup()
        except Exception as e:
            self.error_handler.handle_error(e, "block manager cleanup")
