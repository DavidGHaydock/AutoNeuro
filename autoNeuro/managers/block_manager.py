"""
BlockManager class responsible for handling experimental blocks.
This includes block transitions, duration checking, data collection, and task presentation.
"""

import os
import time
import numpy as np
from typing import List, Optional, Dict, Any

from core.data_structures import Block, DataPoint
from presentation.task_loader import TaskLoader
from utils.error_handling import ErrorHandler


class BlockManager:
    """
    BlockManager requires a logger or experiment_manager for logging. No fallback logger creation is allowed.

    Requires task_space as an explicit argument.
    """

    def __init__(
        self,
        config,
        logger=None,
        metrics_calculator=None,
        presentation_manager_cmd_pipe=None,
        presentation_manager_status_pipe=None,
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
        self.blocks: List[Block] = []
        self.current_block: Optional[Block] = None
        self.block_start_time: Optional[float] = None

        # PresentationManager pipes (should be passed from pipeline)
        self._presentation_manager_cmd_pipe = presentation_manager_cmd_pipe
        self._presentation_manager_status_pipe = presentation_manager_status_pipe

    # ============================================================
    # BLOCK LIFECYCLE
    # ============================================================

    def start_new_block(self, block_type: str, task_name: str = None) -> None:
        """Start a new block and present using PresentationManager."""
        try:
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

            # Handle dummy data 
            if block_type == 'dummy_data':
                
                duration = getattr(self.config, 'n_dummy_seconds', 8)

                plan = [{'type': 'dummy_data', 'duration': duration, 'text': "Preparing experiment..."}]
                self._send_presentation_plan(plan)
                self.block_start_time = time.time()
                self.current_block.start_time = self.block_start_time

            # Handle rest block
            elif block_type == 'rest':
                
                duration = getattr(self.config, 'between_task_wait_s', 5.0)
                
                plan = [{'type': 'rest', 'duration': duration, 'instructions': "Rest Block. Please keep your eyes open and stay still."}]
                self._send_presentation_plan(plan)
                self.block_start_time = time.time()
                self.current_block.start_time = self.block_start_time

            # Handle task block
            elif task_name:  # Task blocks
                self.logger.info(f"Task: {task_name}")
                try:
                    metadata = self._get_task_file_path(task_name)
                    
                    
                    if metadata:
                        self.current_block.metadata = metadata
                        plan, block_duration = self._build_plan_from_task_params(metadata)
                        
                        duration = block_duration
                        
                        self._send_presentation_plan(plan)

                        self.block_start_time = time.time()
                        self.current_block.start_time = self.block_start_time
                        self.current_block.presentation_started = True
                    else:
                        self.error_handler.log_warning(f"Could not find task parameters for {task_name}")
                except Exception as e:
                    self.error_handler.handle_error(e, "task presentation")\
            
            if duration is not None:
                expected_TRs = int(np.ceil(duration / self.config.tr_in_seconds))
                self.current_block.expected_volumes = expected_TRs
                self.logger.info(f"Expecting ~{expected_TRs} volumes for this {block_type} block.")

            self.logger.info("=====================================")

        except Exception as e:
            self.error_handler.handle_error(e, "block start")

    def _send_presentation_plan(self, plan: list):
        """Send a presentation plan to PresentationManager and wait for 'running' status."""
        if not self._presentation_manager_cmd_pipe or not self._presentation_manager_status_pipe:
            self.logger.warning("PresentationManager pipes not set, cannot send plan.")
            return

        self._presentation_manager_cmd_pipe.send({"command": "execute_presentation_plan", "data": plan})

        # Wait for confirmation (non-blocking, but with timeout)
        start_wait = time.time()

        while time.time() - start_wait < self.config.max_wait_time:
            if self._presentation_manager_status_pipe.poll():
                status = self._presentation_manager_status_pipe.recv()
                if status.get('status') == 'running':
                    self.logger.info("PresentationManager started presentation plan.")
                    break
                elif status.get('status') in ('failed', 'quit_requested'):
                    self.logger.error(f"PresentationManager failed or quit: {status}")
                    break
            time.sleep(0.1)
        else:
            self.logger.warning("PresentationManager did not confirm start within timeout.")


    def _build_plan_from_task_params(self, metadata: dict) -> list:
        

        plan = []
        
        task_params = metadata.get('task_params', {})
        
        stim_dur_sequence = task_params["stim_dur_sequence"]
        isi_sequence = task_params["isi_sequence"]
        
        stimulus_files = metadata.get('stimulus_files', [])
        sequence = metadata.get('sequence', [])
        
        base_tasks_dir = os.path.join(self.config.base_dir, 'tasks')
        
        total_duration = 0.0 # accumulate total task duration
        
        if metadata.get("type") == "visual":
            for i, file_path in enumerate(stimulus_files):
                
                abs_path = os.path.join(base_tasks_dir, file_path)
                with open(abs_path, 'rb') as f:
                    data = f.read()
                    
                stim_dur = stim_dur_sequence[i] if i < len(stim_dur_sequence) else 1.0
                isi_dur = isi_sequence[i] if i < len(isi_sequence) else 0.0
                total_duration += stim_dur + isi_dur
                
                plan.append(
                    {'type': 'stimulus',
                     'stimulus_data': data,
                     'stimulus_item': sequence[i] if i < len(sequence) else None,
                     'index': i, 
                     'total': len(stimulus_files),
                     'stim_duration': stim_dur_sequence[i] if i < len(stim_dur_sequence) else 1.0,
                     'isi_duration': isi_sequence[i] if i < len(isi_sequence) else 0.0
                     }
                )
        
        elif metadata.get("type") == "auditory":

            for i, file_path in enumerate(stimulus_files):
                
                abs_path = os.path.join(base_tasks_dir, file_path)
                with open(abs_path, 'rb') as f:
                    data = f.read()
                    
                stim_dur = stim_dur_sequence[i] if i < len(stim_dur_sequence) else 1.0
                isi_dur = isi_sequence[i] if i < len(isi_sequence) else 0.0
                total_duration += stim_dur + isi_dur
                
                plan.append(
                    {'type': 'playing_audio',
                    'stimulus_data': data,
                    'word': sequence[i] if i < len(sequence) else None,
                    'index': i,
                    'total': len(stimulus_files),
                    'stim_duration': stim_dur_sequence[i] if i < len(stim_dur_sequence) else 1.0,
                    'isi_duration': isi_sequence[i] if i < len(isi_sequence) else 0.0
                    }
                )
            
        if len(stimulus_files) != len(stim_dur_sequence):
            self.logger.warning(f"Number of stimulus files ({len(stimulus_files)}) does not match number of stim durations ({len(stim_dur_sequence)}).")
        
        else:
            # fallback to rest or generic plan
            plan.append({'type': 'rest', 'duration': 30.0, 'instructions': 'Please rest.'})
        
        # Add 'done' marker
        plan.append({'type': 'done', 'text': 'Task completed!', 'duration': 1.0})
        
        return plan, total_duration

    # ============================================================
    # BLOCK STATUS CHECKING
    # ============================================================

    def check_block_status(self) -> bool:
        """
        Check if block is completed.
        - For dummy_data and rest: based on duration AND expected volumes.
        - For tasks: based on presentation completion AND expected volumes.
        """
        try:
            if self.current_block is None:
                self.logger.warning("No current block when checking status.")
                return False
    
            block_type = self.current_block.block_type
            elapsed = time.time() - self.block_start_time
            received_vols = len(self.current_block.data_points)
            expected_vols = getattr(self.current_block, "expected_volumes", None)
    
            # Helper to check if we have enough volumes
            def have_enough_volumes():
                if expected_vols is None:
                    return True  # fallback if not set
                return received_vols >= expected_vols
            
            # ---------------------------
            # Dummy data block
            # ---------------------------
            if block_type == "dummy_data":
                duration = getattr(self.config, 'n_dummy_seconds', 8)
                if elapsed >= duration:
                    if have_enough_volumes():
                        self.logger.info(
                            f"Dummy data block complete: received {received_vols}/{expected_vols} volumes."
                        )
                        return True
                    else:
                        self.logger.info(
                            f"Dummy data timer elapsed but only {received_vols}/{expected_vols} volumes received. Waiting..."
                        )
                return False
    
            # ---------------------------
            # Rest block
            # ---------------------------
            if block_type == "rest":
                duration = getattr(self.config, 'between_task_wait_s', 5)
                if elapsed >= duration:
                    if have_enough_volumes():
                        self.logger.info(
                            f"Rest block complete: received {received_vols}/{expected_vols} volumes."
                        )
                        return True
                    else:
                        self.logger.info(
                            f"Rest block timer elapsed but only {received_vols}/{expected_vols} volumes received. Waiting..."
                        )
    
                # optional overrun safeguard
                if elapsed >= duration + 2 * self.config.tr_in_seconds:  # 👈 NEW safety net
                    self.logger.warning(
                        f"Rest block overran by >2 TRs. Proceeding with {received_vols}/{expected_vols} volumes."
                    )
                    return True
                return False
    
            # ---------------------------
            # Task blocks
            # ---------------------------
            presentation_done = False
    
            # Listen to presentation status
            if self._presentation_manager_status_pipe and self._presentation_manager_status_pipe.poll():
                status = self._presentation_manager_status_pipe.recv()
                stat = status.get('status')
    
                if stat == 'completed':
                    self.logger.info("PresentationManager reported completed presentation.")
                    presentation_done = True
                elif stat == 'failed':
                    self.logger.error("PresentationManager reported failed presentation.")
                    presentation_done = True
                elif stat == 'quit_requested':
                    self.logger.info("Quit requested during presentation.")
                    presentation_done = True
                elif stat == 'spacebar_pressed':
                    self.logger.info("Button pressed during presentation.")
                elif stat == 'running':
                    pass
                else:
                    self.logger.warning(f"Unknown presentation status: {stat}")
    
            # Task block ends only when both conditions are met
            if presentation_done:
                if have_enough_volumes():
                    self.logger.info(
                        f"Task block complete: received {received_vols}/{expected_vols} volumes."
                    )
                    return True
                else:
                    self.logger.info(
                        f"Presentation finished but only {received_vols}/{expected_vols} volumes received. Waiting..."
                    )
    
            return False
    
        except Exception as e:
            self.error_handler.handle_error(e, "block status check")
            return False

        
    # ============================================================
    # DATA & METRICS
    # ============================================================

    def add_data_point(self, data_point: DataPoint) -> None:
        """Add a data point to the current block."""
        try:
            if self.current_block and self.current_block.block_type != 'dummy_data':
                self.current_block.add_data_point(data_point)
            elif self.current_block and self.current_block.block_type == 'dummy_data':
                self.logger.debug("Ignoring incoming volumes during dummy_data block.")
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
        try:
            metadata = self.task_loader.load_task(task_name)
            if metadata:
                self.logger.info(f"Loaded pre-generated task: {task_name}")
                return metadata
            else:
                self.logger.error(f"No pre-generated variants found for task: {task_name}. Skipping this task.")
                return None
        except Exception as e:
            self.error_handler.handle_error(e, "task parameter resolution")
            return None

    def cleanup(self):
        """Clean up resources."""
        # Nothing to clean for PresentationManager pipes
        pass