"""
===============================================================
Pipeline: Core experiment orchestration class
===============================================================
"""

import os
import time
import numpy as np
from typing import Optional
from multiprocessing import Pipe, Process
import pyglet

from core.data_structures import DataPoint
from core.block_manager import BlockManager

from processing.acquisition import DataAcquisition
from processing.metrics import MetricsCalculator

from agent.agent import choose_next_task

from presentation.presentation_manager import run_presentation_manager_process
from utils.logging_utils import get_log_queue
from utils.error_handling import ErrorHandler


class Pipeline:
    def __init__(self, config, base_dir, experiment_manager, experiment_folder, task_space):
        
        self.config = config
        self.base_dir = base_dir
        self.experiment_manager = experiment_manager
        self.experiment_folder = experiment_folder
        self.task_space = task_space

        self.quit_requested = False
        self.next_task: Optional[str] = None
        self.metric_from_prior_task: Optional[float] = None

        # === Display setup ===
        display = pyglet.canvas.get_display()
        screens = display.get_screens()
        screen = screens[config.screen_number]
        window_size = (screen.width, screen.height)

        # === PresentationManager setup ===
        self._cmd_parent, self._cmd_child = Pipe()
        self._status_parent, self._status_child = Pipe()
        self._presentation_proc = Process(
            target=run_presentation_manager_process,
            args=(
                self._cmd_child,
                self._status_child,
                window_size,
                config,
                experiment_manager.logs_folder,
                get_log_queue(),
            ),
        )
        self._presentation_proc.start()
        ready_msg = self._status_parent.recv()
        assert ready_msg["status"] == "ready"

        # === Logging ===
        self.logger = experiment_manager.setup_logging_for_component("Pipeline", add_console_handler=True)
        self.data_logger = experiment_manager.setup_logging_for_component("DataDebug", add_console_handler=False)
        self.agent_logger = experiment_manager.setup_logging_for_component("AgentDecisions", add_console_handler=True)
        self.error_handler = ErrorHandler(self.logger)

        # === Metrics ===
        self.metrics = MetricsCalculator(config, experiment_manager=experiment_manager)

        # === Presentation communication ===
        self.block_manager = BlockManager(
            config,
            metrics_calculator=self.metrics,
            presentation_manager_cmd_pipe=self._cmd_parent,
            presentation_manager_status_pipe=self._status_parent,
            experiment_manager=experiment_manager,
            task_space=task_space,
            logger=self.logger,
        )
        
        self.acquisition = DataAcquisition(
            config=config,
            logger=self.data_logger,
            experiment_folder=experiment_folder,
            logs_folder=experiment_manager.logs_folder,
        )

    # ==============================================================
    # INITIALISATION
    # ==============================================================

    def initialise(self):
        self.logger.info("\n=== Pipeline Initialisation ===")
        self._log_experiment_configuration()
        self._validate_task_space()
        self._start_experiment_tracking()
        
        self.logger.info("Pipeline initialised successfully.\n")
        return True

    def _log_experiment_configuration(self):
        if self.experiment_manager:
            self.experiment_manager.log_experiment_info(self.config)
        self.logger.info(f"Mode: {self.config.modality} ({'offline' if self.config.offline_mode else 'online'})")

    def _validate_task_space(self):
        self.logger.info(f"Task space directory: {self.config.task_space_directory}")
        self.logger.info(f"Directory exists: {os.path.exists(self.config.task_space_directory)}")
        if os.path.exists(self.config.task_space_directory):
            modality_dirs = [
                d for d in os.listdir(self.config.task_space_directory)
                if os.path.isdir(os.path.join(self.config.task_space_directory, d))
            ]
            validated = len(modality_dirs)
        
            self.logger.info(f"✅ Validated {validated} modality folders in task space directory.")

        self.logger.info(f"Task space loaded: {bool(self.task_space)}")

    def _start_experiment_tracking(self):
        self.logger.info("Starting experiment tracking...")
        self.experiment_manager.start_experiment(self.config)
        self.logger.info("Experiment tracking started successfully")

    # ==============================================================
    # MAIN LOOP
    # ==============================================================

    def run(self):
        
        # ===========================================================
        # Start Acquisition Process
        # ===========================================================
        # start acquisition process
        self.acquisition.run_acquisition_process()
        self.acq_pipe_child = self.acquisition.acq_pipe_child
        
        # ===========================================================
        # Initialise Dummy Block
        # ===========================================================
        
        # start an initial dummy block
        self.block_manager.start_new_block("dummy_data", None)
        self.next_task = None
        
        # get the config set number of volumes for dummy block
        expected_dummies = int(np.ceil(self.config.n_dummy_seconds/self.config.tr_in_seconds))
        
        # initialise variables for dummy block
        received_dummies = 0
        volume_idx = 0
        block_id = 0
        dummy_completed = False
        
        # loop until we get the numbeer of dummy values expected
        while received_dummies < expected_dummies:
            
            # if there is a volume waiting to come in
            if self.acq_pipe_child.poll():
                # VOLUME IN FROM ACQUISITION
                volume_data = self.acq_pipe_child.recv()
                self.logger.info(f"[MAIN] Received dummy volume {received_dummies+1} of {expected_dummies}")
                # add to  counter for number of dummies. Breaks out of loop when we get the expected number
                received_dummies += 1
                volume_data = None
                
        # dummy process is signalled as done
        if received_dummies == expected_dummies:
            self.logger.info("Dummy data block completed by volume count.")
            dummy_completed = True
            
        # ===========================================================
        # TASK LOOP
        # ===========================================================
        
        # counters for number of task blocks done and total number to run
        total_task_blocks = self.config.total_task_blocks
        task_blocks_completed = 0
        
        # initialise burn-in variables and storage
        burn_in_count = 0
        n_burn_in_tasks = self.config.n_burn_in_tasks
        
        # initialise the dictionary that will hold all TRs, results, etc
        
        # loop until we've done the number of task blocks set in the config
        while task_blocks_completed < total_task_blocks and dummy_completed:
            
            # ===========================================================
            # DETERMINE NEXT TASK IF NOT ALREADY SET
            # ===========================================================
            # Only choose a new task when we don't already have one ready.
            
            # --- Block history ---
            block_history = self.block_manager.get_block_history()
            
            dims = self.task_space["dimensions"]
            all_coords = np.array([
                [task["dimension_values"][dim] for dim in dims]
                for task in self.task_space["tasks"]
            ])
            
            coords_checked = [
                [b['metadata']['dimension_values'][dim] for dim in dims]
                for b in block_history
                if b["block_type"] == "task" and b.get('metadata') and 'dimension_values' in b['metadata']
            ]
            checked_metrics = [b["metric"] for b in block_history if b["block_type"] == "task"]
            
            # ===========================================================
            # BURN-IN - TRAINING PHASE
            # ===========================================================
            if burn_in_count < n_burn_in_tasks:
                
                self.next_task = choose_next_task(
                    X=coords_checked,
                    y=checked_metrics,
                    exp_space=all_coords,
                    config=self.config,
                    burn_in_flag=True, 
                    agent_logger=self.agent_logger
                )
                
                burn_in_count += 1
                self.logger.info(f"🔥 Burn-in task block {burn_in_count}/{n_burn_in_tasks}")
                
            # ===========================================================
            # REAL-TIME - AGENT DECISIONS PHASE
            # ===========================================================
            elif burn_in_count >= n_burn_in_tasks:
                self.logger.info("[MAIN] 🤖 Agent-driven task selection")
                
                next_task_coord = choose_next_task(
                    X=coords_checked,
                    y=checked_metrics,
                    exp_space=all_coords,
                    config=self.config,
                    burn_in_flag=False, 
                    agent_logger=self.agent_logger
                )
                
                print(f'next coord = {next_task_coord}')
                
            # ===========================================================
            # START TASK BLOCK
            # ===========================================================
            
            # === CREATE THE TASK BLOCK AND SEND THE PROCESS-START SIGNAL TO THE PRESENTATION MANAGER
            self.block_manager.start_new_block("task", self.next_task)
            # reset next task flag (so it will be chosen again after block completion)
            self.next_task = None
            
            # ===========================================================
            # MAIN TASK BLOCK LOOP
            # ===========================================================
            expected_vols = getattr(self.block_manager.current_block, "expected_volumes")
            received_vols = 0
                
            # loop until we have the number of expected volumes for this block
            while received_vols < expected_vols:
                
                volume_data = None
                
                if not self.acq_pipe_child.poll():
                    time.sleep(0.01)
                    continue
                
                volume_data = self.acq_pipe_child.recv()
                
                if volume_data is None:
                    self.logger.info("[MAIN] Acquisition ended (None received).")
                    break
                
                if not isinstance(volume_data, dict) and volume_data.get("type") == "processed":
                    
                    continue
                    
                processed_volume = volume_data["data"]
                block_id = volume_data.get("block_id", -1)
                volume_idx = volume_data.get("volume_idx", None)
                sent_time = volume_data.get("sent_time", None)
                delay = (time.time() - sent_time) if sent_time is not None else 0.0
                
                dp = DataPoint(timestamp=time.time(), data=processed_volume, modality=self.config.modality)
                self.block_manager.add_data_point(dp)
                received_vols += 1
                
                active_block_id = (
                    self.block_manager.current_block.block_id
                    if self.block_manager.current_block else block_id
                )
                
                self.logger.info(
                    f"[MAIN] Received processed volume "
                    f"(block_id={active_block_id}, volume_idx={volume_idx}, "
                    f"received_vol={received_vols}/{expected_vols}, delay={delay:.2f}s)"
                )
                    
            # ===========================================================
            # TASK COMPLETION & METRIC CALCULATION
            # ===========================================================
            
            if self.block_manager.check_block_status():
                self.complete_block()
                completed_block = self.block_manager.current_block
                
                if completed_block and completed_block.block_type == "task":
                    task_blocks_completed += 1
                    self.logger.info(f"[MAIN] ✅ Completed task block {task_blocks_completed}/{total_task_blocks}")
                    
            # ===========================================================
            # END CONDITION
            # ===========================================================
            if total_task_blocks is not None and task_blocks_completed >= total_task_blocks:
                self.logger.info(f"[MAIN] Reached total task block limit ({total_task_blocks}). Ending experiment.")
                break
            
            
        self._log_timing_statistics()
            
            
    # ==============================================================
    # SUPPORT METHODS
    # ==============================================================
    
    def _check_quit_signal(self) -> bool:
        try:
            if self._status_parent and self._status_parent.poll():
                status = self._status_parent.recv()
                if status.get("status") == "quit_requested":
                    self.logger.info("[MAIN] Quit signal received from PresentationManager.")
                    self.quit_requested = True
                    return True
        except Exception as e:
            self.logger.warning(f"Error checking quit signal: {e}")
        return False
    
    def complete_block(self) -> None:
        try:
            completed_block = self.block_manager.current_block
            if completed_block is None:
                self.logger.error("Tried to complete a block, but no current_block exists.")
                return
            
            self.data_logger.debug(f"[MAIN] Completing block: {completed_block.block_type}")
            
            if completed_block.block_type == "dummy_data":
                metric_value = np.nan
            else:
                # if the block is finished and not dummy, compute the brain metric on it
                metric_value = self._finalise_block_metrics(completed_block)
                
            # assign metric to the block
            completed_block.metric = metric_value
            
            self._record_block_result(completed_block, metric_value)
        except Exception as e:
            self.error_handler.handle_error(e, "block completion handling")
            
            self.logger.error("Critical error during block completion.")
            self.next_task = None
            
    def _record_block_result(self, completed_block, metric_value: float) -> None:
        block_info = {
            "block_type": completed_block.block_type,
            "task_name": completed_block.task_name,
            "start_time": completed_block.start_time,
            "end_time": completed_block.end_time,
            "duration": completed_block.get_duration(),
            "metric": metric_value,
            "metadata": getattr(completed_block, "metadata", {})
        }
        self.experiment_manager.add_block_result(block_info)
        self.logger.debug(f"Added block result: {completed_block.block_type}")
        
    def cleanup(self):
        try:
            try:
                self._presentation_proc.join(timeout=5)
            except Exception as e:
                self.logger.warning(f"Error shutting down PresentationManager: {e}")
            if hasattr(self, "block_manager"):
                self.block_manager.cleanup()
            if hasattr(self, "acquisition"):
                self.acquisition.cleanup()
            self.logger.info("[MAIN] Pipeline cleanup completed")
        except Exception as e:
            self.error_handler.handle_error(e, "pipeline cleanup")
