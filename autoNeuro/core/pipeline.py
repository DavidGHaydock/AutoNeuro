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
from managers.block_manager import BlockManager
from managers.task_manager import TaskManager
from managers.timing_manager import TimingManager
from processing.acquisition import DataAcquisition
from processing.metrics import MetricsCalculator

from presentation.presentation_manager import run_presentation_manager_process
from utils.logging_utils import setup_child_process_logger, get_log_queue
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

        # === Managers ===
        self.logger = experiment_manager.setup_logging_for_component("Pipeline", add_console_handler=True)
        self.data_logger = experiment_manager.setup_logging_for_component("DataDebug", add_console_handler=False)
        self.agent_logger = experiment_manager.setup_logging_for_component("AgentDecisions", add_console_handler=False)
        self.error_handler = ErrorHandler(self.logger)

        self.metrics = MetricsCalculator(config, experiment_manager=experiment_manager)
        self.task_manager = TaskManager(config, experiment_manager=experiment_manager, task_space=task_space)
        self.block_manager = BlockManager(
            config,
            metrics_calculator=self.metrics,
            presentation_manager_cmd_pipe=self._cmd_parent,
            presentation_manager_status_pipe=self._status_parent,
            experiment_manager=experiment_manager,
            task_space=task_space,
            logger=self.logger,
        )
        self.timing_manager = TimingManager(config, self.logger)

        # === Data acquisition and pipes ===
        self.control_parent, self.control_child = Pipe()
        self.acquisition = DataAcquisition(
            config,
            logger=self.data_logger,
            experiment_folder=experiment_folder,
            logs_folder=experiment_manager.logs_folder,
        )

    # ==============================================================
    # INITIALIZATION
    # ==============================================================

    def initialise(self):
        self.logger.info("\n=== Pipeline Initialization ===")
        self._log_experiment_configuration()
        self._validate_task_space()
        brain_connection = self.acquisition.establish_connection(control_pipe=self.control_child)
        if brain_connection is None:
            self.logger.warning("No initial volume expected; will proceed after dummy block.")
        self.conn1 = self.acquisition.scanner_pipe
        self.timing_manager.initialize()
        self._start_display_system()
        self._start_experiment_tracking()
        self.logger.info("Pipeline initialized successfully.\n")
        return True

    def _log_experiment_configuration(self):
        if self.experiment_manager:
            self.experiment_manager.log_experiment_info(self.config)
        self.logger.info(f"Mode: {self.config.modality} ({'offline' if self.config.offline_mode else 'online'})")

    def _validate_task_space(self):
        self.logger.info(f"Task space directory: {self.config.task_space_directory}")
        self.logger.info(f"Directory exists: {os.path.exists(self.config.task_space_directory)}")
        if os.path.exists(self.config.task_space_directory):
            for modality in os.listdir(self.config.task_space_directory):
                modality_path = os.path.join(self.config.task_space_directory, modality)
                if os.path.isdir(modality_path):
                    self.logger.info(f"={modality} validated.")
        self.logger.info(f"Task space loaded: {bool(self.task_space)}")

    def _start_display_system(self):
        self.logger.info("Starting display system...")
        self.logger.info("Display system started successfully (PresentationManager)")
        return True

    def _start_experiment_tracking(self):
        self.logger.info("Starting experiment tracking...")
        self.experiment_manager.start_experiment(self.config)
        self.logger.info("Experiment tracking started successfully")

    # ==============================================================
    # MAIN LOOP
    # ==============================================================

    def run(self):
        try:
            # === 1. DUMMY DATA BLOCK ===
            self.block_manager.start_new_block("dummy_data", None)
            self.next_task = None

            expected_dummies = getattr(self.block_manager.current_block, "expected_volumes", 8)
            received_dummies = 0
            dummy_done = False
            burn_in_count = 0
            n_burn_in_tasks = getattr(self.config, "n_burn_in_tasks", 5)

            while received_dummies < expected_dummies:
                self.logger.info("Sending 'dummy' signal to acquisition process...")

                self.control_parent.send({
                    "command": "dummy",
                    "block_id": self.block_manager.current_block.block_id
                })

                msg = self.conn1.recv()
                if isinstance(msg, dict) and msg.get("type") == "dummy_ack":
                    block_id = msg.get("block_id", -1)
                    vol_idx = msg.get("volume_idx", received_dummies + 1)
                    dp = DataPoint(timestamp=time.time(), data=None, modality=self.config.modality)
                    self.block_manager.add_data_point(dp)
                    received_dummies += 1
                    self.logger.info(f"[MAIN] Received dummy ack: block_id={block_id}, volume_idx={vol_idx} ({received_dummies}/{expected_dummies})")
                else:
                    self.logger.error(f"Unexpected acquisition response during dummy block: {msg}")
                    break

            if received_dummies >= expected_dummies:
                self.logger.info("Dummy data block completed by volume count.")
                if self.block_manager.check_block_status():
                    self.complete_block()
                    dummy_done = True

            # === 2. MAIN EXPERIMENT LOOP ===
            total_task_blocks = getattr(self.config, "total_task_blocks", None)
            task_blocks_completed = 0

            burn_in_results = []
            burn_in_fed = False

            while total_task_blocks is None or task_blocks_completed < total_task_blocks:

                if self.quit_requested or self._check_quit_signal():
                    break

                # --- Block history ---
                block_history = self.block_manager.get_block_history()
                non_dummy_blocks = [
                    b for b in block_history
                    if b["block_type"] != "dummy_data" and b["metric"] is not None
                ]

                # === BURN-IN PHASE ===
                if dummy_done and burn_in_count < n_burn_in_tasks:
                    sampled_ids = [b["task_name"] for b in block_history if b["block_type"] == "task"]
                    self.next_task = self.task_manager.select_task(in_burning_phase=True, exclude=sampled_ids)
                    burn_in_count += 1
                    self.logger.info(f"🔥 Burn-in task block {burn_in_count}/{n_burn_in_tasks}")

                # === AGENT PHASE ===
                else:
                    if not burn_in_fed:
                        from managers.agent import feed_initial_burn_in_results

                        burn_in_results = [
                            {"task_name": b["task_name"], "metric": b["metric"]}
                            for b in block_history
                            if b["block_type"] == "task" and b["metric"] is not None
                        ]
                        if burn_in_results:
                            self.logger.info(f"[MAIN] 📊 Feeding {len(burn_in_results)} burn-in results into Bayesian optimizer...")
                            feed_initial_burn_in_results(self.config, self.agent_logger, burn_in_results)
                            burn_in_fed = True
                        else:
                            self.logger.warning("⚠️ No valid burn-in results found to feed into Bayesian optimizer.")

                    previous_metric = non_dummy_blocks[-1]["metric"] if non_dummy_blocks else None
                    completed_task_name = non_dummy_blocks[-1]["task_name"] if non_dummy_blocks else None
                    completed_task_metric = non_dummy_blocks[-1]["metric"] if non_dummy_blocks else None

                    self.next_task = self.task_manager.select_task(
                        in_burning_phase=False,
                        previous_metric=previous_metric,
                        completed_task_name=completed_task_name,
                        completed_task_metric=completed_task_metric
                    )

                # flush out the irrelevant volumes from previous block
                while self.conn1.poll():
                    flushed_msg = self.conn1.recv()
                    self.logger.debug(
                        f"[MAIN] Flushed leftover message before starting new task block: "
                        f"{flushed_msg.get('type')} (block_id={flushed_msg.get('block_id')})"
                    )


                # === START TASK ===
                self.logger.info("Sending 'start_task' signal to acquisition process...")
                self.control_parent.send({
                    "command": "start_task",
                    "block_id": self.block_manager.current_block.block_id
                })

                self.block_manager.start_new_block("task", self.next_task)
                self.next_task = None

                # === WAIT FOR FIRST PROCESSED VOLUME ===
                self.logger.info("Waiting for first processed volume (mode-switch confirmation)...")
                first_processed = None
                first_msg = None
                deadline = time.time() + max(2 * self.config.tr_in_seconds, 3.0)

                while time.time() < deadline:
                    if not self.conn1.poll(0.05):
                        continue
                    msg = self.conn1.recv()
                    if not isinstance(msg, dict):
                        self.logger.warning(f"Unexpected message while waiting for processed: {msg}")
                        continue

                    mtype = msg.get("type")

                    if mtype == "processed":
                        first_msg = msg
                        first_processed = first_msg["data"]

                        block_id = first_msg.get("block_id", -1)
                        volume_idx = first_msg.get("volume_idx", None)
                        sent_time = first_msg.get("sent_time", None)
                        delay = (time.time() - sent_time) if sent_time is not None else 0.0

                        self.logger.info(
                            f"[MAIN] Received first processed volume. "
                            f"Task mode confirmed (block_id={block_id}, volume_idx={volume_idx}, delay={delay:.2f}s)"
                        )
                        break

                    elif mtype == "mode_confirmed":
                        grace = getattr(self.config, "handoff_timeout_after_confirm", 8.0)
                        deadline = time.time() + grace
                        self.logger.info(f"[MAIN] Mode confirmed by DAQ (block_id={msg.get('block_id')}). "
                                         f"Extending handoff window by {grace:.1f}s.")

                    elif mtype == "dummy_ack":
                        self.logger.info("[MAIN] Drained leftover dummy_ack after mode switch.")
                        continue

                    else:
                        self.logger.warning(f"[MAIN] Unexpected message while waiting for processed: {msg}")

                if first_processed is None:
                    self.logger.warning("[MAIN] ⚠️ Did not receive a processed volume during handoff window; continuing anyway.")

                # === MAIN TASK LOOP ===
                expected_vols = getattr(self.block_manager.current_block, "expected_volumes", 8)
                received_vols = 0

                if first_processed is not None:
                    block_id = first_msg.get("block_id", -1)
                    volume_idx = first_msg.get("volume_idx", None)
                    sent_time = first_msg.get("sent_time", None)
                    delay = (time.time() - sent_time) if sent_time is not None else 0.0

                    dp = DataPoint(timestamp=time.time(), data=first_processed, modality=self.config.modality)
                    self.block_manager.add_data_point(dp)
                    received_vols = 1

                    active_block_id = (
                        self.block_manager.current_block.block_id
                        if self.block_manager.current_block else block_id
                    )
                    
                    self.logger.info(
                        f"[MAIN] Received processed volume "
                        f"(block_id={active_block_id}, volume_idx={volume_idx}, "
                        f"received_vol={received_vols}/{expected_vols}, delay={delay:.2f}s)"
                    )

                while received_vols < expected_vols:
                    msg = self.conn1.recv()
                
                    if isinstance(msg, dict) and msg.get("type") == "processed":
                        processed_volume = msg["data"]
                
                        # Extract metadata for logging
                        block_id = msg.get("block_id", -1)
                        volume_idx = msg.get("volume_idx", None)
                        sent_time = msg.get("sent_time", None)
                        delay = (time.time() - sent_time) if sent_time is not None else 0.0
                
                        # Store the data point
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
                 
                    else:
                        self.logger.debug(f"[MAIN] Ignored non-processed message: {msg}")

                if self.block_manager.check_block_status():
                    self.complete_block()

                if self.block_manager.current_block and self.block_manager.current_block.block_type == "task":
                    task_blocks_completed += 1
                    self.logger.info(f"[MAIN] ✅ Completed task block {task_blocks_completed}/{total_task_blocks}")

                if total_task_blocks is not None and task_blocks_completed >= total_task_blocks:
                    self.logger.info(f"[MAIN] Reached total task block limit ({total_task_blocks}). Ending experiment.")
                    break

                # --- Flush any leftover messages from the previous task block ---
                while self.conn1.poll():
                    flushed_msg = self.conn1.recv()
                    self.logger.debug(
                        f"[MAIN] Flushed leftover message before starting rest block: "
                        f"{flushed_msg.get('type')} (block_id={flushed_msg.get('block_id')})"
                    )


                # === REST BLOCK ===
                self.block_manager.start_new_block("rest", None)
                self.next_task = None

                expected_rest_vols = getattr(self.block_manager.current_block, "expected_volumes", 5)
                received_rest_vols = 0

                while received_rest_vols < expected_rest_vols:
                    msg = self.conn1.recv()

                    if isinstance(msg, dict) and msg.get("type") == "processed":
                        processed_volume = msg["data"]

                        block_id = msg.get("block_id", -1)
                        volume_idx = msg.get("volume_idx", None)
                        sent_time = msg.get("sent_time", None)
                        delay = (time.time() - sent_time) if sent_time is not None else 0.0

                        dp = DataPoint(timestamp=time.time(), data=processed_volume, modality=self.config.modality)
                        self.block_manager.add_data_point(dp)
                        received_rest_vols += 1

                        active_block_id = (
                            self.block_manager.current_block.block_id
                            if self.block_manager.current_block else block_id
                        )
                        
                        self.logger.info(
                            f"[MAIN] Received processed volume "
                            f"(block_id={active_block_id}, volume_idx={volume_idx}, "
                            f"received_vol={received_vols}/{expected_vols}, delay={delay:.2f}s)"
                        )

                if self.block_manager.check_block_status():
                    self.complete_block()

                self._periodic_health_check()

            self._save_experiment_results()

        except Exception as e:
            self._handle_loop_error(e, None)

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

    def _handle_loop_error(self, error: Exception, data_point: Optional[DataPoint]) -> None:
        self.logger.error(f"Exception in main processing loop: {error}", exc_info=True)

        def recovery_action():
            if hasattr(self.timing_manager, "handle_timing_deviation"):
                self.timing_manager.handle_timing_deviation(data_point)

        if not self.error_handler.handle_error(error, "main processing loop", recovery_action):
            self.logger.warning("Continuing to next iteration after failed recovery attempt.")

    def _periodic_health_check(self) -> None:
        if not hasattr(self, "_data_point_count"):
            self._data_point_count = 0
        self._data_point_count += 1
        if self._data_point_count % 50 == 0:
            current_block_type = (
                self.block_manager.current_block.block_type
                if self.block_manager.current_block
                else "unknown"
            )
            self.logger.info(
                f"[MAIN] Timing health check at data point {self._data_point_count} "
                f"(current block: {current_block_type})"
            )
            if not self.timing_manager.check_timing_health():
                self.logger.warning(
                    f"Timing health check failed at data point {self._data_point_count} "
                    f"(block: {current_block_type}) - potential system delays detected."
                )

    def complete_block(self) -> None:
        try:
            completed_block = self.block_manager.current_block
            if completed_block is None:
                self.logger.error("Tried to complete a block, but no current_block exists.")
                return

            self.data_logger.debug(f"[MAIN] Completing block: {completed_block.block_type}")

            block_data = self.block_manager.get_block_data()

            if completed_block.block_type == "dummy_data":
                metric_value = np.nan
            else:
                metric_value = self._finalize_block_metrics(block_data)

            self._record_block_result(completed_block, metric_value, block_data)
        except Exception as e:
            self.error_handler.handle_error(e, "block completion handling")
            try:
                self.logger.error("Critical error during block completion. Attempting to start a rest block...")
                self.block_manager.start_new_block("rest", None)
                self.next_task = None
            except Exception:
                self.logger.critical("Failed even to start fallback rest block.")

    def _finalize_block_metrics(self, block_data: Optional[np.ndarray]) -> float:
        if block_data is None or block_data.size == 0:
            self.data_logger.warning("No data available for metric calculation.")
            return np.nan
        self.data_logger.debug(f"Data shape: {block_data.shape}")
        self.data_logger.debug(f"Data mean: {np.mean(block_data):.4f}")
        self.data_logger.debug(f"Data std: {np.std(block_data):.4f}")
        metric_value = self.metrics.compute_target_metric(block_data)
        self.data_logger.debug(f"Computed metric: {metric_value}")
        return metric_value

    def _record_block_result(self, completed_block, metric_value: float, block_data: Optional[np.ndarray]) -> None:
        block_info = {
            "block_type": completed_block.block_type,
            "task_name": completed_block.task_name,
            "start_time": completed_block.start_time,
            "end_time": completed_block.end_time,
            "duration": completed_block.get_duration(),
            "metric": metric_value,
            "data_points_count": len(completed_block.data_points),
            "metadata": getattr(completed_block, "metadata", {}),
        }
        self.experiment_manager.add_block_result(block_info)
        self.logger.debug(f"Added block result: {completed_block.block_type}")

    def _save_experiment_results(self):
        try:
            self.logger.info("[MAIN] Saving experiment results...")
            agent_history = (
                self.task_manager.get_task_history() if hasattr(self, "task_manager") else None
            )
            final_timing_stats = self.timing_manager.get_timing_stats()
            self.logger.info(f"[MAIN] Final timing statistics: {final_timing_stats}")
            saved_files = self.experiment_manager.save_all_results(agent_history)
            if saved_files:
                self.logger.info("[MAIN] Experiment results saved successfully:")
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
        try:
            self._save_experiment_results()
            try:
                self._cmd_parent.send({"command": "shutdown"})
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
