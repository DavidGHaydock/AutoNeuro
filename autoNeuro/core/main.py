"""
===============================================================
Main: Core experiment orchestration class
===============================================================
"""

import os
import shutil
import sys
import time
import numpy as np
from typing import Optional
from multiprocessing import Pipe, Process
import pyglet
import json
from pathlib import Path

from core.config import config
from core.experiment import TaskLoader
from core.experiment import DiscreteSpace

from processing.metrics import MetricsCalculator

from agent.agent import ScannerAgent

from presentation.presentation_manager import run_presentation_manager_process

from processing.acquisition import run_acquisition_process

from utils.logging_utils import get_log_queue, setup_logging_for_component, LoggerSetup
from utils.error_handling import ErrorHandler
from utils.saving_utils import create_base_results_folder, save_pickle
from core.responses import ResponseLog, SimulatedParticipant


class Main:
    def __init__(self):
        
        self.config = config
        self.base_dir = config.base_dir
        self.base_results_folder = create_base_results_folder()
        # machine-readable marker so the console can attribute the run's folder
        # without guessing by modification time
        print(f"RESULTS_FOLDER: {self.base_results_folder}")
        if getattr(config, "run_config_path", None) and os.path.exists(config.run_config_path):
            shutil.copy(config.run_config_path, os.path.join(self.base_results_folder, "run_config.yaml"))
        
        LoggerSetup(self.base_results_folder)
        LoggerSetup.init_results_folder(self.base_results_folder)
        
        # === Logging ===
        self.logger = setup_logging_for_component(component_name="Main", add_console_handler=True)
        self.error_handler = ErrorHandler(self.logger)

        self.task_space = self._load_task_space()
        self.logger.info("Task space loaded successfully")
        
        self.quit_requested = False
        self.next_task: Optional[str] = None

        self.responses = ResponseLog(self.base_results_folder)
        self.sim_participant = (SimulatedParticipant.from_config(getattr(config, "simulated_participant", None))
                                if config.acquisition_source == "simulated" else None)
        
        # === Display setup ===
        display = pyglet.canvas.get_display()
        screens = display.get_screens()
        screen = screens[config.screen_number] if config.screen_number < len(screens) else screens[0]
        window_size = (screen.width, screen.height)
        
        # === PresentationManager child Process setup ===
        self._pres_cmd_parent, self.pres_cmd_child = Pipe()
        self._pres_status_parent, self.pres_status_child = Pipe() 
        
        self._pres_proc = Process(
            target=run_presentation_manager_process,
            args=(
                self.pres_cmd_child,
                self.pres_status_child,
                window_size,
                get_log_queue(),
            ),
        )
        
        self._pres_proc.start()
        pres_ready_msg = self._pres_status_parent.recv()
        assert pres_ready_msg["status"] == "ready"
        
        # === Task Loader setup ===
        self.task_loader = TaskLoader(
            logger=self.logger,
            error_handler=self.error_handler
        )
        
        # === Data Acquisition child Process setup ===
        self._acq_cmd_parent, self.acq_cmd_child = Pipe()
        self._acq_data_parent, self.acq_data_child = Pipe()
        
        self._acq_proc = Process(
            target=run_acquisition_process,
            args=(
                self.acq_cmd_child,
                self.acq_data_child,
                self.base_results_folder,
                get_log_queue(),
            )
        )
        self._acq_proc.start()
        
        acq_ready_msg = self._acq_data_parent.recv()
        assert acq_ready_msg["status"] == "ready"
        
        # === Metrics ===
        self.metrics = MetricsCalculator()
        
        # === Agent ===
        self.agent = ScannerAgent()

    # ==============================================================
    # INITIALISATION
    # ==============================================================

    def initialise(self):
        self.logger.info("\n=== Pipeline Initialisation ===")
        self.logger.info(f"Mode: {self.config.modality} ({'offline' if self.config.offline_mode else 'online'})")
        self._validate_task_space()
        
        self.logger.info("Pipeline initialised successfully.\n")
        return True
    
    def _validate_task_space(self):
        self.logger.info(f"Task library: {self.config.task_library_dir}; space file: {self.config.space_file}")
        missing = [t for t in self.space.task_ids if t not in self.task_loader.library.task_ids]
        if missing:
            raise ValueError(f"space names tasks not in the library: {missing}")
        self.logger.info(f"✅ All {len(self.space)} space tasks found in the task library.")
        
    # ==============================================================
    # MAIN LOOP
    # ==============================================================
    
    def run(self):
        try:
            # initialise counters and flags
            current_block_state = 'dummy'
            task_block_id = 0
            received_dummies = 0
            task_blocks_completed = 0
            burn_in_count = 0
            n_burn_in_tasks = self.config.n_burn_in_tasks
            self.next_task = None
            
            # initialise data objects for task loop
            in_vol_data = []
            in_vol_ids = []
            in_vol_block_ids = []
            in_vol_task_names = []
            in_vol_motion_params = []
            in_vol_wm_csf_means = []  # optional SynthSeg WM/CSF nuisance means per volume
            task_design_matrices = {}
            task_blocks_visited_coords = []
            task_blocks_visited_metrics = []
            
            # get the config set number of volumes for dummy block
            expected_dummies = int(np.ceil(self.config.n_dummy_seconds/self.config.tr_in_seconds))
            
            # ----------------
            # Task Block Loop
            # ----------------
            while task_blocks_completed < self.config.total_task_blocks:
                
                # ----------------------
                # Wait to receive volume
                # ----------------------
                if self._acq_data_parent.poll():
                    
                    # Volume in from acquisition process via pipe
                    incoming_vol = self._acq_data_parent.recv()
                    
                    if incoming_vol is None:
                        continue
                    
                    if incoming_vol.get("type") != "volume":
                        self.logger.info(f"[MAIN] Ignoring non-volume message from ACQ: {incoming_vol}")
                        continue
                    
                    # extract all information from incoming volume
                    vol_idx = incoming_vol["volume_idx"]
                    acq_block_id = incoming_vol["block_id"]
                    acq_task_name = incoming_vol["task_name"]
                    motion_params = incoming_vol.get("motion_params", None)
                    
                    if motion_params is None:
                        motion_params = np.zeros(config.motion_reg_dof)
                    
                    self.logger.info(f"[MAIN] Received volume {vol_idx} from acquisition process")
                    self.logger.info(f"[MAIN] task_name: {acq_task_name}, block_id: {acq_block_id}.")
                    
                    # append all info received to time series' of labels and data
                    in_vol_data.append(incoming_vol["data"])
                    in_vol_ids.append(vol_idx)
                    in_vol_block_ids.append(acq_block_id)
                    in_vol_task_names.append(acq_task_name)
                    in_vol_motion_params.append(motion_params)
                    in_vol_wm_csf_means.append(incoming_vol.get("wm_csf_mean"))
                    
                    self._save_volume_data(in_vol_data, vol_idx, incoming_vol["data"])
                    save_pickle(in_vol_ids, 'vol_ids', self.base_results_folder)
                    save_pickle(in_vol_block_ids, 'block_ids', self.base_results_folder)
                    save_pickle(in_vol_task_names, 'task_names', self.base_results_folder)
                    save_pickle(in_vol_motion_params, 'motion_parameters', self.base_results_folder)
                    
                    # ----------------------
                    # Check which state we are in
                    # ----------------------
                    
                    # --- Dummy state ---
                    if acq_block_id == -1: # -1 block id indicates dummy state
                        received_dummies += 1 # iterate counter
                        
                        # receive dummies until we receive the expected n_vols
                        if received_dummies == expected_dummies: 
                            
                            # on total number of dummy volumes being received
                            # switch the block state to idle
                            current_block_state = 'idle'
                            
                            self.logger.info("Dummy data block completed by volume count.")

                            # send an end block signal to acq process
                            # this sets acq internal state to idle
                            self._acq_cmd_parent.send({
                                "command": "end_block"
                                })

                            # Block until first-volume preprocessing is confirmed complete
                            if not self._wait_for_init_complete(
                                in_vol_data, in_vol_ids, in_vol_block_ids,
                                in_vol_task_names, in_vol_motion_params
                            ):
                                self.logger.error("[MAIN] Stopping: preprocessing did not initialise (see Acquisition.log)")
                                break
                    
                    # --- Idle state ---
                    elif current_block_state == 'idle':
                        
                        # when we're idle we need to initate a new task block
                        
                        save_pickle(task_blocks_visited_coords, 'visited_coords', self.base_results_folder)
                        save_pickle(task_blocks_visited_metrics, 'visited_metrics', self.base_results_folder)
                        
                        # first select the next task
                        
                        # check if we're in burn-in (initial set of user defined tasks)
                        if burn_in_count < n_burn_in_tasks:
                            
                            # if we're in burn-in, choose next task
                            # make sure burn-in flag as true
                            self.next_task = self.agent.choose_next_task(
                                X=task_blocks_visited_coords, # coordinates visited
                                y=task_blocks_visited_metrics, # brain metric for each coord visited
                                task_space=self.task_space, # task space object
                                burn_in_flag=True,
                                save_path=self.base_results_folder
                            )
                            
                            # iterate the number of burn-in task blocks carried out
                            burn_in_count += 1
                            self.logger.info(f"🔥 Burn-in task block {burn_in_count}/{n_burn_in_tasks}")
                            
                        # check if we're in agent-driven selection
                        elif burn_in_count >= n_burn_in_tasks:
                            self.logger.info("[MAIN] 🤖 Agent-driven task selection")
                            
                            exclude, noise_scale = self._apply_motion_rule(in_vol_motion_params, in_vol_block_ids,
                                                                           len(task_blocks_visited_metrics))
                            # choose next task based on agent choice
                            self.next_task = self.agent.choose_next_task(
                                X=task_blocks_visited_coords,
                                y=task_blocks_visited_metrics,
                                task_space=self.task_space,
                                burn_in_flag=False, # agent choice
                                save_path=self.base_results_folder,
                                noise=self.metrics.last_uncertainty,
                                noise_scale=noise_scale, exclude=exclude,
                            )
                            
                            self.logger.info(f'[MAIN] next coord = {self.next_task}')
                        
                        task = self.task_loader.get_task(self.next_task)
                        plan, task_duration = self.task_loader.build_plan(task)
                        hrf_column = self.task_loader.block_regressor(task)
                        expected_vols = len(hrf_column)

                        self.logger.info(f'[MAIN] expecting {expected_vols} volumes for current task block')
                        
                        # iterate the block id for the block
                        task_block_id += 1
                        
                        # send the presentation plan for the chosen task to 
                        # the presentation child process
                        self._send_presentation_plan(
                            plan,
                            block_id=task_block_id,
                            cmd_pipe=self._pres_cmd_parent,
                            status_pipe=self._pres_status_parent,
                            logger=self.logger,
                            max_wait_time=self.config.max_wait_time
                        )
                        
                        # immediately send the signal change to the acquisition child process
                        # to update labelling as the current task block
                        self._acq_cmd_parent.send({
                            "command": "start_block",
                            "task_name": self.next_task,
                            "block_id": task_block_id # its ID
                            })
                        
                        # move into the task state
                        current_block_state = 'task'
                        
                        task_design_matrices[task_block_id] = hrf_column.reshape(-1, 1)

                        
                    # --- Task state ---
                    elif current_block_state == 'task':
                        
                        # get the total number of volumes received in the last 
                        # *expected_vols* number of TRs, and count how many
                        # belong to the expected task_block_id
                        task_block_vols_recvd = np.sum(np.array(in_vol_block_ids[-expected_vols:]) == task_block_id)
                        
                        # if the last *expected_vols* TRs all belong to the current 
                        # task_block_id then we have all the volumes for the block
                        if task_block_vols_recvd == expected_vols:
                            
                            task_blocks_completed += 1
                            
                            # when we have the number of volumes for the block,
                            # send end_block signal to acquisition child process
                            self._acq_cmd_parent.send({
                                "command": "end_block", # end_block sets idle state in the child process
                                })
                            
                            # when the task is done set the current_block_id to idle
                            # this triggers choice of next task
                            current_block_state = 'idle'
                            
                            # get the unique block ids thus far
                            unique_block_ids = np.unique(in_vol_block_ids)
                            
                            # remove -1 and 0 block id's (dummy and idle)
                            positive_block_ids = unique_block_ids[unique_block_ids > 0]
                            positive_block_ids.sort()
                            
                            # number of task blocks so far
                            B = len(positive_block_ids)
                            n_vols = len(in_vol_block_ids)

                            # initialise a design matrix time series array
                            X_task = np.zeros((n_vols, B))
                            
                            # # for each task block that's been done
                            for b_idx, b in enumerate(positive_block_ids):
                                
                                # get the indexes in the time series where this
                                # task block happened
                                v_idx = np.where(np.array(in_vol_block_ids) == b)[0]

                                # get the hrf design for this task block
                                hrf = task_design_matrices[b][:, 0]

                                print(f'DEBUG: HRF shape: {hrf.shape}, v_idx shape: {v_idx.shape}')

                                n_hrf = hrf.shape[0]

                                # fill the ts design matrix at the given indexes,
                                # for the given task block, with the hrf design
                                X_task[v_idx[:n_hrf], b_idx] = hrf
                                
                            # make the polynomial for the time series
                            p = self.config.poly_order
                            t = np.linspace(-1, 1, n_vols)
                            P = np.polynomial.legendre.legvander(t, p)
                            X_poly = P[:, 1:]
                            
                            # make a constant for the ts
                            X_const = np.ones((len(in_vol_block_ids), 1))
                            
                            # set the motion regressor for the whole time series
                            if config.use_motion_regression == True:
                                
                                # add one set of 0's to the start to account for the first volume offset
                                motion_params_arr = np.vstack(in_vol_motion_params)
                            
                                # Add a row of zeros at the start to account for the first volume offset
                                # (common in fMRI motion regression)
                                first_row = np.zeros((1, motion_params_arr.shape[1]))
                                in_vol_arr = np.vstack([first_row, motion_params_arr[:-1, :]])  # shift by one volume
                                
                                # with the dof, choose how many regressors you're going to include in the regression - 6,9,or 12.
                                dof = config.motion_reg_dof
                                if dof not in (6, 9, 12):
                                    raise ValueError(f"motion_reg_dof must be 6, 9, or 12, got {dof}")

                                # remove the ones you're not using and put them in X_motion
                                X_motion = in_vol_arr[:, :dof]
                            
                                # stack the design matrix and the nuisance regressors
                                X = np.column_stack([
                                    X_task,
                                    X_const,
                                    X_poly,
                                    X_motion
                                ])
                            else:
                                # stack the design matrix and the nuisance regressors
                                X = np.column_stack([
                                    X_task,
                                    X_const,
                                    X_poly,
                                    # don't use motion
                                ])
                            
                            # we need to add in a placeholder for the None objects in in_vol_data
                            # that came from dummy
                            # determine example shape from first non-None entry
                            # determine example shape from first non-None entry
                            example_shape = next(v.shape for v in in_vol_data if v is not None)
                            
                            for vol_idx, vol in enumerate(in_vol_data):
                                
                                if vol is None:
                                    
                                    vol_fill = np.zeros(example_shape)
                                    
                                    in_vol_data[vol_idx] = vol_fill
                            
                            # flatten each row to 1D
                            in_vol_data_arr = np.hstack(in_vol_data).T

                            # optional SynthSeg nuisance regressors (per-volume WM/CSF means)
                            if any(m is not None for m in in_vol_wm_csf_means):
                                wm_mean = np.array([0.0 if m is None else float(m[0]) for m in in_vol_wm_csf_means])
                                csf_mean = np.array([0.0 if m is None else float(m[1]) for m in in_vol_wm_csf_means])
                                X = np.column_stack([X, wm_mean, csf_mean])

                            # drop dummy volumes; they were zeros and inflated the residuals (Feb runs had them in)
                            keep = np.array(in_vol_block_ids) != -1
                            in_vol_data_arr = in_vol_data_arr[keep]
                            X = X[keep]

                            # outputs a scalar value per task block that has been visited
                            task_blocks_visited_metrics = self.metrics.compute_target_metric(
                                in_vol_data_arr, X, B, self.base_results_folder, block_ids=np.array(in_vol_block_ids)[keep],
                                responses=self.responses)
                            
                            task_blocks_visited_coords.append(self.space.coordinate_of(self.next_task).tolist())
                
                    self._check_quit_signal()
 
                else:
                    self._drain_presentation()
                    time.sleep(0.01) # avoid busy wait for a volume
        
        except Exception as e:
           import traceback
           self.logger.error(f"[MAIN] Exception in run loop: {e}\n{traceback.format_exc()}")
   
        # Call cleanup only after experiment is done / quit
        self.cleanup()


        
    # ==============================================================
    # SUPPORT METHODS
    # ==============================================================
    
    WIDE_DATA = 256

    def _save_volume_data(self, in_vol_data, vol_idx, vol):
        """Region-mean data (a few columns) keeps the m1_v1 pickle the replay tools read."""
        n = None if vol is None else int(np.asarray(vol).size)
        if n is None and not getattr(self, "_wide", False):
            save_pickle(in_vol_data, 'm1_v1', self.base_results_folder)
            return
        if n is not None and n <= self.WIDE_DATA and not getattr(self, "_wide", False):
            save_pickle(in_vol_data, 'm1_v1', self.base_results_folder)
            return
        if not getattr(self, "_wide", False):
            self._wide, self._wide_ids = True, []
        if n is None:
            return
        with open(os.path.join(self.base_results_folder, "volumes.f32"), "ab") as f:
            f.write(np.asarray(vol, dtype=np.float32).reshape(-1).tobytes())
        self._wide_ids.append(int(vol_idx))
        with open(os.path.join(self.base_results_folder, "volumes.json"), "w") as f:
            json.dump({"n_columns": n, "dtype": "float32", "vol_ids": self._wide_ids}, f)

    def _apply_motion_rule(self, motion_params, block_ids, n_blocks):
        from processing.motion import framewise_displacement, motion_per_block, motion_rule
        thr = getattr(self.config, "motion_threshold_mm", None)
        action = getattr(self.config, "motion_action", "drop")
        measure = getattr(self.config, "motion_measure", "fd_max")
        if n_blocks == 0:
            return None, None
        fd = framewise_displacement(motion_params)
        per_block = motion_per_block(fd, block_ids, n_blocks, measure)
        flagged, exclude, scale = motion_rule(per_block, thr, action)
        try:
            with open(os.path.join(self.base_results_folder, "motion_blocks.json"), "w") as f:
                json.dump({"measure": measure, "threshold_mm": thr, "action": action,
                           "blocks": [{"block": b + 1, "motion": float(per_block[b]), "flagged": bool(flagged[b])} for b in range(n_blocks)]}, f)
        except Exception as e:
            self.logger.warning(f"[MAIN] could not save motion_blocks.json: {e}")
        if thr is None or action == "none":
            return None, None
        if flagged.any():
            self.logger.info(f"[MAIN] motion rule ({measure} > {thr} mm, {action}): blocks {[b + 1 for b in np.where(flagged)[0]]}")
        return exclude.tolist(), scale.tolist()

    def _wait_for_init_complete(self, in_vol_data, in_vol_ids, in_vol_block_ids,
                                  in_vol_task_names, in_vol_motion_params):
        """Wait for acquisition to confirm first-volume initialisation (registration + mask warping).
        Drains any straggling dummy volumes that arrived before the signal."""
        self.logger.info("[MAIN] Waiting for first-volume preprocessing initialisation...")
        while True:
            if self._acq_data_parent.poll(timeout=120):
                msg = self._acq_data_parent.recv()
                if msg is None:
                    continue
                if msg.get("type") == "init_complete":
                    self.logger.info(
                        f"[MAIN] Preprocessing initialisation confirmed "
                        f"({msg.get('init_time_s', 0):.2f}s). Ready to begin tasks."
                    )
                    return True
                elif msg.get("type") == "volume":
                    # Straggling dummy volume — append to time series and keep waiting
                    in_vol_data.append(msg["data"])
                    in_vol_ids.append(msg["volume_idx"])
                    in_vol_block_ids.append(msg["block_id"])
                    in_vol_task_names.append(msg["task_name"])
                    mp = msg.get("motion_params")
                    if mp is None:
                        mp = np.zeros(config.motion_reg_dof)
                    in_vol_motion_params.append(mp)
            else:
                self.logger.error("[MAIN] Timeout (120s) waiting for init_complete from acquisition!")
                return False

    def _check_quit_signal(self) -> bool:
        self._drain_presentation()
        return False

    def _drain_presentation(self) -> None:
        """Read every waiting presentation message."""
        try:
            while self._pres_status_parent and self._pres_status_parent.poll():
                self._on_pres_status(self._pres_status_parent.recv())
        except Exception as e:
            self.logger.warning(f"Error reading presentation status: {e}")

    def _on_pres_status(self, status: dict) -> None:
        st = status.get("status")
        if st == "quit_requested":
            self.logger.info("[MAIN] PresentationManager requested quit (presentation ended).")
            return
        if self.responses.handle(status):
            if st == "button_pressed":
                self.logger.info(f"[MAIN] press in block {status.get('block_id')} ({status.get('source', 'button')})")
            elif st == "stimulus_onset" and self.sim_participant is not None:
                for press in self.sim_participant.respond(status):
                    self.responses.handle(press)

    
    def _load_task_space(self):
        """Loads the space file (core/space.py) and returns it as the dict the agent wrapper expects."""
        space = DiscreteSpace.from_file(self.config.space_file)
        self.space = space
        print(f"Space loaded from {self.config.space_file} with {len(space)} tasks over {len(space.dimensions)} dimensions.")
        return space.as_dict()
    
    def _send_presentation_plan(self, plan: list, block_id: int, cmd_pipe, status_pipe, logger, max_wait_time):
        """Send a presentation plan to PresentationManager and wait for 'running' status."""
        if not cmd_pipe or not status_pipe:
            logger.warning("PresentationManager pipes not set, cannot send plan.")
            return
        
        cmd_pipe.send({"command": "execute_presentation_plan", "data": plan, "block_id": block_id})
        
        # Wait for confirmation (non-blocking, but with timeout)
        start_wait = time.time()
        
        while time.time() - start_wait < max_wait_time:
            if status_pipe.poll():
                status = status_pipe.recv()
                if status.get('status') == 'running':
                    logger.info(f"PresentationManager started plan for block_id={block_id}.")
                    break
                elif status.get('status') in ('failed', 'quit_requested'):
                    logger.error(f"PresentationManager failed or quit: {status}")
                    break
                else:
                    self._on_pres_status(status)
            time.sleep(0.1)
        else:
            logger.warning("PresentationManager did not confirm start within timeout.")
    
    def cleanup(self):
        self.logger.info("[MAIN] Cleaning up pipeline...")
    
        # 1. Ask children to shut down cleanly
        try:
            if hasattr(self, "_pres_cmd_parent"):
                self._pres_cmd_parent.send({"command": "shutdown"})
            if hasattr(self, "_acq_cmd_parent"):
                self._acq_cmd_parent.send({"command": "shutdown"})
        except Exception as e:
            self.logger.warning(f"[MAIN] Failed to send shutdown command: {e}")
    
        # 2. Give them time to exit on their own
        for proc, name in [
            (getattr(self, "_pres_proc", None), "PresentationManager"),
            (getattr(self, "_acq_proc", None), "Acquisition"),
        ]:
            if proc is None:
                continue
    
            proc.join(timeout=3)
    
            # 3. Escalate only if needed
            if proc.is_alive():
                self.logger.warning(f"[MAIN] {name} still alive, forcing terminate()")
                proc.terminate()
                proc.join(timeout=2)
    
                if proc.is_alive():
                    self.logger.error(f"[MAIN] {name} could not be killed")
                    
        self.logger.info("[MAIN] Pipeline cleanup completed")
        sys.exit(0)


# ---------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------
def run_script():
    """Entry point for the script."""
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "../../"))
    sys.path.append(project_root)
    
    main = Main()
    main.initialise()
    main.run()
    
