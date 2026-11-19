import os
import time
import numpy as np
import nibabel as nib
import threading
import gadgetron
import logging
from queue import Queue, Empty
import traceback

from processing.processing import FMRIProcessor
from core.config import config

from utils.logging_utils import setup_logging_for_component
from logging.handlers import QueueHandler
from utils.error_handling import ErrorHandler

class DataAcquisition:

    def __init__(self, logger, results_folder):
        
        self.logger = logger
        self.results_folder = results_folder
        self.config = config
        self.error_handler = ErrorHandler(self.logger)
        self.first_vol = True


    def _handle_data_stream(self, cmd_conn, data_conn, log_queue):
        """
        Handles incoming data from the scanner pipe.
        Starts in 'dummy' mode, switches to 'task' mode when instructed.
        Waits forever for the first volume, never exits until 'shutdown' command.
        """
            
        try:
            # -----------------------
            # Local state
            # -----------------------
            current_block_id = -1 # -1 = dummy, 0 = inter-block, >0 = task blocks
            current_task_name = "dummy"
            
            # initialise the fmri preprocessor
            preprocessor = FMRIProcessor(logger=self.logger)
            preproc_state = None
            is_initialised = False
            scan_start_time = None
            self.volume_idx = 0
            
            # make the debugging folder
            debug_folder = os.path.join(
                self.results_folder,
                "debug_preprocessing"
            )
            os.makedirs(debug_folder, exist_ok=True)
            
            # --- Choose volume generator ---
            self.current_task_name = current_task_name
            if self.config.acquisition_source == "simulated":
                self.logger.info("[DAQ] Using SIMULATED volume generator (standard brain + noise + task activation)")
                volume_iter = self._simulated_volume_generator()
            elif self.config.offline_mode:
                self.logger.info("[DAQ] Using OFFLINE volume generator")
                volume_iter = self._offline_volume_generator()
                
            else:
                self.logger.info("[DAQ] Using ONLINE volume generator (Gadgetron)")
                volume_iter = self._online_volume_generator_threaded()
            
            self.logger.info("[DAQ] Acquisition loop started.")
            
            # -----------------------
            # Main loop
            # -----------------------
            while True:
                
                try:
                    # --- Check for commands from Main ---
                    if cmd_conn.poll():  # Non-blocking check
                        cmd_msg = cmd_conn.recv()
                        cmd_type = cmd_msg.get("command")
                        
                        # --- if a command is received, update the local state accordingly ---
                        
                        if cmd_type == "start_block":
                            current_block_id = cmd_msg["block_id"]
                            current_task_name = cmd_msg.get("task_name", None)
                            self.current_task_name = current_task_name
                            self.block_start_time = time.time()
                            self.logger.info(f"[DAQ] Received START_BLOCK: {current_block_id} ({current_task_name})")
                        
                        # if the command received 
                        elif cmd_type == "end_block":
                            current_block_id = 0
                            current_task_name = "idle"
                            self.current_task_name = "idle"
                            self.logger.info("[DAQ] Received END_BLOCK: switching to idle mode.")
                            
                        elif cmd_type == "shutdown":
                            self.logger.info("[DAQ] Received SHUTDOWN command. Exiting loop.")
                            break
                    
                    # --- Get the next volume ---
                    raw_volume = next(volume_iter)
                    self.volume_idx += 1
                    
                    if scan_start_time is None:
                        scan_start_time = time.time()
                    arrival_time = time.time() - scan_start_time
                    
                    self.logger.info(
                        f"[DAQ] Volume {self.volume_idx} arrived from scanner at {arrival_time:.3f}s | shape={raw_volume.shape}")
                    
                    # if the block information sent from the main process is -1 then it is to be considered dummy data
                    if current_block_id == -1:
                        
                        self.logger.info("[DAQ] Sending dummy volume to MAIN process for counting...")
                        vol_idx_to_send = -1
                        task_name = "dummy"
                        processed = None # dummy volumes - send no data
                        motion_params = np.zeros(config.motion_reg_dof, dtype=np.float64)
                        
                    # if we're not in dummy phase
                    else:
                        # the current volume index is used in labelling
                        vol_idx_to_send = self.volume_idx
                        task_name = current_task_name
                        # apply initialisation to the first volume - this is where native space is created
                        if not is_initialised:
                            t0 = time.time()
                            # do preprocessing to initialise native space
                            processed, preproc_state = preprocessor.initialise(
                                raw_volume,
                                base_dir=self.config.base_dir,
                                experiment_folder=debug_folder
                            )
                            
                            motion_params = np.zeros(config.motion_reg_dof, dtype=np.float64)
                            
                            t1 = time.time()
                            init_elapsed = t1 - t0
                            self.logger.info(f"[DAQ] ⏱️ Initial preprocessing of volume {self.volume_idx} took {init_elapsed:.3f}s")
                            # set flag to true so this never happens again
                            is_initialised = True

                            # Drain stale volumes that queued during initialisation (online mode only)
                            if hasattr(self, '_volume_queue'):
                                drained = 0
                                while True:
                                    try:
                                        self._volume_queue.get_nowait()
                                        drained += 1
                                    except Empty:
                                        break
                                if drained:
                                    self.logger.info(f"[DAQ] Drained {drained} stale volumes that queued during initialisation")

                            # Signal Main that initialisation is complete before sending the volume
                            data_conn.send({"type": "init_complete", "init_time_s": init_elapsed})
                            self.logger.info("[DAQ] Sent init_complete signal to MAIN")
                            
                        # if the native space is initialised
                        else:
                            
                            t0 = time.time()
                            # preprocess the volume that came in, registering it to the native space in the process
                            processed, motion_params = preprocessor.preprocess(raw_volume, preproc_state)
                            t1 = time.time()
                            
                            self.logger.info(f"[DAQ] ⏱️ Preprocessing volume {self.volume_idx} took {t1 - t0:.3f}s")
                        
                        self.logger.info("[DAQ] Sending processed volume to MAIN process...")
                        
                    # send to the main process
                    wm_csf_mean = None
                    if preproc_state is not None:
                        means = preproc_state.get("wm_csf_means") or []
                        if means:
                            wm_csf_mean = means[-1]
                    data_conn.send({
                        "type": "volume",
                        "data": processed, # send the volume
                        "volume_idx": vol_idx_to_send, # current volume number. Dummy vols are always volume idx -1, so volume 0 should be the native space vol
                        "block_id": current_block_id, # current task block number
                        "task_name": task_name, #  current task, can be "dummy", or "None" during intermediates between blocks
                        "motion_params": motion_params,
                        "wm_csf_mean": wm_csf_mean, # optional SynthSeg WM/CSF nuisance means
                    })
                        
                except (BrokenPipeError, EOFError) as e:
                    self.logger.error(f"[DAQ] main process connection lost ({type(e).__name__}); stopping acquisition")
                    break
                except Exception as e:
                    self.error_handler.handle_error(e, "data stream + block control")
                    time.sleep(0.2)
                    
        except Exception as e:
            self.error_handler.handle_error(e, "data stream + block control")
            try:
                data_conn.send(None)
            except:
                pass
            
    def _offline_volume_generator(self):
        """
        Yields raw volumes from offline test data folder.
        """
        folder_path = os.path.join(self.config.base_dir, self.config.offline_data_dir)
        nii_files = [f for f in os.listdir(folder_path) if f.endswith('.nii.gz')]
        
        if not nii_files:
            raise FileNotFoundError(f"No .nii.gz files found in {folder_path}. Add some!")
            
        for nii_file in nii_files:
            file_path = os.path.join(folder_path, nii_file)
            img = nib.load(file_path)
            raw_volume = img.get_fdata()
            time.sleep(self.config.tr_in_seconds)  # Simulate TR
            yield raw_volume
            
    def _simulated_volume_generator(self):
        """A stand-in scanner that needs no data."""
        import ants
        std_path = os.path.join(self.config.base_dir, "Data", "standardImage", "MNI152_T1_2mm.nii.gz")
        mask_path = os.path.join(self.config.base_dir, "Data", "mask", "visual_motor_parcellation.nii.gz")
        std = ants.image_read(std_path)
        mask = ants.image_read(mask_path).numpy()
        base = std.numpy().astype(np.float64)
        self.config.direction = std.direction.tolist()
        self.config.epi_spacing = list(std.spacing)
        self.config.image_dimensions = tuple(base.shape)
        brain = base > 0
        mean_intensity = float(base[brain].mean())
        voxel_sd = 0.01 * mean_intensity
        region_sd = self.config.simulated_noise_fraction * mean_intensity
        region = {1: mask == 1, 2: mask == 2}
        rng = np.random.default_rng(0)
        self.block_start_time = None
        motion_mm = float(getattr(self.config, "simulated_motion_mm", 0.0) or 0.0)
        motion_every = int(getattr(self.config, "simulated_motion_every", 3) or 3)
        shift_vox = int(round(motion_mm / float(std.spacing[0]))) if motion_mm else 0
        block_n, last_block_key = 0, None
        self.logger.info(f"[DAQ] Simulated scanner: grid {base.shape}, mean intensity {mean_intensity:.0f}, voxel noise SD "
                         f"{voxel_sd:.1f}, region noise SD {region_sd:.1f}, region sizes {int(region[1].sum())}/{int(region[2].sum())} voxels"
                         + (f"; every {motion_every}th block shifted {motion_mm} mm ({shift_vox} voxels)" if shift_vox else ""))
        while True:
            time.sleep(self.config.tr_in_seconds)
            vol = base + rng.normal(0.0, voxel_sd, size=base.shape) * brain
            key = (getattr(self, "current_task_name", None), self.block_start_time)
            if key != last_block_key and key[0] not in (None, "idle", "dummy") and key[1] is not None:
                block_n += 1; last_block_key = key
            moved = bool(shift_vox) and block_n > 0 and block_n % motion_every == 0 and key[0] not in (None, "idle", "dummy")
            for label in (1, 2):
                vol[region[label]] += rng.normal(0.0, region_sd)
            task = getattr(self, "current_task_name", None)
            effects = self.config.simulated_effects.get(task) if task else None
            if effects and self.block_start_time is not None:
                elapsed = time.time() - self.block_start_time
                rise = 1.0 - np.exp(-elapsed / 5.0)
                for label, amp in zip((1, 2), effects):
                    if amp:
                        vol[region[label]] += amp * mean_intensity * rise
            if moved:
                vol = np.roll(vol, shift_vox, axis=0)
            yield vol

    def _online_volume_generator_threaded(self):
        """
        Yields raw volumes from live scanner via Gadgetron, using a background thread for listen.
        Waits forever for first data.
        """
        
        dimensions = self.config.image_dimensions
        self._volume_queue = Queue()
        queue = self._volume_queue
        
        def process_gadgetron_data(gadgetron_link):
            image3d = np.zeros(dimensions)
            slice_idx = 0

            for item in gadgetron_link:

                image3d[:, :, slice_idx] = item.data.squeeze()

                #np.save(f'/Users/autoneuro/Desktop/gadgetron_out_test/slice_in_{self.volume_idx+1}_{slice_idx}.npy', item.data)
                
                if slice_idx == dimensions[2] - 1:
                    queue.put(np.copy(image3d))
                    #queue.append(np.copy(image3d))
                    image3d = np.zeros(dimensions)
                    slice_idx = 0
                    
                else:
                    slice_idx += 1
        
        # Start gadgetron listening in a background thread
        listener_thread = threading.Thread(
            target=lambda: gadgetron.external.listen(self.config.port_number, process_gadgetron_data),
            daemon=True
        )
        
        listener_thread.start()
        self.logger.info("[DAQ] Gadgetron listener thread started")

        # Yield as queue fills (non-blocking, will wait forever for first data)
        while True:
            volume = queue.get()
            volume = volume[:, :, self.config.slice_reindex]  # reindex slices to correct anatomical order
            self.logger.info("[DAQ] Yielding volume from queue")
            yield volume

    def cleanup(self) -> None:
        try:
            if hasattr(self, "scanner_process") and self.scanner_process and self.scanner_process.is_alive():
                self.scanner_process.terminate()
                self.scanner_process.join()
            
            if hasattr(self, "acq_pipe_") and self.acq_pipe:
                self.acq_pipe.close()
            
            if hasattr(self, "listener_thread") and self.listener_thread.is_alive():
                self.logger.info("Waiting for listener thread to join...")
                self.listener_thread.join()
            
            self.logger.info("Scanner acquisition resources cleaned up")
        except Exception as e:
            self.error_handler.handle_error(e, "acquisition cleanup")
            
def run_acquisition_process(cmd_conn, data_conn, results_folder, log_queue):
    
    # --- Proper child-process logger setup ---
    logger = setup_logging_for_component(
        component_name="Acquisition",
        add_console_handler=False  # child won't print directly to its own stdout
    )
    
    # Attach QueueHandler to forward logs to the parent console
    if log_queue is not None:
        qh = QueueHandler(log_queue)
        qh.setLevel(logging.INFO)
        logger.addHandler(qh)
    
    logger.info("[ACQ] Child process logger initialised and connected to parent QueueListener.")
    
    try:
        
        acq = DataAcquisition(logger, results_folder)
        
        logger.info("Establishing scanner data connection...")
        
        data_conn.send({'status': 'ready'})
        acq._handle_data_stream(cmd_conn, data_conn, log_queue)
        data_conn.send({'status': 'completed'})
        
        
    except Exception as e:
        # Report any unhandled errors upstream
        print(traceback.format_exc())
        logger.error({'status': 'error', 'error': str(e)})
    