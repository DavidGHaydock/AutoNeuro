import os
import time
import numpy as np
import nibabel as nib
import threading
import gadgetron
import logging
from queue import Queue
import traceback
from datetime import datetime
import json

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
            self.segmentation_complete = False
            scan_start_time = None
            self.volume_idx = 0
            
            # make the debugging folder
            debug_folder = os.path.join(
                self.results_folder,
                "debug_preprocessing"
            )
            os.makedirs(debug_folder, exist_ok=True)
            
            # --- Choose volume generator ---
            if self.config.offline_mode:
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
                            self.logger.info(f"[DAQ] Received START_BLOCK: {current_block_id} ({current_task_name})")
                        
                        # if the command received 
                        elif cmd_type == "end_block":
                            current_block_id = 0
                            current_task_name = "idle"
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
                            
                            if not config.apply_segmentation:
                            
                                # do preprocessing to initialise native space
                                processed, preproc_state = preprocessor.initialise(
                                    raw_volume,
                                    base_dir=self.config.base_dir,
                                    experiment_folder=debug_folder
                                )
                            
                            else:
                                processed, preproc_state, wm_val, csf_val = preprocessor.initialise(
                                    raw_volume,
                                    base_dir=self.config.base_dir,
                                    experiment_folder=debug_folder
                                )
                            
                            motion_params = np.zeros(config.motion_reg_dof, dtype=np.float64)
                            
                            t1 = time.time()
                            self.logger.info(f"[DAQ] ⏱️ Initial preprocessing of volume {self.volume_idx} took {t1 - t0:.3f}s")

                            if not self.segmentation_complete:
                                self.flush_queue()
                                self.segmentation_complete = True

                            # set flag to true so this never happens again
                            is_initialised = True
                            
                        # if the native space is initialised
                        else:
                            
                            t0 = time.time()
                            # preprocess the volume that came in, registering it to the native space in the process
                            processed, motion_params, wm_val, csf_val = preprocessor.preprocess(raw_volume, preproc_state)
                            t1 = time.time()
                            
                            self.logger.info(f"[DAQ] ⏱️ Preprocessing volume {self.volume_idx} took {t1 - t0:.3f}s")
                        
                        self.logger.info("[DAQ] Sending processed volume to MAIN process...")
                    
                    if not config.apply_segmentation:
                        # send to the main process
                        data_conn.send({
                            "type": "volume",
                            "data": processed, # send the volume
                            "volume_idx": vol_idx_to_send, # current volume number. Dummy vols are always volume idx -1, so volume 0 should be the native space vol
                            "block_id": current_block_id, # current task block number
                            "task_name": task_name, #  current task, can be "dummy", or "None" during intermediates between blocks
                            "motion_params": motion_params,
                        })
                    else:
                        
                        # make sure wm_val/csf_val exist
                        if current_block_id == -1 or is_initialised:
                            # dummy volume or first preprocessed volume
                            wm_val = 0.0 if 'wm_val' not in locals() else wm_val
                            csf_val = 0.0 if 'csf_val' not in locals() else csf_val

                        data_conn.send({
                            "type": "volume",
                            "data": processed, # send the volume
                            "volume_idx": vol_idx_to_send, # current volume number. Dummy vols are always volume idx -1, so volume 0 should be the native space vol
                            "block_id": current_block_id, # current task block number
                            "task_name": task_name, #  current task, can be "dummy", or "None" during intermediates between blocks
                            "motion_params": motion_params,
                            "wm_val": wm_val,
                            "csf_val": csf_val
                        })
                        
                except Exception as e:
                    self.error_handler.handle_error(e, "data stream + block control")
                    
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
        folder_path = os.path.join(self.config.base_dir, 'Data', 'testData')
        nii_files = [f for f in os.listdir(folder_path) if f.endswith('.nii.gz')]
        
        if not nii_files:
            raise FileNotFoundError(f"No .nii.gz files found in {folder_path}. Add some!")
            
        for nii_file in nii_files:
            file_path = os.path.join(folder_path, nii_file)
            img = nib.load(file_path)
            raw_volume = img.get_fdata()
            time.sleep(self.config.tr_in_seconds)  # Simulate TR
            yield raw_volume


    def check_for_gadgetron_header(self, item):
        meta = {
            'timestamp': datetime.now().isoformat(),
            'type': str(type(item)),
            'attributes': dir(item),
        }

        # Try to extract header info
        if hasattr(item, 'header'):
            header_attrs = dir(item.header)
            meta['header_attributes'] = header_attrs
            # Collect values of common fields if they exist
            header_values = {}
            for field in ['slice', 'repetition', 'acquisition_time', 'image_index', 'image_series_index']:
                if hasattr(item.header, field):
                    val = getattr(item.header, field)
                    header_values[field] = val
            meta['header_field_values'] = header_values

        # Also collect top-level common fields
        top_values = {}
        for field in ['slice', 'repetition', 'acquisition_time', 'image_index', 'image_series_index']:
            if hasattr(item, field):
                val = getattr(item, field)
                top_values[field] = val
        meta['top_level_field_values'] = top_values

        # Include basic info about the data array (but not the full data)
        if hasattr(item, 'data'):
            meta['data_shape'] = item.data.shape
            meta['data_dtype'] = str(item.data.dtype)
            # If data is small, you could include a sample, but typically it's large

        # Save to a JSON file
        debug_dir = os.path.join(self.results_folder, 'debug_gadgetron')
        os.makedirs(debug_dir, exist_ok=True)
        filename = os.path.join(debug_dir, f'first_item_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
        with open(filename, 'w') as f:
            json.dump(meta, f, indent=2, default=str)  # default=str handles non-serializable objects

    def _online_volume_generator_threaded(self):
        """
        Yields raw volumes from live scanner via Gadgetron, using a background thread for listen.
        Waits forever for first data.
        """
        
        dimensions = self.config.image_dimensions
        self._volume_queue = Queue()
        self._queue_flushed = False
        
        def process_gadgetron_data(gadgetron_link):
            image3d = np.zeros(dimensions)
            slice_idx = 0

            inspected = False

            for item in gadgetron_link:

                if not inspected:
                    self.logger.info("=== First Gadgetron item details ===")
                    self.logger.info(f"Type: {type(item)}")
                    self.logger.info(f"Attributes: {dir(item)}")
                    if hasattr(item, 'header'):
                        self.logger.info(f"Header attributes: {dir(item.header)}")
                        # Try to access common fields
                        for field in ['slice', 'repetition', 'acquisition_time', 'image_index']:
                            if hasattr(item.header, field):
                                val = getattr(item.header, field)
                                self.logger.info(f"header.{field} = {val}")
                    # Also check top-level attributes
                    for field in ['slice', 'repetition', 'acquisition_time', 'image_index']:
                        if hasattr(item, field):
                            val = getattr(item, field)
                            self.logger.info(f"item.{field} = {val}")

                    self.check_for_gadgetron_header(item)

                    inspected = True
                # --- end debug ---

                image3d[:, :, slice_idx] = item.data.squeeze()

                #np.save(f'/Users/autoneuro/Desktop/gadgetron_out_test/slice_in_{self.volume_idx+1}_{slice_idx}.npy', item.data)

                if slice_idx == dimensions[2] - 1:

                    self._volume_queue.put(np.copy(image3d))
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
            volume = self._volume_queue.get()
            volume = volume[:, :, self.config.slice_reindex]
            self.logger.info("[DAQ] Yielding volume from queue")
            yield volume

    def flush_queue(self):
        if hasattr(self, "_volume_queue") and self._volume_queue is not None:
            try:
                flushed_count = 0
                while not self._volume_queue.empty():
                    self._volume_queue.get_nowait()
                    flushed_count += 1
                self.logger.info(f"[DAQ] Flushed {flushed_count} volumes from the queue")
            except Exception as e:
                self.error_handler.handle_error(e, 'flush_queue')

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
    