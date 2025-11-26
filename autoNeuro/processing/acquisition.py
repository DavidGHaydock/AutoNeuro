import os
import time
import numpy as np
import nibabel as nib
from multiprocessing import Process, Pipe
import threading
import gadgetron
from multiprocessing.connection import wait
from typing import Optional
import logging
import Queue

from processing.processing import FMRIProcessor

from utils.error_handling import ErrorHandler
from utils.logging_utils import setup_child_process_logger, get_log_queue
from logging.handlers import QueueHandler

class DataAcquisition:

    def __init__(self, config, logger=None, experiment_folder=None, logs_folder=None):
        self.config = config
        self.logger = logger
        self.error_handler = ErrorHandler(self.logger)
        self.connection = None
        self.sender_process = None
        self.is_connected = False
        self.control_pipe = None  # for block control
        self.experiment_folder = experiment_folder
        self.logs_folder = logs_folder

    def establish_connection(self, control_pipe=None) -> Optional[np.ndarray]:
        """
        Establish connection with scanner via Gadgetron intermediary.
        Accepts a control pipe for block control signalling (dummy/task/etc).
        """
        try:
            self.logger.info("Establishing scanner data connection...")

            # Create a pipe specifically for scanner data from the gadgetron
            scanner_pipe_parent, scanner_pipe_child = Pipe()

            # Store the parent end of the pipe
            self.scanner_pipe = scanner_pipe_parent
            if control_pipe is not None:
                self.control_pipe = control_pipe  # Save for use in child process

            # initialise the function that handles input data and logger sending
            self.scanner_process = Process(
                target=self._handle_data_stream_with_block_control,
                args=(scanner_pipe_child, control_pipe, self.logs_folder, get_log_queue())
            )
            # start the process
            self.scanner_process.start()

            # Wait for the first volume for user defined max wait time
            if wait([self.scanner_pipe], timeout=self.config.max_wait_time):
                self.logger.info("Waiting for initial volume...")
                
                # when it is received
                msg = self.scanner_pipe.recv()
                
                # Expect a dict: {type: "dummy_ack"} or {type: "processed", data: ...}
                if msg is None:
                    raise ConnectionError("Failed to receive initial data from scanner.")
                    
                if isinstance(msg, dict) and msg.get("type") == "processed":
                    self.is_connected = True
                    self.logger.info("Scanner connection established successfully.")
                    # return volume
                    return msg["data"]
                elif isinstance(msg, dict) and msg.get("type") == "dummy_ack":
                    self.is_connected = True
                    self.logger.info("Scanner connection established successfully (dummy ack).")
                    return None  # First phase is dummy, so no volume
                else:
                    raise ConnectionError("Unrecognized message from scanner process.")
            else:
                raise TimeoutError(f"Timeout waiting for initial data after {self.config.max_wait_time}s")
                
        except Exception as e:
            self.error_handler.handle_error(e, "scanner connection establishment")
            return None
        
    def _handle_data_stream_with_block_control(self, scanner_pipe, control_pipe, logs_folder, log_queue):
        """
        Handles incoming data from the scanner pipe and block control messages.
        Starts in 'dummy' mode, switches to 'task' mode when instructed.
        Waits forever for the first volume, never exits until 'shutdown' command.
        """
        
        block_id = 0
        
        # --- Set up proper child process logging ---
        logger = setup_child_process_logger(
            logs_dir=logs_folder,
            logger_name="AcquisitionProcess",
            add_console_handler=False  # don't print to child's console
        )
        
        # Add a QueueHandler to send logs back to the parent process
        if log_queue is not None:
            qh = QueueHandler(log_queue)
            qh.setLevel(logging.INFO)
            logger.addHandler(qh)
            
        self.logger = logger
        self.logger.info("[Acquisition] Child process logger initialized and connected to parent QueueListener.")
        
        try:
            preprocessor = None
            preproc_state = None
            is_initialised = False
            mode = "dummy"
            scan_start_time = None
            volume_idx = 0
            
            # --- Choose appropriate generator ---
            if self.config.offline_mode:
                self.logger.info("[Acquisition] Using OFFLINE volume generator")
                volume_iter = self._offline_volume_generator()
            else:
                self.logger.info("[Acquisition] Using ONLINE volume generator (Gadgetron)")
                volume_iter = self._online_volume_generator_threaded()
            self.logger.info("[Acquisition] Acquisition loop started in DUMMY mode.")
            
            first_volume_received = False
            
            while True:
                # --- 1️ Always check for control commands FIRST ---
                got_command = False
                if control_pipe is not None:
                    while control_pipe.poll():
                        ctrl_msg = control_pipe.recv()
                        got_command = True
                        
                        # --- Backward compatibility: allow legacy strings ---
                        if isinstance(ctrl_msg, str):
                            ctrl_msg = {"command": ctrl_msg}
                            logger.info(f'RECEIVED CONTROL COMMAND: {ctrl_msg}')
                            
                        if isinstance(ctrl_msg, dict):
                            cmd = ctrl_msg.get("command")
                            if cmd == "dummy":
                                mode = "dummy"
                                block_id = ctrl_msg.get("block_id", block_id)
                                self.logger.info(f"[Acquisition] Switched mode to DUMMY (block_id={block_id})")
                                scanner_pipe.send({"type": "mode", "value": "dummy", "block_id": block_id})
                                
                            elif cmd == "start_task":
                                mode = "task"
                                block_id = ctrl_msg.get("block_id", block_id)
                                self.logger.info(f"[Acquisition] Switched mode to TASK (block_id={block_id})")
                                # Send confirmation on SCANNER PIPE
                                scanner_pipe.send({
                                    "type": "mode_confirmed",
                                    "mode": "task",
                                    "block_id": block_id
                                })
                                
                                preprocessor = FMRIProcessor(logger=logger)
                                is_initialised = False
                                scanner_pipe.send({"type": "mode", "value": "task", "block_id": block_id})
                                
                            elif cmd == "shutdown":
                                self.logger.info("[Acquisition] Shutdown signal received. Exiting loop.")
                                return
                            else:
                                self.logger.warning(f"[Acquisition] Unknown control command: {ctrl_msg}")
                                
                # --- 2️ If no command and still dummy, yield briefly ---
                if mode == "dummy" and not got_command and not (control_pipe and control_pipe.poll()):
                    time.sleep(0.01)
                    
                # --- 3️ Now try to get the next volume ---
                try:
                    raw_volume = next(volume_iter)
                    if not first_volume_received:
                        self.logger.info("[Acquisition] *** FIRST VOLUME received from scanner/generator ***")
                        first_volume_received = True
                    volume_idx += 1

                    if scan_start_time is None:
                        scan_start_time = time.time()

                    # Compute time since first dummy volume
                    arrival_time = time.time() - scan_start_time

                    self.logger.info(
                        f"[DAQ] 📡 Volume {volume_idx} ARRIVED from scanner at {arrival_time:.3f}s (mode={mode}) | shape={raw_volume.shape}")

                except StopIteration:
                    # No volume yet, wait and keep retrying until first_volume_received or shutdown
                    time.sleep(0.1)
                    continue

                # --- 4️ Process based on mode ---
                if mode == "dummy":
                    scanner_pipe.send({"type": "dummy_ack",
                                       "volume_idx": volume_idx,
                                       "block_id": block_id,
                                       "mode": mode
                                       })
                    continue

                elif mode == "task":
                    debug_folder = os.path.join(
                        self.experiment_folder,
                        "debug_preprocessing"
                    )
                    os.makedirs(debug_folder, exist_ok=True)

                    if not is_initialised:
                        t0 = time.time()
                        processed, preproc_state = preprocessor.initialise(
                            raw_volume,
                            base_dir=self.config.base_dir,
                            experiment_folder=debug_folder
                        )
                        t1 = time.time()
                        self.logger.info(f"[DAQ] ⏱️ Initial preprocessing of volume {volume_idx} took {t1 - t0:.3f}s")
                        is_initialised = True
                    else:
                        t0 = time.time()
                        processed = preprocessor.preprocess(raw_volume, preproc_state)
                        t1 = time.time()
                        self.logger.info(f"[DAQ] ⏱️ Preprocessing volume {volume_idx} took {t1 - t0:.3f}s")

                    scanner_pipe.send({
                        "type": "processed",
                        "data": processed,
                        "volume_idx": volume_idx,
                        "block_id": block_id,
                        "mode": mode
                    })

                else:
                    self.logger.warning(f"[Acquisition] Unknown mode '{mode}', skipping volume.")
                    time.sleep(0.01)

        except Exception as e:
            self.error_handler.handle_error(e, "data stream + block control")
            try:
                scanner_pipe.send(None)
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

    def _online_volume_generator_threaded(self):
        """
        Yields raw volumes from live scanner via Gadgetron, using a background thread for listen.
        Waits forever for first data.
        """
        dimensions = self.config.image_dimensions
        queue = Queue()
        #queue = []

        def process_gadgetron_data(gadgetron_link):
            image3d = np.zeros(dimensions)
            slice_idx = 0
            for item in gadgetron_link:
                image3d[:, :, slice_idx] = item.data.squeeze()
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
                self.logger.info(f"[DAQ] Yielding volume from queue")
                yield volume
        

    def cleanup(self) -> None:
        try:
            if hasattr(self, "scanner_process") and self.scanner_process and self.scanner_process.is_alive():
                self.scanner_process.terminate()
                self.scanner_process.join()
            if hasattr(self, "scanner_pipe") and self.scanner_pipe:
                self.scanner_pipe.close()
            self.is_connected = False
            self.logger.info("Scanner acquisition resources cleaned up")
        except Exception as e:
            self.error_handler.handle_error(e, "acquisition cleanup")