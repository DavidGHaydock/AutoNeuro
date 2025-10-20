import os
import time
import numpy as np
import nibabel as nib
from multiprocessing import Process, Pipe
import gadgetron
from multiprocessing.connection import wait
from typing import Optional
import logging

from processing.processing import FMRIProcessor
from utils.error_handling import ErrorHandler

class DataAcquisition:
    
    def __init__(self, config, logger=None, experiment_folder=None):
        self.config = config
        self.logger = logger
        self.error_handler = ErrorHandler(self.logger)
        self.connection = None
        self.sender_process = None
        self.is_connected = False
        self.control_pipe = None  # for block control
        self.experiment_folder = experiment_folder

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
            
            # initialise the function that handles input data
            self.scanner_process = Process(
                target=self._handle_data_stream_with_block_control,
                args=(scanner_pipe_child, control_pipe)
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

    def _handle_data_stream_with_block_control(self, scanner_pipe, control_pipe):
        """
        Handles incoming data from the scanner pipe and block control messages.
        Starts in 'dummy' mode, switches to 'task' mode when instructed.
        """
        # Ensure logging goes to the terminal
        logger = logging.getLogger("AcquisitionProcess")
        logger.setLevel(logging.INFO)
        if not logger.hasHandlers():
            ch = logging.StreamHandler()
            ch.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s %(processName)s %(levelname)s: %(message)s')
            ch.setFormatter(formatter)
            logger.addHandler(ch)
        self.logger = logger
        try:
            preprocessor = None
            preproc_state = None
            is_initialised = False
            mode = "dummy"
            scan_start_time = None
            volume_idx = 0
    
            if self.config.offline_mode:
                volume_iter = self._offline_volume_generator()
            else:
                volume_iter = self._online_volume_generator()
    
            if self.logger:
                self.logger.info("[Acquisition] Acquisition loop started in DUMMY mode.")
    
            while True:
                # --- 1️ Always check for control commands FIRST ---
                got_command = False
                if control_pipe is not None:
                    while control_pipe.poll():
                        ctrl_msg = control_pipe.recv()
                        got_command = True
    
                        if ctrl_msg == "dummy":
                            mode = "dummy"
                            if self.logger:
                                self.logger.info("[Acquisition] Switched mode to DUMMY")
                            try:
                                control_pipe.send({"type": "mode", "value": "dummy"})
                            except:
                                pass
    
                        elif ctrl_msg == "start_task":
                            mode = "task"
                            if self.logger:
                                self.logger.info("[Acquisition] Switched mode to TASK")
                            preprocessor = FMRIProcessor(logger=None)
                            is_initialised = False
                            try:
                                control_pipe.send({"type": "mode", "value": "task"})
                            except:
                                pass
    
                        elif ctrl_msg == "shutdown":
                            if self.logger:
                                self.logger.info("[Acquisition] Shutdown signal received. Exiting loop.")
                            return
    
                        else:
                            if self.logger:
                                self.logger.warning(f"[Acquisition] Unknown control command: {ctrl_msg}")
    
                # --- 2️ If no command and still dummy, yield briefly ---
                if mode == "dummy" and not got_command and not control_pipe.poll():
                    time.sleep(0.01)
    
                # --- 3️ Now try to get the next volume ---
                try:
                    raw_volume = next(volume_iter)
                    volume_idx += 1
                    
                    if scan_start_time is None:
                        scan_start_time = time.time()
                        
                    # Compute time since first dummy volume
                    arrival_time = time.time() - scan_start_time
                    
                    if self.logger:
                        self.logger.info(
                            self.logger.info(f"[DAQ] 📡 Volume {volume_idx} ARRIVED at {arrival_time:.3f}s (mode={mode}) | shape={raw_volume.shape}")
                        )
                except StopIteration:
                    if self.logger:
                        self.logger.info("[Acquisition] No more volumes available. Ending acquisition.")
                    scanner_pipe.send(None)
                    break
                
                    
                # --- 4️ Process based on mode ---
                if mode == "dummy":
                    scanner_pipe.send({"type": "dummy_ack"})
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
                        if self.logger:
                            self.logger.info(f"[DAQ] ⏱️ Initial preprocessing took {t1 - t0:.3f}s")
                        is_initialised = True
                    else:
                        t0 = time.time()
                        processed = preprocessor.preprocess(raw_volume, preproc_state)
                        t1 = time.time()
                        if self.logger:
                            self.logger.info(f"[DAQ] ⏱️ Preprocessing volume {volume_idx} took {t1 - t0:.3f}s")
    
                    scanner_pipe.send({"type": "processed", "data": processed})
    
                else:
                    if self.logger:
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

    def _online_volume_generator(self):
        """
        Yields raw volumes from live scanner via Gadgetron.
        """
        dimensions = self.config.image_dimensions
        queue = []

        def process_gadgetron_data(gadgetron_link):
            image3d = np.zeros(dimensions)
            slice_idx = 0
            for item in gadgetron_link:
                image3d[:, :, slice_idx] = item.data.squeeze()
                if slice_idx == dimensions[2] - 1:
                    queue.append(np.copy(image3d))
                    image3d = np.zeros(dimensions)
                    slice_idx = 0
                else:
                    slice_idx += 1

        # Listen in background thread/process
        gadgetron.external.listen(self.config.port_number, process_gadgetron_data)

        # Yield as queue fills
        while True:
            if queue:
                yield queue.pop(0)
            else:
                time.sleep(0.01)  # Wait for next volume

    def cleanup(self) -> None:
        try:
            if self.scanner_process and self.scanner_process.is_alive():
                self.scanner_process.terminate()
                self.scanner_process.join()
            if self.scanner_pipe:
                self.scanner_pipe.close()
            self.is_connected = False
            self.logger.info("Scanner acquisition resources cleaned up")
        except Exception as e:
            self.error_handler.handle_error(e, "acquisition cleanup")
