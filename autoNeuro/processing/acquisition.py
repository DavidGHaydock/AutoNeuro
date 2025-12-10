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
from queue import Queue

from processing.processing import FMRIProcessor

from utils.error_handling import ErrorHandler
from utils.logging_utils import setup_child_process_logger, get_log_queue
from logging.handlers import QueueHandler

class DataAcquisition:

    def __init__(self, config, logger=None, experiment_folder=None, logs_folder=None):
        self.config = config
        self.logger = logger
        self.error_handler = ErrorHandler(self.logger)
        self.is_connected = False
        self.experiment_folder = experiment_folder
        self.logs_folder = logs_folder
        

    def run_acquisition_process(self) -> Optional[np.ndarray]:
        """
        Establish connection with scanner via Gadgetron intermediary.
        Accepts a control pipe for block control signalling (dummy/task/etc).
        """
        try:
            self.logger.info("Establishing scanner data connection...")
            
            # Create a pipe specifically for scanner data from the gadgetron
            self.acq_pipe_parent, self.acq_pipe_child = Pipe()
            
            # initialise the function that handles input data and logger sending
            self.acq_process = Process(
                target=self._handle_data_stream,
                args=(self.acq_pipe_parent, self.logs_folder, get_log_queue())
            )
            # start the process
            self.acq_process.start()
            
        except Exception as e:
            self.error_handler.handle_error(e, "scanner connection establishment")
            return None
        
    def _handle_data_stream(self, acq_pipe, logs_folder, log_queue):
        """
        Handles incoming data from the scanner pipe.
        Starts in 'dummy' mode, switches to 'task' mode when instructed.
        Waits forever for the first volume, never exits until 'shutdown' command.
        """
        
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
            
            # initialise the fmri preprocessor
            preprocessor = FMRIProcessor(logger=self.logger)
            
            # make the debugging folder
            debug_folder = os.path.join(
                self.experiment_folder,
                "debug_preprocessing"
            )
            os.makedirs(debug_folder, exist_ok=True)
            
            # calculate how many volumes to ignore at the start as dummies
            n_dummy_vols = int(np.ceil(self.config.n_dummy_seconds/self.config.tr_in_seconds))
            
            ## MAIN ACQUISITION AND PREPROCESSING LOOP
            while True:
                try:
                    # get a volume
                    raw_volume = next(volume_iter)
                    # iterate the volume indexer
                    volume_idx += 1
                    
                    if scan_start_time is None:
                        scan_start_time = time.time()
                        
                    # Compute time since first dummy volume
                    arrival_time = time.time() - scan_start_time
                    
                    self.logger.info(
                        f"[DAQ] 📡 Volume {volume_idx} ARRIVED from scanner at {arrival_time:.3f}s | shape={raw_volume.shape}")
                    
                    # DUMMY LOOP
                    # If we haven't got all the volumes yet, then we're in dummy mode
                    if volume_idx < n_dummy_vols:
                        
                        self.logger.info("[DAQ] Sending dummy volume to MAIN process for counting...")
                        # send to the main process
                        acq_pipe.send({"type": "dummy",
                                           "data": None, # don't send the data through, its not needed
                                           "volume_idx": volume_idx
                                           })
                    
                    # TASK LOOP
                    elif volume_idx >= n_dummy_vols:
                        
                        # apply initialisation to the first volume - this is where native space is created
                        if not is_initialised:
                            t0 = time.time()
                            # do preprocessing to initialise native space
                            processed, preproc_state = preprocessor.initialise(
                                raw_volume,
                                base_dir=self.config.base_dir,
                                experiment_folder=debug_folder
                            )
                            t1 = time.time()
                            self.logger.info(f"[DAQ] ⏱️ Initial preprocessing of volume {volume_idx} took {t1 - t0:.3f}s")
                            # set flag to true so this never happens again
                            is_initialised = True
                        # if the native space is initialised
                        elif is_initialised:
                            t0 = time.time()
                            # preprocess the volume that came in, registering it to the native space in the process
                            processed = preprocessor.preprocess(raw_volume, preproc_state)
                            t1 = time.time()
                            self.logger.info(f"[DAQ] ⏱️ Preprocessing volume {volume_idx} took {t1 - t0:.3f}s")
                        
                        self.logger.info("[DAQ] Sending processed volume to MAIN process...")
                        # send to the main process
                        acq_pipe.send({
                            "type": "processed",
                            "data": processed, # send the preprocessed volume.
                            "volume_idx": volume_idx
                        })
                        
                        
                except Exception as e:
                    self.error_handler.handle_error(e, "data stream + block control")

        except Exception as e:
            self.error_handler.handle_error(e, "data stream + block control")
            try:
                acq_pipe.send(None)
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
                self.logger.info("[DAQ] Yielding volume from queue")
                yield volume
        

    def cleanup(self) -> None:
        try:
            if hasattr(self, "scanner_process") and self.scanner_process and self.scanner_process.is_alive():
                self.scanner_process.terminate()
                self.scanner_process.join()
            if hasattr(self, "acq_pipe_") and self.acq_pipe:
                self.acq_pipe.close()
            self.is_connected = False
            self.logger.info("Scanner acquisition resources cleaned up")
        except Exception as e:
            self.error_handler.handle_error(e, "acquisition cleanup")