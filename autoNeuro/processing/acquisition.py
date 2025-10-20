

import os
import time
import numpy as np
import nibabel as nib
from multiprocess import Process, Pipe
import gadgetron
from multiprocessing.connection import wait
from typing import Optional

from processing.processing import FMRIProcessor
from utils.error_handling import ErrorHandler

class DataAcquisition:
    
    def __init__(self, config, logger=None, experiment_manager=None):
        self.config = config
        self.logger = logger
        self.error_handler = ErrorHandler(self.logger)
        self.connection = None
        self.sender_process = None
        self.is_connected = False

    def establish_connection(self) -> Optional[np.ndarray]:
        """
        Establish connection with scanner via Gadgetron intermediary.
        """
        try:
            self.logger.info("Establishing scanner data connection...")
    
            # Create a pipe specifically for scanner data from the gadgetron
            scanner_pipe_parent, scanner_pipe_child = Pipe()
    
            # Store the parent end of the pipe
            self.scanner_pipe = scanner_pipe_parent
            
            # initialise the function that handles input data
            self.scanner_process = Process(
                target=self._handle_data_stream_with_preprocessing,
                args=(scanner_pipe_child,)
            )
            # start the process
            self.scanner_process.start()
    
            # Wait for the first  for user defined max wait time
            if wait([self.scanner_pipe], timeout=self.config.max_wait_time):
                self.logger.info("Waiting for initial volume...")
                
                # when it is received
                brain = self.scanner_pipe.recv()
                
                # if received None, kill process
                if brain is None:
                    raise ConnectionError("Failed to receive initial preprocessed data from scanner.")
                
                # if received, set flag on connection to true
                self.is_connected = True
                self.logger.info("Scanner connection established successfully.")
                # return volume 
                return brain
            else:
                raise TimeoutError(f"Timeout waiting for initial data after {self.config.max_wait_time}s")

        except Exception as e:
            self.error_handler.handle_error(e, "scanner connection establishment")
            return None

    def _handle_data_stream_with_preprocessing(self, scanner_pipe):
        """
        Handles incoming data from the scanner pipe and preprocesses it.
        Dispatches to offline or online processing depending on config.
        """
        try:
            # initialise the preprocesspr
            preprocessor = FMRIProcessor(logger=None)
            preproc_state = None
            
            # flag for initial volume handling
            self.is_initialised = False
            
            # initialise for bandpassing
            buffer = []
            window_size = getattr(self.config, "bandpass_window_size", 0)
    
            # run in either online or offline mode based on user config
            if self.config.offline_mode:
                self._process_offline_scanner_data(scanner_pipe, preprocessor, preproc_state, buffer, window_size)
            else:
                self._process_online_scanner_data(scanner_pipe, preprocessor, preproc_state, buffer, window_size)
    
        except Exception as e:
            self.error_handler.handle_error(e, "data stream + preprocessing")
            scanner_pipe.send(None)


    def _process_offline_scanner_data(self, scanner_pipe, preprocessor, preproc_state, buffer, window_size):
        """
        Loads .nii.gz volumes from offline test data and preprocesses them sequentially.
        Simulates real-time TR intervals.
        """
        
        # get the test data folder path
        folder_path = os.path.join(self.config.base_dir, 'Data', 'testData')
        # get all nifti files in test folder
        nii_files = [f for f in os.listdir(folder_path) if f.endswith('.nii.gz')]
    
        if not nii_files:
            raise FileNotFoundError(f"No .nii.gz files found in {folder_path}. Add some!")
    
        # for each volume in the test folder
        for idx, nii_file in enumerate(nii_files):
            # get the volume and load it
            file_path = os.path.join(folder_path, nii_file)
            img = nib.load(file_path)
            raw_volume = img.get_fdata()
    
            # if the first volume hasn't been initialised as native space
            # and hasn't been preprocessed, do it
            if not self.is_initialised:
                processed, preproc_state = preprocessor.initialise(
                    raw_volume,
                    base_dir=self.config.base_dir,
                    experiment_folder=getattr(self.config, "experiment_folder", None)
                )
                # set flag for initialisation to true for following volumes
                self.is_initialised = True
            
            # if we've already initialised the first volume
            else:
                # preprocess the volume
                processed = preprocessor.preprocess(raw_volume, preproc_state)
            
            # send the preprocessed volume over the pipe to the main process
            scanner_pipe.send(processed)
            # simulate TR delay
            time.sleep(self.config.tr_in_seconds)  
            
        # signal end of data
        scanner_pipe.send(None)

    def _process_online_scanner_data(self, scanner_pipe, preprocessor, preproc_state, buffer, window_size):
        """
        Handles live data streaming from Gadgetron, reconstructs volumes slice-by-slice,
        and preprocesses them in real-time.
        """
        
        # get the dimensions of the expected in volume from the user config
        dimensions = self.config.image_dimensions
    
        
        def process_gadgetron_data(gadgetron_link):
            """
            Receives, organises and preprocesses in-volumes from the scanner.
            """
            
            # initialise storage with user defined number of dimensions
            image3d = np.zeros(dimensions)
            # current slice index
            slice_idx = 0
            
            # for each received volume from the gadegtron
            for item in gadgetron_link:
                # append it the z-slice
                image3d[:, :, slice_idx] = item.data.squeeze()
                
                # if the whole volume is received
                if slice_idx == dimensions[2] - 1:
                    # we have our full volume
                    raw_volume = image3d
                    
                    # if we haven't initialised the first volume
                    if not self.is_initialised:
                        
                        # initialise native space and preprocess
                        processed, preproc_state = preprocessor.initialise(
                            raw_volume,
                            base_dir=self.config.base_dir,
                            experiment_folder=getattr(self.config, "experiment_folder", None)
                        )
                        # set initialisation flag to true for subsequent volumes
                        self.is_initialised = True
                    
                    # if it has been initialised
                    else:
                        # preprocess the volume
                        processed = preprocessor.preprocess(raw_volume, preproc_state)
                    
                    # send the preprocessed volume across the pipe to the main process
                    scanner_pipe.send(processed)
                    
                    # reset the storage and indexing for the next volumes to come in
                    image3d = np.zeros(dimensions)
                    slice_idx = 0
                
                # loop under we have the expected number of slices for the volume
                else:
                    slice_idx += 1
    
        # Listen for incoming slices and process them as they arrive
        gadgetron.external.listen(self.config.port_number, process_gadgetron_data)
    
        # If no input is received, signal the end of the stream
        scanner_pipe.send(None)


    def cleanup(self) -> None:
        try:
            
            # terminate the process at the end of application run.
            if self.scanner_process and self.scanner_process.is_alive():
                self.scanner_process.terminate()
                self.scanner_process.join()
            if self.scanner_pipe:
                self.scanner_pipe.close()
            self.is_connected = False
            self.logger.info("Scanner acquisition resources cleaned up")
        except Exception as e:
            self.error_handler.handle_error(e, "acquisition cleanup")
