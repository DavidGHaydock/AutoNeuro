#!/usr/bin/env python3
"""
Acquisition module.
Handles data acquisition from offline sources (fMRI or icEEG) or online via Gadgetron/SDK.
"""

import os
import time
import numpy as np
import nibabel as nib
from multiprocess import Process, Pipe
import gadgetron
from multiprocessing.connection import wait
from typing import Optional, Tuple, Any
from utils.error_handling import ErrorHandler


class DataAcquisition:
    """
    DataAcquisition requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self, config, logger=None, experiment_manager=None):
        self.config = config
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("DataAcquisition")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("DataAcquisition requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        self.connection = None
        self.sender_process = None
        self.is_connected = False

    def establish_connection(self) -> Optional[np.ndarray]:
        """Establish a connection to the data source with timeout support."""
        try:
            self.logger.info("Establishing data connection...")
            conn1, conn2 = Pipe()
            self.connection = conn1
            
            self.sender_process = Process(
                target=self._handle_data_stream, 
                args=(conn2,)
            )
            self.sender_process.start()
            
            # Wait for initial data with timeout
            if wait([self.connection], timeout=self.config.max_wait_time):
                self.logger.info("Waiting for initial volume")
                brain = self.connection.recv()
                if brain is None:
                    raise ConnectionError("Failed to receive initial data")
                
                self.is_connected = True
                self.logger.info("Connection established successfully.")
                return brain
            else:
                raise TimeoutError(f"Timeout waiting for initial data after {self.config.max_wait_time}s")
                
        except Exception as e:
            self.error_handler.handle_error(e, "connection establishment")
            return None

    def _handle_data_stream(self, connection) -> None:
        """Enhanced data stream handler with timing controls"""
        try:
            if self.config.offline_mode:
                self._handle_offline_fmri(connection)
            else:
                self._handle_online_fmri(connection)
                    
        except Exception as e:
            self.error_handler.handle_error(e, "data stream handling")
            connection.send(None)  # Signal error to main process

    def _handle_offline_fmri(self, connection) -> None:
        """Simulate data acquisition from stored NIfTI files."""
        try:
            folder_path = os.path.join(self.config.base_dir, 'Data', 'testData')
            self.logger.info(f"Loading offline fMRI data from: {folder_path}")
            
            nii_files = [f for f in os.listdir(folder_path) if f.endswith('.nii.gz')]
            if not nii_files:
                raise FileNotFoundError(f"No .nii.gz files found in {folder_path}")
            
            for nii_file in nii_files:
                file_path = os.path.join(folder_path, nii_file)
                self.logger.debug(f"Processing file: {nii_file}")
                
                img = nib.load(file_path)
                connection.send(img.get_fdata())
                time.sleep(self.config.tr_in_seconds) # simulating in volume timing by tr
                
            self.logger.info("Completed offline fMRI data processing")
            connection.send(None)
            
        except Exception as e:
            self.error_handler.handle_error(e, "offline fMRI processing")
            connection.send(None)

    def _handle_online_fmri(self, connection) -> None:
        """Receive data in real time from Gadgetron."""
        try:
            dimensions = self.config.image_dimensions
            self.logger.info("Initializing Gadgetron connection...")
            
            def process_gadgetron_data(gadgetron_link):
                image3d = np.zeros(dimensions)
                count = 0
                
                self.logger.info("Waiting for data from Gadgetron...")
                for item in gadgetron_link:
                    image3d[:, :, count] = item.data.squeeze()
                    if count == dimensions[2] - 1:
                        connection.send(image3d)
                        image3d = np.zeros(dimensions)
                        count = 0
                    else:
                        count += 1
            
            self.logger.info(f"Gadgetron listening on port {self.config.port_number}...")
            gadgetron.external.listen(self.config.port_number, process_gadgetron_data)
            connection.send(None)
            
        except Exception as e:
            self.error_handler.handle_error(e, "online fMRI acquisition")
            connection.send(None)
    
    
# --- Cleanup ---
    
    def cleanup(self) -> None:
        """Clean up resources."""
        try:
            # Clean up acquisition process
            if self.sender_process and self.sender_process.is_alive():
                self.sender_process.terminate()
                self.sender_process.join()
            
            if self.connection:
                self.connection.close()
            
            self.is_connected = False
            self.logger.info("Acquisition resources cleaned up")
            
        except Exception as e:
            self.error_handler.handle_error(e, "acquisition cleanup")
