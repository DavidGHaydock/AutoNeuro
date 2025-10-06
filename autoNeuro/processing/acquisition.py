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
                if self.config.modality.lower() == 'fmri':
                    self._handle_offline_fmri(connection)
                elif self.config.modality.lower() == 'eeg':
                    self._handle_offline_eeg(connection)
            else:
                if self.config.modality.lower() == 'fmri':
                    self._handle_online_fmri(connection)
                elif self.config.modality.lower() == 'eeg':
                    self._handle_online_eeg(connection)
                    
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
                time.sleep(self.config.tr_in_seconds)
                
            self.logger.info("Completed offline fMRI data processing")
            connection.send(None)
            
        except Exception as e:
            self.error_handler.handle_error(e, "offline fMRI processing")
            connection.send(None)

    def _handle_online_fmri(self, connection) -> None:
        """Receive data in real time from Gadgetron."""
        try:
            dimensions = (64, 64, 32)  # Standard dimensions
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

    def _create_sample_eeg_data(self, eeg_path: str) -> None:
        """Create sample EEG data for testing."""
        try:
            self.logger.info("Creating sample EEG data...")
            # Create sample data: 64 channels, 1000 samples
            sample_data = np.random.randn(64, 1000)
            sample_file = os.path.join(eeg_path, 'sample_eeg.npy')
            np.save(sample_file, sample_data)
            self.logger.info(f"Created sample EEG data at: {sample_file}")
        except Exception as e:
            self.error_handler.handle_error(e, "sample data creation")

    def _handle_offline_eeg(self, connection) -> None:
        """Handle offline icEEG data."""
        try:
            eeg_path = str(os.path.join(self.config.base_dir, "Data", "eegData"))
            self.logger.info(f"Loading offline EEG data from: {eeg_path}")
            
            # Create directory if it doesn't exist
            os.makedirs(eeg_path, exist_ok=True)
            
            data_files = [str(f) for f in os.listdir(eeg_path) if str(f).endswith('.npy')]
            if not data_files:
                print(f"######################### NO DATA FILES found in {eeg_path}")
                self._create_sample_eeg_data(eeg_path)
                data_files = [str(f) for f in os.listdir(eeg_path) if str(f).endswith('.npy')]
            
            # Calculate required data length
            min_required_samples = int(self.config.experiment_duration * 
                                    self.config.eeg_sampling_rate)
            total_samples = self._count_total_samples(eeg_path, data_files)
            
            self.logger.info(f"Total data available: {total_samples/self.config.eeg_sampling_rate:.2f} seconds")
            self.logger.info(f"Minimum required: {self.config.experiment_duration:.2f} seconds")
            
            if total_samples < min_required_samples:
                self.logger.warning("Not enough data for full experiment duration - will loop data")
            
            self._stream_eeg_data(connection, eeg_path, data_files, min_required_samples)
            
        except Exception as e:
            self.error_handler.handle_error(e, "offline EEG processing")
            connection.send(None)

    def _count_total_samples(self, eeg_path: str, data_files: list) -> int:
        """Count total available samples across all files."""
        total_samples = 0
        for data_file in data_files:
            eeg_data = np.load(os.path.join(eeg_path, data_file))
            _, len_data = np.shape(eeg_data)
            total_samples += len_data
        return total_samples

    def _stream_eeg_data(self, connection, eeg_path: str, data_files: list,
                        min_required_samples: int) -> None:
        """Stream EEG data from files."""
        try:
            window_samples = int(self.config.eeg_window_size * self.config.eeg_sampling_rate)
            samples_sent = 0
            total_samples_streamed_this_loop = 0

            self.logger.info(f"Starting EEG stream. Window size: {window_samples} samples.") # Debug

            while samples_sent < min_required_samples:
                self.logger.debug(f"Starting new loop through data files. Samples sent so far: {samples_sent}") # Debug
                total_samples_streamed_this_loop = 0 # Reset for this file loop
                for data_file in data_files:
                    self.logger.debug(f"Loading data file: {data_file}") # Debug
                    eeg_data = np.load(os.path.join(eeg_path, data_file))
                    _, len_data = np.shape(eeg_data)
                    self.logger.debug(f"File {data_file} has {len_data} samples.") # Debug

                    for i in range(0, len_data, window_samples):
                        window = eeg_data[:, i:i+window_samples]

                        # --- Detailed Window Logging START ---
                        start_index = i
                        end_index = i + window_samples
                        log_msg = f"Reading window: File='{data_file}', Index=[{start_index}:{end_index}], Shape={window.shape}"
                        if window.shape[1] == window_samples: # Check if window is full
                             log_msg += f", Mean={np.mean(window):.4f}, Std={np.std(window):.4f}"
                             self.logger.debug(log_msg) # Log full window details
                             connection.send(window)
                             samples_sent += window_samples
                             total_samples_streamed_this_loop += window_samples
                             time.sleep(self.config.eeg_window_size)
                        else:
                             # Log skipped partial window at the end
                             self.logger.warning(f"Skipping partial window at end of {data_file}. Index=[{start_index}:{end_index}], Shape={window.shape}")
                        # --- Detailed Window Logging END ---

                        if samples_sent >= min_required_samples:
                            self.logger.info(f"\nSent required {samples_sent/self.config.eeg_sampling_rate:.2f} seconds of data. Stopping stream.")
                            connection.send(None)
                            return

                    self.logger.debug(f"Finished processing file {data_file}.") # Debug

                if total_samples_streamed_this_loop == 0:
                    self.logger.error("Streamed 0 samples in the last loop through files. Data source might be empty or looping incorrectly. Stopping.")
                    connection.send(None)
                    return
                if samples_sent < min_required_samples:
                     self.logger.warning(f"Looped through all data files. Total sent: {samples_sent}. Required: {min_required_samples}. Looping again.")

            # This point should ideally not be reached if min_required_samples logic is correct
            self.logger.info("Finished streaming EEG data (reached end of while loop).")
            connection.send(None)

        except Exception as e:
            self.error_handler.handle_error(e, "EEG data streaming")
            connection.send(None)

# --- Online EEG Acquisition with SDK Streaming ---

    def _handle_online_eeg(self, connection) -> None:
        """Handle online EEG data acquisition using direct ZMQ connection - like fMRI pattern."""
        try:
            import zmq
            import struct
            import numpy as np
            from collections import deque
            
            self.logger.info("Starting online EEG data acquisition...")
            
            # === ZMQ CONNECTION SETUP (from zmq-sub.py lines 40-42, 56-58) ===
            context = zmq.Context()
            socket = context.socket(zmq.SUB)
            socket.connect(f"tcp://{self.config.eeg_device_ip}:{self.config.eeg_data_port}")
            socket.setsockopt_string(zmq.SUBSCRIBE, "NWData")
            
            self.logger.info(f"Connected to EEG device at {self.config.eeg_device_ip}:{self.config.eeg_data_port}")
            
            # === DATA PROCESSING VARIABLES (from zmq-sub.py lines 26-37) ===
            num_unprocessed_samples = 0
            batch_size = self.config.eeg_sdk_batch_size
            channels = self.config.eeg_channel_list
            
            # Queues for zmq messages (from zmq-sub.py lines 33-37)
            batches_of_samples = deque()
            batches_of_stamps = deque()
            stamps = deque()
            samples = deque()
            
            # Byte format variables (from zmq-sub.py lines 29-30)
            byte_fmt_samples = None
            byte_fmt_stamps = None
            
            # === DATA COLLECTION VARIABLES (EEG window timing) ===
            data_buffer = deque()
            # Use config values for data point timing
            data_point_interval = self.config.eeg_window_size  # Use config window size
            samples_per_data_point = int(data_point_interval * self.config.eeg_sampling_rate)
            data_point_count = 0
            
            # Send initial data immediately (like fMRI does)
            initial_eeg_data = np.zeros((3, 1000))  # 3 channels, 1000 samples - zeros to avoid confusion
            self.logger.info("Sending initial EEG data to pipeline")
            connection.send(initial_eeg_data)
            
            self.logger.info("Waiting for EEG data...")
            
            # === MAIN DATA PROCESSING LOOP (from zmq-sub.py lines 71-135) ===
            while True:
                try:
                    # Receive message with timeout (from zmq-sub.py on_recv_msg)
                    if socket.poll(1000):  # 1 second timeout
                        msg = socket.recv_multipart()
                        
                        if len(msg) >= 5:  # Ensure we have all message parts
                            # === MESSAGE PARSING (from zmq-sub.py lines 73-76) ===
                            sub_topic = msg[0]  # topic
                            msg_num_chan = struct.unpack('<I', msg[1])[0]  # number of channels
                            msg_num_samp = struct.unpack('<I', msg[2])[0]  # number of samples
                            msg_stamps = msg[3]  # timestamp bytes
                            msg_samples = msg[4]  # sample data bytes
                            
                            num_unprocessed_samples += msg_num_samp
                            
                            # === COLLECT DATA/STAMPS (from zmq-sub.py lines 79-81) ===
                            batches_of_samples.append(msg_samples)
                            batches_of_stamps.append(msg_stamps)
                            
                            # === PROCESS ONE BATCH AT A TIME (from zmq-sub.py lines 84-135) ===
                            while num_unprocessed_samples >= batch_size:
                                # Set byte format once (from zmq-sub.py lines 86-90)
                                if byte_fmt_samples is None:
                                    num_floats = len(msg_samples) // 4  # 4 bytes per float
                                    assert num_floats == msg_num_chan * msg_num_samp
                                    byte_fmt_samples = f"<{num_floats}f"  # little-endian floats
                                    byte_fmt_stamps = f"<{msg_num_samp}Q"  # little-endian unsigned long long
                                
                                # Process batches (from zmq-sub.py lines 95-115)
                                while batches_of_samples and len(samples) < batch_size:
                                    proxy_batch_stamps = batches_of_stamps.popleft()
                                    proxy_batch_samples = batches_of_samples.popleft()
                                    
                                    # Unpack data (from zmq-sub.py lines 98-99)
                                    proxy_batch_stamps_unpacked = list(struct.unpack(byte_fmt_stamps, proxy_batch_stamps))
                                    proxy_batch_samples_unpacked = list(struct.unpack(byte_fmt_samples, proxy_batch_samples))
                                    
                                    # Add stamps to queue (from zmq-sub.py line 102)
                                    stamps.extend(proxy_batch_stamps_unpacked)
                                    
                                    # Add samples to queue (from zmq-sub.py lines 104-115)
                                    if channels is not None:
                                        # Filter channels (from zmq-sub.py lines 106-111)
                                        list_of_channels = [proxy_batch_samples_unpacked[i::msg_num_chan] for i in channels]
                                        list_of_samples = list(map(list, zip(*list_of_channels)))
                                        samples.extend(list_of_samples)
                                    else:
                                        # Use all channels (from zmq-sub.py line 114)
                                        list_of_samples = np.reshape(proxy_batch_samples_unpacked, (msg_num_samp, msg_num_chan))
                                        samples.extend(list_of_samples)
                                
                                # === EXTRACT BATCH (from zmq-sub.py lines 125-126) ===
                                if len(samples) >= batch_size:
                                    sdk_batch_stamps = [stamps.popleft() for _ in range(batch_size)]
                                    sdk_batch_samples = [samples.popleft() for _ in range(batch_size)]
                                    
                                    # === DATA POINT ACCUMULATION (EEG window timing) ===
                                    # Convert batch to numpy array
                                    batch_data = np.array(sdk_batch_samples).T  # (channels, batch_size)
                                    
                                    # Add to data buffer
                                    for i in range(batch_data.shape[1]):
                                        data_buffer.append(batch_data[:, i])
                                    
                                    # Check if we have enough for a data point (EEG window)
                                    if len(data_buffer) >= samples_per_data_point:
                                        # Extract data point (EEG window)
                                        data_point_data = np.array([data_buffer.popleft() for _ in range(samples_per_data_point)]).T
                                        data_point_count += 1
                                        
                                        # Log detailed information about the data point
                                        self.logger.info(f"Created EEG data point {data_point_count}: {data_point_data.shape}")
                                        self.logger.info(f"  - Data type: {data_point_data.dtype}")
                                        self.logger.info(f"  - Data range: [{data_point_data.min():.4f}, {data_point_data.max():.4f}]")
                                        self.logger.info(f"  - Data mean: {data_point_data.mean():.4f}")
                                        
                                        # Send data point to main process (like fMRI sends image3d)
                                        connection.send(data_point_data)
                                    
                                    num_unprocessed_samples -= batch_size
                    
                except zmq.Again:
                    # Timeout - continue waiting
                    continue
                except Exception as e:
                    self.logger.error(f"Error processing EEG data: {e}")
                    break
            
            # === CLEANUP (from zmq-sub.py) ===
            socket.close()
            context.term()
            self.logger.info("EEG data acquisition completed")
            connection.send(None)  # Signal end of data
            
        except Exception as e:
            self.error_handler.handle_error(e, "online EEG acquisition")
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


# Convenience functions for backward compatibility
def get_base_directory() -> str:
    """Return the base directory of the project."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, "../../"))


def establish_connection(config):
    """Legacy function for establishing connection."""
    acquisition = DataAcquisition(config)
    return acquisition.establish_connection()
