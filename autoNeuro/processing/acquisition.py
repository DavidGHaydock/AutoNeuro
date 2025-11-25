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
from utils.logging_utils import setup_child_process_logger, get_log_queue
from logging.handlers import QueueHandler

def _acquisition_worker(config, preprocess_pipe, logger, experiment_folder):
    """
    Acquires slices from Gadgetron and sends full volumes via pipe.
    Sends dummy_ack instead of raw data during dummy blocks.
    """
    logger = setup_child_process_logger(
        logs_dir=experiment_folder,
        logger_name="AcquisitionProcess",
        add_console_handler=False
    )

    dimensions = config.image_dimensions
    image3d = np.zeros(dimensions)
    slice_idx = 0
    volume_idx = 0
    block_id = 0
    mode = "task"  # Default to "task" - you may track mode externally!

    def process_gadgetron_data(gadgetron_link):
        nonlocal image3d, slice_idx, volume_idx, mode, block_id
        logger.info("[AcquisitionWorker] Listening for scanner data...")
        for item in gadgetron_link:
            image3d[:, :, slice_idx] = item.data.squeeze()
            if slice_idx == dimensions[2] - 1:
                volume_idx += 1

                # -- MODE LOGIC START --
                # Here you can add checks, e.g., poll a pipe for block mode, or use a list of dummy indices, etc.
                # For demonstration, let's say you alternately switch dummy/task.
                if mode == "dummy":
                    logger.info(f"[AcquisitionWorker] Sending dummy_ack for volume {volume_idx}")
                    preprocess_pipe.send({
                        "type": "dummy_ack",
                        "volume_idx": volume_idx,
                        "block_id": block_id,
                        "mode": "dummy"
                    })
                else:  # mode == "task"
                    logger.info(f"[AcquisitionWorker] Sending raw volume {volume_idx}")
                    preprocess_pipe.send({
                        "type": "raw",
                        "data": np.copy(image3d),
                        "volume_idx": volume_idx,
                        "block_id": block_id,
                        "mode": "task"
                    })
                # -- MODE LOGIC END --

                image3d = np.zeros(dimensions)
                slice_idx = 0
            else:
                slice_idx += 1
        preprocess_pipe.send(None)  # signal completion

    gadgetron.external.listen(config.port_number, process_gadgetron_data)

def _preprocessing_worker(preprocess_pipe, scanner_pipe, config, experiment_folder, logs_folder, log_queue):
    logger = setup_child_process_logger(
        logs_dir=logs_folder,
        logger_name="PreprocessingProcess",
        add_console_handler=False
    )
    if log_queue is not None:
        qh = QueueHandler(log_queue)
        qh.setLevel(logging.INFO)
        logger.addHandler(qh)
    processor = FMRIProcessor(logger=logger)
    is_initialised = False
    preproc_state = None
    while True:
        msg = preprocess_pipe.recv()
        if msg is None or msg.get("type") == "done":
            break

        # PASS DUMMY ACK TO MAIN (no processing, just relay)
        if msg.get("type") == "dummy_ack":
            logger.info("[PreprocessingWorker] Forwarding dummy_ack to main.")
            scanner_pipe.send(msg)
            continue

        # FORWARD MODE CONFIRMED MESSAGES TOO
        if msg.get("type") == "mode_confirmed":
            logger.info("[PreprocessingWorker] Forwarding mode_confirmed to main.")
            scanner_pipe.send(msg)
            continue

        # PROCESS ONLY REAL VOLUMES IN TASK MODE
        if msg.get("type") == "raw":
            volume_idx = msg.get("volume_idx")
            block_id = msg.get("block_id")
            mode = msg.get("mode", "task")
            raw_volume = msg.get("data")
            debug_folder = os.path.join(experiment_folder, "debug_preprocessing")
            os.makedirs(debug_folder, exist_ok=True)
            if not is_initialised:
                processed, preproc_state = processor.initialise(
                    raw_volume,
                    base_dir=config.base_dir,
                    experiment_folder=debug_folder
                )
                is_initialised = True
            else:
                processed = processor.preprocess(raw_volume, preproc_state)
            scanner_pipe.send({
                "type": "processed",
                "data": processed,
                "volume_idx": volume_idx,
                "block_id": block_id,
                "mode": mode
            })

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
        Starts acquisition and preprocessing processes.
        Acquisition sends volumes by pipe to preprocessing, which sends processed to main.
        """
        try:
            self.logger.info("[establish_connection] Attempting to establish scanner data connection...")
            preprocess_pipe_parent, preprocess_pipe_child = Pipe()
            scanner_pipe_parent, scanner_pipe_child = Pipe()
            self.scanner_pipe = scanner_pipe_parent

            log_queue = get_log_queue()

            # Start preprocessing process
            self.preprocess_worker = Process(
                target=_preprocessing_worker,
                args=(preprocess_pipe_child, scanner_pipe_child, self.config, self.experiment_folder, self.logs_folder, log_queue)
            )
            self.preprocess_worker.start()
            self.logger.info("[DAQ] Preprocessing worker started.")

            # Start acquisition process
            self.scanner_process = Process(
                target=_acquisition_worker,
                args=(self.config, preprocess_pipe_parent, self.logger, self.experiment_folder)
            )
            self.scanner_process.start()
            self.logger.info("[DAQ] Acquisition process started.")

            # Wait for first processed volume
            self.logger.info("[DAQ] Waiting for initial volume (timeout: %s sec)...", self.config.max_wait_time)
            has_data = wait([self.scanner_pipe], timeout=self.config.max_wait_time)
            self.logger.info("[DAQ] wait() returned: %s", has_data)
            if has_data:
                msg = self.scanner_pipe.recv()
                self.logger.info("[DAQ] Data received from pipe: %s", msg)
                if msg.get("type") == "processed":
                    self.is_connected = True
                    self.logger.info("[DAQ] Scanner connection established successfully (type=processed).")
                    return msg["data"]
                else:
                    raise ConnectionError("Unrecognized message type from scanner process.")
            else:
                raise TimeoutError(f"Timeout waiting for initial data after {self.config.max_wait_time}s")
        except Exception as e:
            self.logger.error("[DAQ] Exception: %s", e, exc_info=True)
            self.error_handler.handle_error(e, "scanner connection establishment")
            return None

    def cleanup(self) -> None:
        try:
            if hasattr(self, 'scanner_process') and self.scanner_process and self.scanner_process.is_alive():
                self.scanner_process.terminate()
                self.scanner_process.join()
            if hasattr(self, 'preprocess_worker') and self.preprocess_worker and self.preprocess_worker.is_alive():
                self.preprocess_worker.terminate()
                self.preprocess_worker.join()
            if hasattr(self, 'scanner_pipe') and self.scanner_pipe:
                self.scanner_pipe.close()
            self.is_connected = False
            self.logger.info("Scanner acquisition resources cleaned up")
        except Exception as e:
            self.error_handler.handle_error(e, "acquisition cleanup")