"""
Logging utility module providing consistent logging setup across the application.

All loggers must be created via ExperimentManager.setup_logging_for_component.
Direct use of LoggerSetup.setup_logger is only allowed in ExperimentManager.
No other component should create loggers directly.
"""

import os
import logging
import atexit
from multiprocessing import Queue
from logging.handlers import QueueListener

from core.config import config


class CarriageReturnFormatter(logging.Formatter):
    """Custom formatter that supports carriage returns in console output."""
    
    def format(self, record):
        
        if hasattr(record, 'use_cr') and record.use_cr:
            
            delattr(record, 'use_cr')
            
            return record.getMessage()
        
        return super().format(record)

    def formatMessage(self, record):
        
        if hasattr(record, 'use_cr') and record.use_cr:
            
            return record.getMessage()
        
        return super().formatMessage(record)


def setup_logging_for_component(component_name: str, add_console_handler: bool = True):
        """Set up logging for a specific component using the experiment's timestamped logs folder."""
        
        return LoggerSetup.setup_logger(
            logger_name=component_name,
            add_console_handler=add_console_handler)


class LoggerSetup:
    
    _results_folder = None
    
    def __init__(self, base_results_folder):
        LoggerSetup._results_folder = base_results_folder
        
    @classmethod
    def init_results_folder(cls, base_results_folder):
        
        cls._results_folder = base_results_folder
        os.environ["RESULTS_FOLDER"] = base_results_folder
    
    @classmethod
    def set_central_logs_dir(cls, base_dir: str) -> None:
        
        cls._central_logs_dir = os.path.join(base_dir, "logs")
        os.makedirs(cls._central_logs_dir, exist_ok=True)

    @staticmethod
    def setup_logger(logger_name: str, add_console_handler: bool = True) -> logging.Logger:
        """
        Set up a logger with both file and console handlers.
        This should only be called by ExperimentManager.
        Ensures previous handlers are closed properly to avoid ResourceWarnings.
        """
        
        # Determine base results folder from class var or environment
        base = LoggerSetup._results_folder or os.environ.get("RESULTS_FOLDER")
        
        if base is None:
            
            raise RuntimeError(
                "LoggerSetup: No results folder defined. "
                "Call LoggerSetup.init_results_folder() before creating loggers."
            )

        logs_output_dir = os.path.join(base, "logs")
        os.makedirs(logs_output_dir, exist_ok=True)
        
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.DEBUG)

        # Properly close any existing handlers before replacing them
        for handler in logger.handlers:
            
            try:
                handler.close()
            except Exception:
                pass
        logger.handlers.clear()

        # Create new file handler
        log_file_path = os.path.join(logs_output_dir, f"{logger_name}.log")
        file_handler = logging.FileHandler(log_file_path, mode='a', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        console_handler = logging.StreamHandler()
        
        # Convert string verbosity to logging level
        level_map = {
            "debug": logging.DEBUG,
            "info": logging.INFO,
            "warning": logging.WARNING,
            "error": logging.ERROR,
            "critical": logging.CRITICAL
        }
        
        verbosity_level = level_map.get(config.verbosity.lower(), logging.INFO)
        
        # Add console handler
        # Set verbosity level per component
        if logger_name in ['MainApplication', 'Pipeline']:
            console_handler.setLevel(verbosity_level)
        elif logger_name in ['DataDebug']:
            console_handler.setLevel(max(verbosity_level, logging.WARNING))
        elif logger_name in ['AgentDecisions', 'MetricsCalculator', 'BayesianOptimiser']:
            console_handler.setLevel(verbosity_level)
        elif logger_name in ['TaskManager', 'Startup']:
            console_handler.setLevel(verbosity_level)
        elif logger_name == 'BlockManager':
            console_handler.setLevel(logging.DEBUG if verbosity_level <= logging.DEBUG else verbosity_level)
        else:
            console_handler.setLevel(verbosity_level)
            
            console_handler.setLevel(verbosity_level)
            
        console_formatter = CarriageReturnFormatter('%(levelname)s: %(message)s')
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

        logger.propagate = False  # avoid duplicate logs if root logger is configured
        return logger

    @staticmethod
    def update_log_level(logger_name: str, new_level: int) -> None:
        """Update log level for a specific logger and its stream handlers."""
        
        logger = logging.getLogger(logger_name)
        logger.setLevel(new_level)
        
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setLevel(new_level)


# === Queue-based logging setup for multiprocessing ===

_log_queue = None
_queue_listener = None


def get_log_queue():
    """Return the global multiprocessing log queue, creating it if necessary."""
    
    global _log_queue
    
    if _log_queue is None:
        _log_queue = Queue()
    
    return _log_queue


def start_queue_listener(target_logger: logging.Logger):
    """
    Start a QueueListener in the parent process that receives log records
    from all child processes and reuses the parent's handlers.
    """
    
    global _queue_listener
    
    log_queue = get_log_queue()
    
    if _queue_listener is None:
        
        _queue_listener = QueueListener(log_queue, *target_logger.handlers)
        _queue_listener.start()
        
        target_logger.info("[Logging] Started central QueueListener for child processes.")
    
    return log_queue


def stop_queue_listener():
    """Stop the global QueueListener cleanly at shutdown."""
    
    global _queue_listener
    
    if _queue_listener:
        _queue_listener.stop()
        _queue_listener = None


# Register global shutdown hook to close all log files when the program exits
atexit.register(logging.shutdown)
