"""
Logging utility module providing consistent logging setup across the application.

All loggers must be created via ExperimentManager.setup_logging_for_component.
Direct use of LoggerSetup.setup_logger is only allowed in ExperimentManager.
No other component should create loggers directly.
"""

import os
import logging
import atexit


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


class LoggerSetup:
    _central_logs_dir = None

    @classmethod
    def set_central_logs_dir(cls, base_dir: str) -> None:
        cls._central_logs_dir = os.path.join(base_dir, "logs")
        os.makedirs(cls._central_logs_dir, exist_ok=True)

    @staticmethod
    def setup_logger(base_dir: str, logger_name: str, add_console_handler: bool = True) -> logging.Logger:
        """
        Set up a logger with both file and console handlers.
        This should only be called by ExperimentManager.
        Ensures previous handlers are closed properly to avoid ResourceWarnings.
        """
        logs_dir = base_dir
        os.makedirs(logs_dir, exist_ok=True)  # ✅ ensure directory exists

        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.DEBUG)

        # ✅ Properly close any existing handlers before replacing them
        for handler in logger.handlers:
            try:
                handler.close()
            except Exception:
                pass
        logger.handlers.clear()

        # ✅ Create new file handler
        log_file_path = os.path.join(logs_dir, f"{logger_name}.log")
        file_handler = logging.FileHandler(log_file_path, mode='a', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        # ✅ Add console handler (optional)
        if add_console_handler:
            console_handler = logging.StreamHandler()
            if logger_name in ['MainApplication', 'Pipeline']:
                console_handler.setLevel(logging.INFO)
            elif logger_name in ['DataDebug', 'AgentDecisions']:
                console_handler.setLevel(logging.WARNING)
            elif logger_name in ['TaskManager', 'Startup']:
                console_handler.setLevel(logging.INFO)
            elif logger_name == 'BlockManager':
                console_handler.setLevel(logging.DEBUG)
            else:
                console_handler.setLevel(logging.WARNING)

            console_formatter = CarriageReturnFormatter('%(levelname)s: %(message)s')
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)

        logger.propagate = False  # ✅ avoid duplicate logs if root logger is configured
        return logger

    @staticmethod
    def update_log_level(logger_name: str, new_level: int) -> None:
        """Update log level for a specific logger and its stream handlers."""
        logger = logging.getLogger(logger_name)
        logger.setLevel(new_level)
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setLevel(new_level)


# ✅ Register global shutdown hook to close all log files when the program exits
atexit.register(logging.shutdown)
