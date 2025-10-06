"""
Logging utility module providing consistent logging setup across the application.

All loggers must be created via ExperimentManager.setup_logging_for_component.
Direct use of LoggerSetup.setup_logger is only allowed in ExperimentManager.
No other component should create loggers directly.
"""

import os
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional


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
        """
        # Use the provided base_dir directly, not the central logs directory
        logs_dir = base_dir
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.DEBUG)
        logger.handlers = []
        file_handler = logging.FileHandler(
            os.path.join(logs_dir, f"{logger_name}.log"),
            mode='a'
        )
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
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
            console_formatter = CarriageReturnFormatter(
                '%(levelname)s: %(message)s'
            )
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)
        return logger

    @staticmethod
    def update_log_level(logger_name: str, new_level: int) -> None:
        logger = logging.getLogger(logger_name)
        logger.setLevel(new_level)
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setLevel(new_level) 