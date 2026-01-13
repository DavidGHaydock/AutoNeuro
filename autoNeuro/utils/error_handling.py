"""
Error handling utility module providing consistent error management across the application.

A logger must be provided to ErrorHandler. No fallback to logging.getLogger is allowed.
"""

import logging
import traceback
from typing import Optional, Callable
import warnings

class ErrorHandler:
    def __init__(self, logger: logging.Logger):
        """
        ErrorHandler requires a logger. No fallback is allowed.
        """
        self.logger = logger
        self.recovery_attempts = {}
        
        # ---------------------------------------------------------------------
        # Warning handling configuration
        # ---------------------------------------------------------------------
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", message=".*Conversion of an array with ndim > 0 to a scalar.*")
        warnings.filterwarnings("ignore", message=".*alltrue.*")
        warnings.filterwarnings("ignore", message=".*t of last frame.*")
        
        def plain_warning_handler(message, category, filename, lineno, file=None, line=None):
            print(f"{category.__name__}: {message} (from {filename}:{lineno})")
            
        warnings.showwarning = plain_warning_handler
        
        _original_showwarning = warnings.showwarning
        
        def warning_handler(message, category, filename, lineno, file=None, line=None):
            if hasattr(warning_handler, 'logger') and warning_handler.logger is not None:
                warning_handler.logger.warning(f"{category.__name__}: {message}")
            else:
                _original_showwarning(message, category, filename, lineno, file, line)

    def handle_error(self, error: Exception, context: str, 
                    recovery_action: Optional[Callable] = None) -> bool:
        """
        Handle an error with optional recovery.
        Returns True if recovery was successful.
        """
        
        error_key = f"{context}:{type(error).__name__}"
        
        # Track recovery attempts
        if error_key not in self.recovery_attempts:
            
            self.recovery_attempts[error_key] = 0
        
        self.recovery_attempts[error_key] += 1
        
        # Log the error with context
        self.logger.error(
            f"Error in {context} (attempt {self.recovery_attempts[error_key]}): "
            f"{str(error)}\n{traceback.format_exc()}"
        )
        
        # Try recovery if provided and not too many attempts
        if recovery_action and self.recovery_attempts[error_key] <= 3:
            
            try:
                self.logger.info(f"Attempting recovery for {context}")
                recovery_action()
                self.logger.info(f"Recovery successful for {context}")
                return True
            
            except Exception as recovery_error:
                self.logger.error(
                    f"Recovery failed for {context}: {str(recovery_error)}"
                )
        
        return False

    def log_critical(self, error: Exception, context: str) -> None:
        """Log a critical error that requires immediate attention."""
        
        self.logger.critical(
            f"Critical error in {context}: {str(error)}\n{traceback.format_exc()}"
        )

    def log_warning(self, message: str, context: str = "") -> None:
        """Log a warning message with optional context."""
        
        if context:
            message = f"[{context}] {message}"
        self.logger.warning(message)

    def get_recovery_attempts(self, context: str) -> int:
        """Get the number of recovery attempts for a specific context."""
        
        return max(
            (count for key, count in self.recovery_attempts.items() 
             if key.startswith(context)),
            default=0
        ) 