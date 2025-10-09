"""
TimingManager class responsible for handling all timing-related functionality.
This includes burn-in period management, timing statistics, and deviation handling.
"""

import time
import numpy as np
from typing import Optional, Dict
from core.data_structures import DataPoint
from utils.error_handling import ErrorHandler

class TimingManager:
    """
    TimingManager requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self, config, logger=None, experiment_manager=None):
        self.config = config
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("TimingManager")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("TimingManager requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        self.start_time: Optional[float] = None
        self.last_data_time: Optional[float] = None
        self.timing_stats: Dict[str, list] = {
            'data_intervals': [],
            'processing_times': [],
            'block_durations': []
        }
        self._recovery_count = 0

    def initialize(self) -> float:
        """Initialize timing tracking"""
        try:
            # This is returned to the initialisation in the pipeline to track start
            self.start_time = time.time()
            self.last_data_time = self.start_time
            self.logger.info("Timing manager initialized")
            return self.start_time
        except Exception as e:
            self.error_handler.log_critical(e, "timing initialization")

    def in_burn_in_period(self) -> bool:
        """Check if we're still in burn-in period"""
        try:
            if not self.start_time:
                return True
            return (time.time() - self.start_time) < self.config.burn_in_duration
        except Exception as e:
            self.error_handler.handle_error(e, "burn-in check")
            return False

    def handle_timing_deviation(self, data_point: DataPoint) -> bool:
        """
        Handle timing deviations with recovery mechanisms.
        Returns True if deviation was detected and handled.
        """
        try:
            if not data_point or 'expected_time' not in data_point.metadata:
                return False

            deviation = data_point.timestamp - data_point.metadata['expected_time']
            
            if abs(deviation) > self.config.timing_tolerance:
                self.logger.warning(f"Timing deviation detected: {deviation:.3f}s")
                
                if deviation > 0:  # running slow
                    if deviation > self.config.timing_tolerance * 10:
                        self.logger.warning("Severe delay - skipping non-critical processing")
                        return True
                    
                else:  # running fast
                    delay = min(-deviation / 2, self.config.timing_tolerance)
                    time.sleep(delay)
                    self.logger.info(f"Added delay of {delay:.3f}s to correct timing")
                
                self._recovery_count += 1
                
                if self._recovery_count > 10:
                    self.logger.error("Multiple recovery attempts failed - resetting timing")
                    self._reset_timing()
                    return True
                
            else:
                self._recovery_count = 0
            
            return False
            
        except Exception as e:
            self.error_handler.handle_error(e, "timing deviation handling")
            return False

    def _reset_timing(self):
        """Reset timing statistics and recovery count"""
        try:
            self.timing_stats = {
                'data_intervals': [],
                'processing_times': [],
                'block_durations': []
            }
            self._recovery_count = 0
            self.logger.info("Timing statistics reset")
        except Exception as e:
            self.error_handler.handle_error(e, "timing reset")

    def update_timing_stats(self, processing_time: float):
        """Update timing statistics"""
        try:
            current_time = time.time()
            if self.last_data_time:
                interval = current_time - self.last_data_time
                self.timing_stats['data_intervals'].append(interval)
                
                if len(self.timing_stats['data_intervals']) % 10 == 0:  # Log every 10 updates
                    avg_interval = np.mean(self.timing_stats['data_intervals'][-10:])
                    self.logger.debug(f"Average interval over last 10 points: {avg_interval:.3f}s")
            
            self.timing_stats['processing_times'].append(processing_time)
            self.last_data_time = current_time
            
        except Exception as e:
            self.error_handler.handle_error(e, "timing stats update")

    def get_timing_stats(self) -> Dict[str, float]:
        """Return current timing statistics"""
        try:
            stats = {}
            if self.timing_stats['data_intervals']:
                stats['avg_interval'] = np.mean(self.timing_stats['data_intervals'])
                stats['std_interval'] = np.std(self.timing_stats['data_intervals'])
                stats['max_interval'] = max(self.timing_stats['data_intervals'])
            
            if self.timing_stats['processing_times']:
                stats['avg_processing'] = np.mean(self.timing_stats['processing_times'])
                stats['max_processing'] = max(self.timing_stats['processing_times'])
                stats['total_points'] = len(self.timing_stats['processing_times'])
            
            return stats
            
        except Exception as e:
            self.error_handler.handle_error(e, "timing stats retrieval")
            return {}

    def check_timing_health(self) -> bool:
        """Check overall timing health"""
        try:
            stats = self.get_timing_stats()
            if not stats:
                return True  # Not enough data to determine health
                
            # Check if average interval is within tolerance
            if 'avg_interval' in stats:
                expected_interval = (1.0 / self.config.eeg_sampling_rate 
                                  if self.config.modality == 'eeg' 
                                  else self.config.tr_in_seconds)
                if abs(stats['avg_interval'] - expected_interval) > self.config.timing_tolerance:
                    self.logger.warning(f"Average interval ({stats['avg_interval']:.3f}s) "
                                     f"deviates from expected ({expected_interval:.3f}s)")
                    return False
            
            # Check if processing time is causing delays
            if 'avg_processing' in stats and 'max_processing' in stats:
                if stats['max_processing'] > self.config.timing_tolerance * 2:
                    self.logger.warning(f"Processing time spike detected: {stats['max_processing']:.3f}s")
                    return False
            
            return True
            
        except Exception as e:
            self.error_handler.handle_error(e, "timing health check")
            return False 