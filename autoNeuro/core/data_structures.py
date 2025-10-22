"""
Core data structures for the pipeline.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Any, Dict
import numpy as np
import time

@dataclass
class DataPoint:
    """Single data point from any modality"""
    timestamp: float
    data: np.ndarray
    modality: str
    metadata: Optional[dict] = None  # For modality-specific info

@dataclass
class Block:
    """Experimental block (task or rest)"""
    block_type: str  # 'task' or 'rest'
    start_time: float
    block_id: int
    task_name: Optional[str] = None
    task_params: Optional[Dict[str, Any]] = None
    end_time: Optional[float] = None
    data_points: List['DataPoint'] = field(default_factory=list)
    metric: Optional[float] = None
    presentation_started: bool = False
    feedback_collected: bool = False
    metadata: Optional[Dict[str, Any]] = None  # <-- ADD THIS LINE

    def __post_init__(self):
        if self.data_points is None:
            self.data_points = []
        if self.metadata is None:
            self.metadata = {}

    def add_data_point(self, data_point: DataPoint):
        """Add a data point to the block"""
        self.data_points.append(data_point)

    def get_duration(self) -> float:
        """Get current block duration in seconds"""
        if self.end_time is not None:
            return self.end_time - self.start_time

        return time.time() - self.start_time