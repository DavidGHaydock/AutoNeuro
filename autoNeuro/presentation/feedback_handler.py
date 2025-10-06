"""
Simple Feedback Handler: Basic feedback collection for testing.

This is a simplified version that just collects spacebar inputs
without complex validation or correctness checking.
"""

import time
from typing import List, Dict, Any


class SimpleFeedbackHandler:
    """Simple feedback handler that just collects spacebar inputs."""
    
    def __init__(self, task_id: str, variant_id: str):
        self.task_id = task_id
        self.variant_id = variant_id
        self.responses = []  # Just store all response times
        self.start_time = None
        self.is_active = False
    
    def start_task(self) -> None:
        """Start the task and reset response collection."""
        self.start_time = time.time()
        self.responses = []
        self.is_active = True
        print(f"SimpleFeedbackHandler: Started task {self.task_id} ({self.variant_id})")
    
    
    def record_response(self, response_time: float = None) -> None:
        """Record a spacebar response."""
        if not self.is_active:
            print("SimpleFeedbackHandler: Warning - recording response but task not active")
            return
        
        if response_time is None:
            response_time = time.time() - self.start_time
        
        self.responses.append(response_time)
        print(f"SimpleFeedbackHandler: Recorded response at {response_time:.3f}s (total: {len(self.responses)})")
    
    def handle_button_press(self, button: str) -> str:
        """Handle button press (compatibility method for BlockManager)."""
        if button == 'SPACE':  # Keep SPACE for compatibility with existing status messages
            self.record_response()
            return 'correct'
        return 'incorrect'
    
    def stop_task(self) -> None:
        """Stop the task."""
        self.is_active = False
        print(f"SimpleFeedbackHandler: Stopped task {self.task_id}")
    
    def get_results(self) -> Dict[str, Any]:
        """Get the collected results."""
        return {
            'task_id': self.task_id,
            'variant_id': self.variant_id,
            'total_responses': len(self.responses),
            'response_times': self.responses.copy(),
            'task_duration': time.time() - self.start_time if self.start_time else 0.0
        }
    
    def get_comprehensive_feedback_dict(self) -> Dict[str, Any]:
        """Get comprehensive feedback data for saving (compatibility method)."""
        if not self.responses:
            return {}
        
        # Get the most recent response for simple feedback
        latest_response_time = self.responses[-1] if self.responses else None
        
        return {
            'value': len(self.responses),  # Total number of responses
            'response_time': latest_response_time,  # Time of last response
            'button_pressed': 'SPACE',  # Default for spacebar
            'expected_response': 'SPACE',  # Default for spacebar
            'response_type': 'correct' if latest_response_time is not None else 'missed',
            'total_responses': len(self.responses),
            'response_times': self.responses.copy(),
            'task_duration': time.time() - self.start_time if self.start_time else 0.0,
            'task_id': self.task_id,
            'variant_id': self.variant_id
        }
    
    def is_task_active(self) -> bool:
        """Check if the task is currently active."""
        return self.is_active 