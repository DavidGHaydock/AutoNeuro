#!/usr/bin/env python3
"""
Task Manager Module

Responsible for managing the task space
"""

import os
import json
import time
import datetime
import logging
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from dataclasses import dataclass, asdict
from utils.error_handling import ErrorHandler

# TaskConfig class removed - not used in current architecture

class TaskManager:
    """
    TaskManager requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self, config, logger=None, experiment_manager=None):
        self.config = config
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("TaskManager")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("TaskManager requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        self.task_space = config.task_space
        self.task_history: List[Dict[str, Any]] = []

    def select_task(self, in_burning_phase: bool, previous_metric: Optional[float] = None, 
                   completed_task_name: str = None, completed_task_metric: float = None) -> str:
        """Select next task based on current phase and agent type."""
        try:
            if in_burning_phase:
                # During burn-in phase, select random task
                from managers.agent import select_random_task
                selected_task = select_random_task(self.task_space)
                self.logger.info(f"Burning phase: selected random task: {selected_task}")
                return selected_task
            else:
                # After burn-in phase, use agent for task selection
                from managers.agent import choose_next_task
                selected_task = choose_next_task(
                    previous_metric, completed_task_name, completed_task_metric, 
                    self.config, self.logger
                )
                self.logger.info(f"Bayesian phase: selected task: {selected_task}")
                return selected_task
                
        except Exception as e:
            self.error_handler.handle_error(e, "task selection")
            # Fallback to random selection
            from managers.agent import select_random_task
            return select_random_task(self.task_space)

    def get_task_history(self) -> List[Dict[str, Any]]:
        """Get the task history for saving experiment results."""
        try:
            # Get task history from the Bayesian agent if available
            from managers.bayesian_optimizer import get_bayesian_agent
            try:
                bayesian_agent = get_bayesian_agent(self.task_space, self.logger, config=self.config)
                if bayesian_agent and hasattr(bayesian_agent, 'task_history'):
                    # Convert TaskResult objects to dictionaries
                    history = []
                    for result in bayesian_agent.task_history:
                        history_item = {
                            'task_id': result.task_id,
                            'cognitive_load': result.cognitive_load,
                            'modality_weight': result.modality_weight,
                            'emotional_intensity': result.emotional_intensity,
                            'metric': result.metric,
                            'timestamp': result.timestamp
                        }
                        # Add BO info if available
                        if hasattr(result, 'bo_info') and result.bo_info is not None:
                            history_item['bo_info'] = result.bo_info
                        history.append(history_item)
                    return history
            except Exception as e:
                self.logger.warning(f"Could not get Bayesian agent history: {e}")
            
            # Fallback to local task history
            return self.task_history
            
        except Exception as e:
            self.error_handler.handle_error(e, "task history retrieval")
            return []

