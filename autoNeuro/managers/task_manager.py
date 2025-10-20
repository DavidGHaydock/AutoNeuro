#!/usr/bin/env python3
"""
Task Manager Module

Responsible for managing the task space
"""

from typing import Dict, Any, Optional, List
from utils.error_handling import ErrorHandler

class TaskManager:
    """
    TaskManager requires a logger or experiment_manager for logging. No fallback logger creation is allowed.

    Now requires task_space as an explicit argument.
    """
    def __init__(self, config, logger=None, experiment_manager=None, task_space=None):
        self.config = config
        self.task_space = task_space  # <- explicit, do not use config.task_space
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("TaskManager")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("TaskManager requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        self.task_history: List[Dict[str, Any]] = []

    def select_task(
        self,
        in_burning_phase: bool,
        previous_metric: Optional[float] = None, 
        completed_task_name: str = None,
        completed_task_metric: float = None,
        exclude=None
    ) -> str:
        """Select next task based on current phase and agent type."""
        try:
            if in_burning_phase:
                # During burn-in phase, select pseudo-random task (no repeats)
                from managers.agent import select_random_task
                selected_task = select_random_task(self.task_space, exclude=exclude)
                self.logger.info(f"Burning phase: selected pseudo-random task: {selected_task}")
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
                            'metric': result.metric,
                            'timestamp': result.timestamp,
                            'experiment_params': result.experiment_params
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
