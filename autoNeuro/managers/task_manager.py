import os
import json
from typing import Optional, List, Dict, Any
from utils.error_handling import ErrorHandler


class TaskManager:
    def __init__(self, config, experiment_manager=None, task_space=None):
        self.config = config
        self.logger = (
            experiment_manager.setup_logging_for_component("TaskManager")
            if experiment_manager
            else None
        )
        self.error_handler = ErrorHandler(self.logger)
        self.task_space = task_space

        # Track initial samples if provided
        self._initial_samples_queue = []

        # Load predefined burn-in tasks from file if given
        if self.config.initial_samples_path:
            path = self.config.initial_samples_path
            if os.path.exists(path):
                with open(path, "r") as f:
                    samples = json.load(f)

                # Accept either list or dict with "tasks"
                if isinstance(samples, dict) and "tasks" in samples:
                    self._initial_samples_queue = samples["tasks"]
                elif isinstance(samples, list):
                    self._initial_samples_queue = samples
                else:
                    raise ValueError(
                        "initial_task_space_samples must be a list or a dict with a 'tasks' key"
                    )

                if self.logger:
                    self.logger.info(
                        f"Loaded {len(self._initial_samples_queue)} initial burn-in tasks from {path}"
                    )

                # Automatically set burn-in length to match the sample list
                self.config.n_burn_in_tasks = len(self._initial_samples_queue)

            else:
                raise FileNotFoundError(
                    f"Initial task space sample file not found: {path}"
                )

    def select_task(
        self,
        in_burning_phase: bool,
        previous_metric: Optional[float] = None,
        completed_task_name: str = None,
        completed_task_metric: float = None,
        exclude=None,
    ) -> str:
        """
        Select the next task based on burn-in phase or agent-based decision.
        """
        try:
            if in_burning_phase:
                # If we have a predefined queue, use that first
                if self._initial_samples_queue:
                    next_task = self._initial_samples_queue.pop(0)
                    if self.logger:
                        self.logger.info(
                            f"Burn-in: using predefined initial task '{next_task}'"
                        )
                    return next_task

                # Fallback to random selection if no predefined tasks left
                from managers.agent import select_random_task

                selected_task = select_random_task(self.task_space, exclude=exclude)
                if self.logger:
                    self.logger.info(
                        f"Burn-in: selected pseudo-random task '{selected_task}'"
                    )
                return selected_task

            else:
                
                # After burn-in: use agent for task selection
                from managers.agent import choose_next_task

                selected_task = choose_next_task(
                    previous_metric,
                    completed_task_name,
                    completed_task_metric,
                    self.config,
                    self.logger,
                )
                if self.logger:
                    self.logger.info(
                        f"Bayesian phase: selected next task '{selected_task}'"
                    )
                return selected_task

        except Exception as e:
            self.error_handler.handle_error(e, "task selection")

            # Fallback to random selection if agent or predefined fails
            from managers.agent import select_random_task

            fallback_task = select_random_task(self.task_space)
            if self.logger:
                self.logger.warning(
                    f"Task selection failed, falling back to random task '{fallback_task}'"
                )
            return fallback_task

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
