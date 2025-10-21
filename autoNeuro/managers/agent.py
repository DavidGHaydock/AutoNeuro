#!/usr/bin/env python3
"""
Agent module.
Simple dispatcher that chooses the next task based on agent type.
"""

import random
from typing import Dict, Any, Optional
import numpy as np
import logging
import time

from managers.bayesian_optimizer import get_bayesian_agent

# -------------------------------------------------------------
# Burn-in random selection function
# -------------------------------------------------------------

def select_random_task(task_space: Dict[str, Any], exclude=None) -> str:
    """Select a pseudo-random task not in exclude list from the task space."""
    if not task_space or 'tasks' not in task_space or not task_space['tasks']:
        raise ValueError("Task space is empty or missing 'tasks' key")
    exclude = exclude or []
    available_tasks = [t for t in task_space['tasks'] if t.get('id', str(t)) not in exclude]
    if not available_tasks:
        raise ValueError("No unused tasks available for selection")
    task = random.choice(available_tasks)
    return task.get('id', str(task))

# -------------------------------------------------------------
# Agent types (Add or change these to add new agent types)
# -------------------------------------------------------------

def agent_binary(previous_metric: Optional[float], 
                 completed_task_name: str, 
                 completed_task_metric: float, 
                 config: Any,
                 agent_logger: logging.Logger) -> str:
    """Binary agent using completed task info (JSON only)."""
    if previous_metric is None:
        agent_logger.info("Agent: No previous metric, selecting random task.")
        return select_random_task(config.task_space)
    threshold = config.agent_threshold
    agent_logger.info(f"Agent: Prev Metric={previous_metric:.3f}, Curr Metric={completed_task_metric:.3f}, Threshold={threshold:.3f}")
    # For JSON, just select random for now (can be extended for smarter logic)
    return select_random_task(config.task_space)

def agent_bayesian(previous_metric: Optional[float], 
                   completed_task_name: str, 
                   completed_task_metric: float, 
                   config: Any,
                   agent_logger: logging.Logger) -> str:
    """Bayesian optimization agent for intelligent task selection."""
    try:
        # Get the Bayesian agent
        optimizer = get_bayesian_agent(config.task_space, agent_logger, config=config)
        
        # Add the completed task result to the history (with any stored BO info)
        import time
        optimizer.add_observation(completed_task_name, completed_task_metric, time.time())
        
        # Get next task suggestion (this stores BO info for the next task)
        next_task = optimizer.suggest_next_task()
        
        agent_logger.info(f"Bayesian optimizer selected task: {next_task}")
        return next_task
        
    except Exception as e:
        agent_logger.error(f"Error in Bayesian optimizer: {e}")
        agent_logger.info("Falling back to random task selection")
        return select_random_task(config.task_space)


# -------------------------------------------------------------
# used by TaskManager.select_task to choose the next task based on the agent type
# -------------------------------------------------------------

def choose_next_task(previous_metric: Optional[float], 
                     completed_task_name: str, 
                     completed_task_metric: float, 
                     config: Any,
                     agent_logger: logging.Logger) -> str:
    
    """Choose next task based on agent strategy."""
    if completed_task_name is None or completed_task_metric is None or np.isnan(completed_task_metric):
         agent_logger.warning("Agent: Invalid completed task info, selecting random task.")
         return select_random_task(config.task_space)

    start_time = time.time()  # ⏱️ Start decision timer

    if config.agent_type == "binary":
        task = agent_binary(previous_metric, completed_task_name, completed_task_metric, config, agent_logger)
        
    elif config.agent_type == "bayesian":
        task = agent_bayesian(previous_metric, completed_task_name, completed_task_metric, config, agent_logger)
        
    else:
        agent_logger.error(f"Unknown agent type specified in config: {config.agent_type}")
        raise ValueError(f"Unknown agent type: {config.agent_type}")

    duration = time.time() - start_time  # ⏱️ End decision timer
    agent_logger.info(f"🧠 Agent decision time: {duration:.3f}s (selected: {task})")

    return task
