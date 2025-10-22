#!/usr/bin/env python3
"""
Agent module.
Handles task selection logic based on agent type (random, binary, Bayesian).
Now includes support for pre-feeding burn-in results before first Bayesian decision.
"""

import random
from typing import Dict, Any, Optional, List
import numpy as np
import logging
import time

from managers.bayesian_optimizer import get_bayesian_agent

# -------------------------------------------------------------
# Burn-in random selection function
# -------------------------------------------------------------

def select_random_task(task_space: Dict[str, Any], exclude=None) -> Dict[str, Any]:
    """
    Select a pseudo-random task not in the exclude list from the task space.
    Returns the full task dictionary, not just an ID.
    """
    if not task_space or 'tasks' not in task_space or not task_space['tasks']:
        raise ValueError("Task space is empty or missing 'tasks' key")

    exclude = exclude or []

    # Accept either task_id or variant_id as unique identifiers
    available_tasks = [
        t for t in task_space['tasks']
        if (t.get('variant_id') or t.get('task_id')) not in exclude
    ]

    if not available_tasks:
        raise ValueError("No unused tasks available for selection")

    task = random.choice(available_tasks)
    return task


# -------------------------------------------------------------
# Feed burn-in results before Bayesian phase
# -------------------------------------------------------------

def feed_initial_burn_in_results(config: Any,
                                 task_space: Dict,
                                 agent_logger: logging.Logger,
                                 burn_in_results: List[Dict[str, Any]]):
    """
    Feed all burn-in results into the Bayesian optimizer before first decision.
    Each result must be a dict with keys: ['task_name', 'metric'].
    """
    optimizer = get_bayesian_agent(task_space, agent_logger, config=config)
    agent_logger.info(f"📊 Feeding {len(burn_in_results)} burn-in results into Bayesian optimizer...")

    for result in burn_in_results:
        if result['metric'] is not None and not np.isnan(result['metric']):
            
            task_id = result.get('variant_id') or result.get('task_id') or result['task_name']
            
            optimizer.add_observation(task_id, result['metric'], time.time())

            agent_logger.info(f"📈 Burn-in observation added: {result['task_name']} -> {result['metric']:.3f}")
        else:
            agent_logger.warning(
                f"⚠️ Skipping burn-in observation for {result.get('task_name', 'UNKNOWN')} (invalid metric)"
            )

    agent_logger.info("✅ Burn-in results successfully integrated into Bayesian optimizer.")
    return optimizer

# -------------------------------------------------------------
# Agent types
# -------------------------------------------------------------

def agent_binary(previous_metric: Optional[float], 
                 completed_task_name: str, 
                 completed_task_metric: float, 
                 config: Any,
                 agent_logger: logging.Logger) -> str:
    """Binary agent using simple threshold logic."""
    if previous_metric is None:
        agent_logger.info("Agent: No previous metric, selecting random task.")
        return select_random_task(config.task_space)

    threshold = config.agent_threshold
    agent_logger.info(
        f"Agent: Prev Metric={previous_metric:.3f}, Curr Metric={completed_task_metric:.3f}, Threshold={threshold:.3f}"
    )
    return select_random_task(config.task_space)

def agent_bayesian(previous_metric: Optional[float], 
                   completed_task_name: str, 
                   completed_task_metric: float, 
                   config: Any,
                   agent_logger: logging.Logger) -> str:
    """Bayesian optimization agent for intelligent task selection."""
    try:
        optimizer = get_bayesian_agent(config.task_space, agent_logger, config=config)

        # Add the most recent completed task result to the model
        optimizer.add_observation(completed_task_name, completed_task_metric, time.time())

        # Suggest the next task based on the updated model
        next_task = optimizer.suggest_next_task()
        agent_logger.info(f"Bayesian optimizer selected task: {next_task}")
        return next_task
        
    except Exception as e:
        agent_logger.error(f"❌ Error in Bayesian optimizer: {e}")
        agent_logger.info("Falling back to random task selection.")
        return select_random_task(config.task_space)

# -------------------------------------------------------------
# Task selection entry point
# -------------------------------------------------------------

def choose_next_task(previous_metric: Optional[float], 
                     completed_task_name: str, 
                     completed_task_metric: float, 
                     config: Any,
                     agent_logger: logging.Logger) -> str:
    """
    Choose next task based on agent strategy.
    Automatically times how long the decision took.
    """
    if completed_task_name is None or completed_task_metric is None or np.isnan(completed_task_metric):
         agent_logger.warning("⚠️ Agent: Invalid completed task info, selecting random task.")
         return select_random_task(config.task_space)

    start_time = time.time()  # ⏱️ Start timing agent decision

    if config.agent_type == "binary":
        task = agent_binary(previous_metric, completed_task_name, completed_task_metric, config, agent_logger)
        
    elif config.agent_type == "bayesian":
        task = agent_bayesian(previous_metric, completed_task_name, completed_task_metric, config, agent_logger)
        
    else:
        agent_logger.error(f"Unknown agent type specified in config: {config.agent_type}")
        raise ValueError(f"Unknown agent type: {config.agent_type}")

    duration = time.time() - start_time  # ⏱️ End timing
    agent_logger.info(f"🧠 Agent decision time: {duration:.3f}s (selected: {task})")

    return task
