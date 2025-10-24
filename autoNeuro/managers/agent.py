#!/usr/bin/env python3
"""
Agent module.
Handles task selection logic based on agent type (random, binary, Bayesian).
Now includes support for pre-feeding burn-in results before first Bayesian decision.
"""

import random
from typing import Dict, Any, Optional
import numpy as np
import time
import logging

from managers.bayesian_optimiser import get_bayesian_agent
from managers.bayesian_optimiser import init_bayesian_agent

# -------------------------------------------------------------
# Global variables
# -------------------------------------------------------------
_burn_in_list = None

_agent_logger = None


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
# Agent types
# -------------------------------------------------------------

def agent_binary(task_space,
                 config: Any,
                 agent_logger: Optional[logging.Logger] = None
                 ) -> str:
    """Binary agent using simple threshold logic."""
    
    global _agent_logger
    if agent_logger is None:
        agent_logger = _agent_logger

    threshold = config.agent_threshold
    agent_logger.info(
        f"Agent: Threshold={threshold:.3f}"
    )
    return select_random_task(config.task_space)

def agent_bayesian(task_space: Dict,
                   config: Any,
                   agent_logger: Optional[logging.Logger] = None
                   ) -> str:
    """Bayesian optimization agent for intelligent task selection."""
    
    global _agent_logger
    if agent_logger is None:
        agent_logger = _agent_logger
    
    try:
        optimiser = get_bayesian_agent(task_space=task_space,
                                       config=config)

        # Suggest the next task based on the updated model
        next_task = optimiser.suggest_next_task()

        if next_task is None:
            raise ValueError(f"[MAIN] 📈 Invalid task format returned by optimiser: {next_task}")
        
        agent_logger.info(f"[MAIN] 📈 Bayesian optimiser selected task: {next_task}")
        return next_task
        
    except Exception as e:
        agent_logger.error(f"❌ Error in Bayesian optimiser: {e}")
        agent_logger.info("Falling back to random task selection.")
        return select_random_task(task_space)


# -------------------------------------------------------------
# Agent Initialisation
# -------------------------------------------------------------

def agent_init(task_space: Dict[str, Any],
               config: Any,
               experiment_manager
               ):
    """
    Initialise the agent (Bayesian, binary, etc.) before the experiment starts.
    Ensures correct setup for whichever agent is active.
    """
    
    global _agent_logger
    # Create the agent logger once through the experiment manager
    _agent_logger = experiment_manager.setup_logging_for_component("AgentDecisions", add_console_handler=True)

    
    agent_type = getattr(config, "agent_type", "binary").lower()

    _agent_logger.info(f"[INIT] Initialising agent of type '{agent_type}'")

    if agent_type == "bayesian":
        init_bayesian_agent(
            task_space=task_space,
            experiment_manager=experiment_manager,
            config=config
        )
        _agent_logger.info("[INIT] Bayesian optimiser initialised successfully.")

    elif agent_type == "binary":
        _agent_logger.info("[INIT] Binary agent requires no setup.")

    # --- Extend here for custom agents ---
    # elif agent_type == "reinforcement":
    #     init_reinforcement_agent(...)

    else:
        _agent_logger.warning(f"[INIT] Unknown agent type '{agent_type}' — no initialisation performed.")


# -------------------------------------------------------------
# Add Observation
# -------------------------------------------------------------

def add_agent_observation(task_space: Dict[str, Any],
                          config: Any,
                          task_name: str,
                          metric_value: float,
                          agent_logger: Optional[logging.Logger] = None):
    """
    Add a completed task observation for whichever agent type is active.
    Mirrors the same structure as choose_next_task().
    """
    
    global _agent_logger
    if agent_logger is None:
        agent_logger = _agent_logger
        
    try:
        if task_name is None or metric_value is None or np.isnan(metric_value):
            agent_logger.warning(f"⚠️ Skipping invalid observation: {task_name} → {metric_value}")
            return

        start_time = time.time()

        # === Agent-specific observation handling ===
        if config.agent_type == "bayesian":
            optimiser = get_bayesian_agent(task_space=task_space,
                                           config=config)
            
            optimiser.add_observation(task_name, metric_value, time.time())
            
            agent_logger.info(f"[MAIN] 📈 [Bayesian] Added observation: {task_name} → {metric_value:.3f} "
                              f"(total={len(optimiser.task_history)})")

        elif config.agent_type == "binary":
            
            # Binary agent might not need to store observations — just log it
            agent_logger.info(f"📈 [Binary] Received observation: {task_name} → {metric_value:.3f} (no internal storage)")

        # --- Extend here for custom agents ---
        # e.g.:
        # elif config.agent_type == "reinforcement":
        #     reinforcement_agent.add_observation(task_name, metric_value)

        else:
            agent_logger.warning(f"⚠️ Unknown agent type '{config.agent_type}' — observation ignored.")

        duration = time.time() - start_time
        agent_logger.debug(f"[MAIN] 📈 add_agent_observation took {duration:.3f}s")

    except Exception as e:
        agent_logger.error(f"❌ Failed to add observation for {config.agent_type}: {e}")


# -------------------------------------------------------------
# Task selection
# -------------------------------------------------------------


def choose_next_task(task_space: Dict[str, Any],
                     config: Any,
                     burn_in: bool,
                     sampled_ids: Optional = None,
                     agent_logger: Optional[logging.Logger] = None
                     ) -> str:
    """
    Ask the agent to select the next task, based on current model state.
    Should only be called after burn-in is complete.
    """
    
    global _burn_in_list
    
    global _agent_logger
    if agent_logger is None:
        agent_logger = _agent_logger


    start_time = time.time()
    
    if burn_in:
        # --- Initialise burn-in list on first use ---
        if _burn_in_list is None and config.initial_samples_path:
            try:
                import json
                agent_logger.info(f"Loading burn-in list from {config.initial_samples_path}")
                with open(config.initial_samples_path, "r") as f:
                    data = json.load(f)
                # Handle both {"tasks": [...]} and [...] formats
                _burn_in_list = data.get("tasks", data) if isinstance(data, dict) else data
                agent_logger.info(f"Loaded {len(_burn_in_list)} initial samples: {_burn_in_list}")
            except Exception as e:
                agent_logger.error(f"Failed to load burn-in list: {e}")
                _burn_in_list = []

        # --- If burn-in list has items, pop next ---
        if _burn_in_list:
            task_id = _burn_in_list.pop(0)
            agent_logger.info(f"🔥 Burn-in task from list: {task_id}")
            return task_id

        # --- Otherwise: random sampling, avoiding duplicates ---
        else:
            task_dict = select_random_task(task_space, exclude=sampled_ids)
            task_id = task_dict.get("task_id")
            agent_logger.info(f"🔥 Burn-in random task: {task_id}")
            return task_id
    
    elif burn_in == False:
        if config.agent_type == "bayesian":
            task = agent_bayesian(task_space=task_space, 
                                  config=config,
                                  agent_logger=agent_logger)
            agent_logger.info("")
        elif config.agent_type == "binary":
            task = select_random_task(task_space)
            
        # --- Extend here for custom agents ---
        # e.g.:
        # elif config.agent_type == "reinforcement":
        #     task = reinforcement_agent(task_space, agent_logger, config)
            
            
        else:
            raise ValueError(f"Unknown agent type: {config.agent_type}")

    duration = time.time() - start_time
    agent_logger.info(f"[MAIN] 📈 Agent decision time: {duration:.3f}s (selected: {task})")
    return task

