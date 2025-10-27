"""
Task Loader Module

Loads pre-made tasks from disk instead of generating them on-the-fly.
This improves performance and allows for easier task modification.
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, Any, List, Optional

from utils.error_handling import ErrorHandler


class TaskLoader:
    """
    TaskLoader requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """

    def __init__(self, config=None, logger=None, tasks_dir: str = None, experiment_manager=None):
        self.config = config
        if config is None:
            raise ValueError("Config with base_dir must be provided")
        elif self.config.task_space_directory is None:
            self.tasks_dir = Path(self.config.base_dir) / "tasks"
            self.logger.warning(
                f"Task directory was not passed to TaskLoader: assuming task directory is {self.tasks_dir}")
        else:
            self.tasks_dir = Path(self.config.task_space_directory)  # for if user declared it

        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("TaskLoader")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("TaskLoader requires a logger or experiment_manager.")

        self.error_handler = ErrorHandler(self.logger)
        self.task_index = self._load_task_index()

        # ✅ Build efficient lookup dictionaries
        self.tasks_by_task_id = {}
        self.tasks_by_variant_id = {}
        self._build_task_lookup_tables()

    def _load_task_index(self) -> Dict[str, Any]:
        """Load the task index file."""
        try:
            index_file = self.tasks_dir / 'task_index.json'
            if not index_file.exists():
                self.logger.error(f"Task index not found: {index_file}")
                return {}

            with open(index_file, 'r') as f:
                return json.load(f)

        except Exception as e:
            self.error_handler.handle_error(e, "task index loading")
            return {}

    def _build_task_lookup_tables(self) -> None:
        """Pre-index tasks into dictionaries for faster lookup."""
        tasks = self.task_index.get('tasks', [])
        for task in tasks:
            task_id = task.get('task_id')
            variant_id = task.get('variant_id')
            if task_id:
                self.tasks_by_task_id.setdefault(task_id, []).append(task)
            if variant_id:
                self.tasks_by_variant_id[variant_id] = task

        self.logger.info(
            f"Pre-indexed {len(tasks)} tasks into {len(self.tasks_by_task_id)} task_ids and {len(self.tasks_by_variant_id)} variant_ids."
        )

    def get_available_tasks(self) -> List[str]:
        """Get list of all available task variant IDs."""
        try:
            return list(self.tasks_by_variant_id.keys())
        except Exception as e:
            self.error_handler.handle_error(e, "available tasks retrieval")
            return []

    def load_task(self, task_name: str) -> Optional[Dict[str, Any]]:
        """Load a random variant's metadata for a given task name."""
        try:
            matching_variants = self.tasks_by_task_id.get(task_name, [])
            if not matching_variants:
                self.logger.warning(f"No pre-generated variants found for task: {task_name}")
                return None

            selected_variant = random.choice(matching_variants)
            selected_variant_id = selected_variant['variant_id']
            self.logger.info(f"Selected variant {selected_variant_id} for task {task_name}")

            return self.load_variant_metadata(selected_variant_id)

        except Exception as e:
            self.error_handler.handle_error(e, f"task loading for {task_name}")
            return None

    def load_variant_metadata(self, variant_id: str) -> Optional[Dict[str, Any]]:
        """Load the metadata.json for a given task variant."""
        try:
            task_info = self.tasks_by_variant_id.get(variant_id)
            if not task_info:
                self.logger.error(f"Task variant not found: {variant_id}")
                return None
    
            # Fix: use path directly, do not assume it starts with 'tasks/'
            metadata_file = Path(self.config.base_dir) / "tasks" / task_info["path"] / "metadata.json"
    
            if not metadata_file.exists():
                self.logger.error(f"Metadata file not found: {metadata_file}")
                return None
    
            with open(metadata_file, "r") as f:
                return json.load(f)
    
        except Exception as e:
            self.error_handler.handle_error(e, f"task metadata loading for {variant_id}")
            return None


    def _load_stimulus_files(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Load stimulus file paths based on task type."""
        try:
            project_root = Path(self.config.base_dir)
            stimulus_files = []
            for file_path in metadata['stimulus_files']:
                if not Path(file_path).is_absolute():
                    abs_path = os.path.join(project_root, 'tasks', file_path)
                else:
                    abs_path = Path(file_path)
                stimulus_files.append(str(abs_path))
            return {
                'type': metadata['type'],
                'files': stimulus_files,
                'sequence': metadata.get('sequence', [])
            }
        except Exception as e:
            self.error_handler.handle_error(e, "stimulus file loading")
            return {'type': metadata['type'], 'files': [], 'sequence': []}

    def get_task_statistics(self) -> Dict[str, Any]:
        """Get statistics about available tasks using dimension values."""
        try:
            tasks = self.task_index.get("tasks", [])
            stats = {"total_tasks": len(tasks)}
    
            # Summarize how many unique task_ids there are
            task_ids = {t["task_id"] for t in tasks}
            stats["unique_task_ids"] = len(task_ids)
    
            # Compute counts per unique dimension value
            dimension_counts = {}
            for t in tasks:
                dims = t.get("dimension_values", {})
                for dim_name, dim_value in dims.items():
                    dimension_counts.setdefault(dim_name, {})
                    dimension_counts[dim_name][dim_value] = (
                        dimension_counts[dim_name].get(dim_value, 0) + 1
                    )
            stats["by_dimension"] = dimension_counts
    
            return stats
    
        except Exception as e:
            self.error_handler.handle_error(e, "task statistics calculation")
            return {}
    
