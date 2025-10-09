"""
Task Loader Module

Loads pre-generated tasks from disk instead of generating them on-the-fly.
This improves performance and allows for easier task modification.
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from utils.error_handling import ErrorHandler
# from utils.logging_utils import LoggerSetup  # Remove this import if not used elsewhere


class TaskLoader:
    """
    TaskLoader requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self, config=None, logger=None, generated_tasks_dir: str = None, experiment_manager=None):
        if config is None:
            raise ValueError("Config with base_dir must be provided")
        self.config = config
        if generated_tasks_dir:
            self.generated_tasks_dir = Path(generated_tasks_dir)
        else:
            self.generated_tasks_dir = Path(self.config.base_dir) / "tasks" / "generated"
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("TaskLoader")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("TaskLoader requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        self.task_index = self._load_task_index()
        
    def _map_task_data_to_output_format(self, metadata: Dict[str, Any], stimuli: Dict[str, Any]) -> Dict[str, Any]:
        """Map task data using hardcoded required fields + configurable experiment axes."""
        try:
            # Core fields (always needed by StimPresenter)
            output_data = {
                'task_id': metadata.get('task_id'),
                'variant_id': metadata.get('variant_id'),
                'type': metadata.get('type'),
                'description': metadata.get('description'),
                'duration': metadata.get('duration'),
                'inter_stimulus_interval': metadata.get('inter_stimulus_interval'),
                'sequence': stimuli.get('sequence'),
                'stimulus_files': stimuli.get('files'),
                'sequence_length': metadata.get('sequence_length')
            }
            
            # Add experiment axes from config
            experiment_axes = getattr(self.config, 'experiment_axes', [])
            for axis in experiment_axes:
                output_data[axis] = metadata.get(axis, None)
            
            return output_data
            
        except Exception as e:
            self.error_handler.handle_error(e, "task data mapping")
            return {}
        
    def _load_task_index(self) -> Dict[str, Any]:
        """Load the task index file."""
        try:
            index_file = self.generated_tasks_dir / 'task_index.json'
            if not index_file.exists():
                self.logger.error(f"Task index not found: {index_file}")
                return {}
                
            with open(index_file, 'r') as f:
                return json.load(f)
                
        except Exception as e:
            self.error_handler.handle_error(e, "task index loading")
            return {}
            
    def get_available_tasks(self) -> List[str]:
        """Get list of all available task variant IDs."""
        try:
            return [task['variant_id'] for task in self.task_index.get('generated_tasks', [])]
        except Exception as e:
            self.error_handler.handle_error(e, "available tasks retrieval")
            return []
            
    def get_random_task(self) -> Optional[str]:
        """Get a random task variant ID."""
        try:
            available_tasks = self.get_available_tasks()
            if not available_tasks:
                return None
            return random.choice(available_tasks)
        except Exception as e:
            self.error_handler.handle_error(e, "random task selection")
            return None
            
    def load_task(self, task_name: str) -> Optional[Dict[str, Any]]:
        """Load a task by task name (e.g., '0back_visual_neutral') and return task parameters."""
        try:
            # Find all variants of this task
            matching_variants = []
            for task in self.task_index.get('generated_tasks', []):
                if task.get('task_id') == task_name:
                    matching_variants.append(task['variant_id'])
                    
            if not matching_variants:
                self.logger.warning(f"No pre-generated variants found for task: {task_name}")
                return None
                
            # Select a random variant
            selected_variant = random.choice(matching_variants)
            self.logger.info(f"Selected variant {selected_variant} for task {task_name}")
            
            # Load the task data
            task_data = self.load_task_stimuli(selected_variant)
            if not task_data:
                return None
                
            # Convert to the format expected by StimPresenter
            metadata = task_data['metadata']
            stimuli = task_data['stimuli']
            
            # Debug: Log the data being processed
            self.logger.debug(f"Loaded task metadata keys: {list(metadata.keys())}")
            self.logger.debug(f"Loaded stimuli keys: {list(stimuli.keys())}")
            self.logger.debug(f"Metadata sequence length: {len(metadata.get('sequence', []))}")
            self.logger.debug(f"Stimuli sequence length: {len(stimuli.get('sequence', []))}")
            self.logger.debug(f"Stimuli files length: {len(stimuli.get('files', []))}")
            
            return self._map_task_data_to_output_format(metadata, stimuli)
            
        except Exception as e:
            self.error_handler.handle_error(e, f"task loading for {task_name}")
            return None
            
    def get_tasks_by_criteria(self, criteria: Dict[str, Any]) -> List[str]:
        """Get task variant IDs that match the given criteria."""
        try:
            matching_tasks = []
            
            for task in self.task_index.get('generated_tasks', []):
                matches = True
                for key, value in criteria.items():
                    if key not in task or task[key] != value:
                        matches = False
                        break
                        
                if matches:
                    matching_tasks.append(task['variant_id'])
                    
            return matching_tasks
            
        except Exception as e:
            self.error_handler.handle_error(e, "task filtering by criteria")
            return []
            
    def load_task_stimuli(self, variant_id: str) -> Optional[Dict[str, Any]]:
        """Load task stimuli and metadata for a given variant ID."""
        try:
            # Find task in index
            task_info = None
            for task in self.task_index.get('generated_tasks', []):
                if task['variant_id'] == variant_id:
                    task_info = task
                    break
            if not task_info:
                self.logger.error(f"Task variant not found: {variant_id}")
                return None
            # Load metadata - handle both relative and absolute paths
            task_path = task_info['path']
            project_root = Path(self.config.base_dir)
            if not Path(task_path).is_absolute():
                task_dir = project_root / task_path
            else:
                task_dir = Path(task_path)
            metadata_file = task_dir / 'metadata.json'
            if not metadata_file.exists():
                self.logger.error(f"Metadata file not found: {metadata_file}")
                return None
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            # Load stimulus files
            stimuli = self._load_stimulus_files(metadata)
            return {
                'metadata': metadata,
                'stimuli': stimuli,
                'task_info': task_info
            }
        except Exception as e:
            self.error_handler.handle_error(e, f"task stimuli loading for {variant_id}")
            return None
            
    def _load_stimulus_files(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Load stimulus file paths based on task type."""
        try:
            project_root = Path(self.config.base_dir)
            stimulus_files = []
            for file_path in metadata['stimulus_files']:
                if not Path(file_path).is_absolute():
                    abs_path = project_root / file_path
                else:
                    abs_path = Path(file_path)
                stimulus_files.append(str(abs_path))
            stimuli = {
                'type': metadata['type'],
                'files': stimulus_files,  # Return absolute file paths
                'sequence': metadata.get('sequence', [])
            }
            return stimuli
        except Exception as e:
            self.error_handler.handle_error(e, "stimulus file loading")
            return {'type': metadata['type'], 'files': [], 'sequence': []}
            
    def validate_task_files(self, variant_id: str) -> bool:
        """Check if all files for a task variant exist and are valid."""
        try:
            task_data = self.load_task_stimuli(variant_id)
            if not task_data:
                return False
                
            metadata = task_data['metadata']
            task_dir = Path(metadata.get('path', ''))
            
            # Check metadata file
            if not (task_dir / 'metadata.json').exists():
                return False
                
            # Check stimulus files
            for file_path in metadata.get('stimulus_files', []):
                if not Path(file_path).exists():
                    return False
                    
            return True
            
        except Exception as e:
            self.error_handler.handle_error(e, f"task validation for {variant_id}")
            return False
            
    def get_task_statistics(self) -> Dict[str, Any]:
        """Get statistics about available tasks using configurable experiment axes."""
        try:
            tasks = self.task_index.get('generated_tasks', [])
            
            stats = {'total_tasks': len(tasks)}
            
            # Always include type statistics
            stats['by_type'] = {}
            for task in tasks:
                task_type = task.get('type', 'unknown')
                stats['by_type'][task_type] = stats['by_type'].get(task_type, 0) + 1
            
            # Add statistics for each experiment axis
            experiment_axes = getattr(self.config, 'experiment_axes', [])
            for axis in experiment_axes:
                stats[f'by_{axis}'] = {}
                for task in tasks:
                    value = task.get(axis, 'unknown')
                    stats[f'by_{axis}'][value] = stats[f'by_{axis}'].get(value, 0) + 1
                
            return stats
            
        except Exception as e:
            self.error_handler.handle_error(e, "task statistics calculation")
            return {} 