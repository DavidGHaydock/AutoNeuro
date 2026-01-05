"""
BlockManager class responsible for handling experimental blocks.
This includes block transitions, duration checking, data collection, and task presentation.
"""

import os
import random
from pathlib import Path
import json

from core.config import config

class TaskLoader:
    def __init__(self, logger, error_handler):
        
        self.config = config
        self.logger = logger
        self.error_handler = error_handler 
        
        self.tasks_dir = Path(self.config.task_space_directory)
        
        self.task_index = self._load_task_index()
        
        self.tasks_by_task_id = {}
        self.tasks_by_variant_id = {}
        self._build_task_lookup_tables()

    def build_plan_from_task_params(self, metadata: dict) -> list:
        plan = []
    
        # Add instructions screen if description is present
        instructions = metadata.get("instructions")
        instructions_duration = metadata.get("instructions_duration")
        if instructions:
            plan.append({
                "type": "instructions",
                "text": instructions,
                "duration": instructions_duration
            })
    
        stim_dur_sequence  = metadata.get('stimulus_durations', {})
        isi_sequence = metadata.get('isis', {})
    
        stimulus_files = metadata.get('stimulus_files', [])
        sequence = metadata.get('sequence', [])
    
        base_tasks_dir = os.path.join(config.base_dir, 'tasks')
        task_duration = 0.0
    
        if metadata.get("type") == "visual":
            for i, file_path in enumerate(stimulus_files):
                abs_path = os.path.join(base_tasks_dir, file_path)
                with open(abs_path, 'rb') as f:
                    data = f.read()
    
                stim_dur = stim_dur_sequence[i] if i < len(stim_dur_sequence) else 1.0
                isi_dur = isi_sequence[i] if i < len(isi_sequence) else 0.0
                task_duration += stim_dur + isi_dur
    
                plan.append({
                    'type': 'stimulus',
                    'stimulus_data': data,
                    'stimulus_item': sequence[i] if i < len(sequence) else None,
                    'index': i,
                    'total': len(stimulus_files),
                    'stim_duration': stim_dur,
                    'isi_duration': isi_dur
                })
    
        elif metadata.get("type") == "auditory":
            for i, file_path in enumerate(stimulus_files):
                abs_path = os.path.join(base_tasks_dir, file_path)
                with open(abs_path, 'rb') as f:
                    data = f.read()
    
                stim_dur = stim_dur_sequence[i] if i < len(stim_dur_sequence) else 1.0
                isi_dur = isi_sequence[i] if i < len(isi_sequence) else 0.0
                task_duration += stim_dur + isi_dur
                
                n_repeats = metadata.get("n_repeats", 1)
    
                plan.append({
                    'type': 'playing_audio',
                    'stimulus_data': data,
                    'word': sequence[i] if i < len(sequence) else None,
                    'index': i,
                    'total': len(stimulus_files),
                    'stim_duration': stim_dur,
                    'isi_duration': isi_dur,
                    'n_repeats': n_repeats
                })
    
        if len(stimulus_files) != len(stim_dur_sequence):
            self.logger.warning(
                f"Number of stimulus files ({len(stimulus_files)}) does not match number of stim durations ({len(stim_dur_sequence)})."
            )
    
        # Done marker
        plan.append({'type': 'done', 'text': 'Task completed!', 'duration': 1.0})
        
        # make sure duration includes the instructions too
        total_duration = task_duration
        
        return plan, total_duration
    
    
    def get_task_file_path(self, task_name: str):
        try:
            metadata = self._load_task(task_name)
            if metadata:
                self.logger.info(f"Loaded pre-generated task: {task_name}")
                return metadata
            else:
                self.logger.error(f"No pre-generated variants found for task: {task_name}. Skipping this task.")
                return None
        except Exception as e:
            self.error_handler.handle_error(e, "task parameter resolution")
            return None
        
    def _load_task_index(self):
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
    
    def _load_task(self, task_name: str):
        """Load a random variant's metadata for a given task name."""
        try:
            matching_variants = self.tasks_by_task_id.get(task_name, [])
            if not matching_variants:
                self.logger.warning(f"No pre-generated variants found for task: {task_name}")
                return None

            selected_variant = random.choice(matching_variants)
            selected_variant_id = selected_variant['variant_id']
            self.logger.info(f"Selected variant {selected_variant_id} for task {task_name}")

            return self._load_variant_metadata(selected_variant_id)
        
        except Exception as e:
            self.error_handler.handle_error(e, f"task loading for {task_name}")
            return None
    
    def _load_variant_metadata(self, variant_id: str):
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

        
