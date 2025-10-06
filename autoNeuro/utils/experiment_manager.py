"""
Experiment Manager Module

Handles the creation and organization of timestamped experiment folders and data saving.
Each experiment run gets its own folder with the structure:
results/
  Results_YY_MM_DD_HH_MM_SS/
    logs_YY_MM_DD_HH_MM_SS/
    blocks/
    experiments/
    feedback/
    bayesian/
"""

import os
import json
import time
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, asdict
import numpy as np

from .logging_utils import LoggerSetup


@dataclass
class FeedbackData:
    """Structured feedback data for a single task."""
    task_id: str
    task_name: str
    block_start_time: float
    block_end_time: float
    stimulus_index: Optional[int] = None
    response_time: Optional[float] = None
    button_pressed: Optional[str] = None
    expected_response: Optional[str] = None
    response_type: Optional[str] = None  # 'correct', 'incorrect', 'missed', 'false_alarm'
    accuracy: Optional[float] = None
    total_stimuli: Optional[int] = None
    correct_responses: Optional[int] = None
    incorrect_responses: Optional[int] = None
    missed_responses: Optional[int] = None
    false_alarms: Optional[int] = None
    mean_response_time: Optional[float] = None
    median_response_time: Optional[float] = None

@dataclass
class BlockResult:
    """Complete block result including data and feedback."""
    block_id: str
    block_type: str  # 'task' or 'rest'
    start_time: float
    end_time: float
    duration: float
    task_name: Optional[str] = None
    metric: Optional[float] = None
    data_points_count: int = 0
    feedback: Optional[FeedbackData] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class ExperimentResult:
    """Complete experiment result."""
    experiment_id: str
    start_time: float
    end_time: float
    duration: float
    modality: str
    offline_mode: bool
    total_blocks: int
    task_blocks: int
    rest_blocks: int
    blocks: List[BlockResult]
    config_summary: Dict[str, Any]
    agent_type: str
    bayesian_results: Optional[Dict[str, Any]] = None


class ExperimentManager:
    """Manages experiment folder creation, organization, and data saving."""
    
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.experiment_timestamp = None
        self.experiment_folder = None
        self.logs_folder = None
        self.blocks_folder = None
        self.experiments_folder = None
        self.feedback_folder = None
        self.bayesian_folder = None
        
        # Create timestamp for this experiment
        self._create_experiment_timestamp()
        
        # Create folder structure
        self._create_folder_structure()
        
        # Set up logger for this experiment
        self.logger = self._setup_experiment_logger()
        
        # Store experiment data
        self.blocks: List[BlockResult] = []
        self.experiment_start_time: Optional[float] = None
        self.experiment_end_time: Optional[float] = None
        self.config_summary: Dict[str, Any] = {}
        
    def _create_experiment_timestamp(self) -> None:
        """Create a timestamp string for this experiment."""
        now = datetime.now()
        self.experiment_timestamp = now.strftime("%y_%m_%d_%H_%M_%S")
        
    def _create_folder_structure(self) -> None:
        """Create the folder structure for this experiment."""
        # Main results directory
        results_dir = os.path.join(self.base_dir, "results")
        os.makedirs(results_dir, exist_ok=True)
        
        # Experiment-specific folder
        self.experiment_folder = os.path.join(results_dir, f"Results_{self.experiment_timestamp}")
        os.makedirs(self.experiment_folder, exist_ok=True)
        
        # Subdirectories
        self.logs_folder = os.path.join(self.experiment_folder, f"logs_{self.experiment_timestamp}")
        self.blocks_folder = os.path.join(self.experiment_folder, "blocks")
        self.experiments_folder = os.path.join(self.experiment_folder, "experiments")
        self.feedback_folder = os.path.join(self.experiment_folder, "feedback")
        self.bayesian_folder = os.path.join(self.experiment_folder, "bayesian")
        
        # Create all subdirectories
        for folder in [self.logs_folder, self.blocks_folder, self.experiments_folder, 
                      self.feedback_folder, self.bayesian_folder]:
            os.makedirs(folder, exist_ok=True)
            
    def _setup_experiment_logger(self) -> Any:
        """Set up logging for this experiment using the timestamped logs folder."""
        # Create a logger for the experiment manager directly in the logs folder
        logger = LoggerSetup.setup_logger(self.logs_folder, "ExperimentManager")
        logger.info(f"Created experiment folder structure: {self.experiment_folder}")
        logger.info(f"Logs will be saved to: {self.logs_folder}")
        
        return logger
        
    def setup_logging_for_component(self, component_name: str, add_console_handler: bool = True) -> Any:
        """Set up logging for a specific component using the experiment's timestamped logs folder."""
        return LoggerSetup.setup_logger(self.logs_folder, component_name, add_console_handler)
        
    def get_experiment_id(self) -> str:
        """Get the experiment ID (timestamp)."""
        return self.experiment_timestamp
        
    def get_folder_paths(self) -> Dict[str, str]:
        """Get all folder paths for this experiment."""
        return {
            'experiment_folder': self.experiment_folder,
            'logs_folder': self.logs_folder,
            'blocks_folder': self.blocks_folder,
            'experiments_folder': self.experiments_folder,
            'feedback_folder': self.feedback_folder,
            'bayesian_folder': self.bayesian_folder
        }
        
    def get_file_path(self, subfolder: str, filename: str) -> str:
        """Get the full path for a file in a specific subfolder."""
        folder_map = {
            'logs': self.logs_folder,
            'blocks': self.blocks_folder,
            'experiments': self.experiments_folder,
            'feedback': self.feedback_folder,
            'bayesian': self.bayesian_folder
        }
        
        if subfolder not in folder_map:
            raise ValueError(f"Unknown subfolder: {subfolder}")
            
        return os.path.join(folder_map[subfolder], filename)
        
    def log_experiment_info(self, config: Any) -> None:
        """Log experiment information."""
        self.logger.info("=" * 50)
        self.logger.info("EXPERIMENT START")
        self.logger.info("=" * 50)
        self.logger.info(f"Experiment ID: {self.experiment_timestamp}")
        self.logger.info(f"Experiment folder: {self.experiment_folder}")
        self.logger.info(f"Modality: {getattr(config, 'modality', 'unknown')}")
        self.logger.info(f"Offline mode: {getattr(config, 'offline_mode', 'unknown')}")
        self.logger.info(f"Agent type: {getattr(config, 'agent_type', 'unknown')}")
        self.logger.info(f"Experiment duration: {getattr(config, 'experiment_duration', 'unknown')}s")
        self.logger.info("=" * 50)
    
    # Data saving methods (moved from DataSaver)
    def start_experiment(self, config: Any) -> None:
        """Initialize experiment tracking."""
        self.experiment_start_time = time.time()
        self.config_summary = self._extract_config_summary(config)
        self.logger.info(f"Started experiment tracking: {self.experiment_timestamp}")
        
    def add_block_result(self, block_data: Dict[str, Any]) -> None:
        """Add a completed block result."""
        try:
            # Extract feedback data if present
            feedback_data = None
            if 'feedback' in block_data.get('metadata', {}):
                feedback = block_data['metadata']['feedback']
                feedback_data = FeedbackData(
                    task_id=block_data.get('task_name', 'unknown'),
                    task_name=block_data.get('task_name', 'unknown'),
                    block_start_time=block_data.get('start_time', 0),
                    block_end_time=block_data.get('end_time', 0),
                    stimulus_index=feedback.get('value'),
                    response_time=feedback.get('response_time'),
                    button_pressed=feedback.get('button_pressed'),
                    expected_response=feedback.get('expected_response'),
                    response_type=feedback.get('response_type'),
                    accuracy=feedback.get('accuracy'),
                    total_stimuli=feedback.get('total_stimuli'),
                    correct_responses=feedback.get('correct_responses'),
                    incorrect_responses=feedback.get('incorrect_responses'),
                    missed_responses=feedback.get('missed_responses'),
                    false_alarms=feedback.get('false_alarms'),
                    mean_response_time=feedback.get('mean_response_time'),
                    median_response_time=feedback.get('median_response_time')
                )
            
            # Create block result
            block_result = BlockResult(
                block_id=f"block_{len(self.blocks) + 1}",
                block_type=block_data.get('block_type', 'unknown'),
                task_name=block_data.get('task_name'),
                start_time=block_data.get('start_time', 0),
                end_time=block_data.get('end_time', 0),
                duration=block_data.get('duration', 0),
                metric=block_data.get('metric'),
                data_points_count=block_data.get('data_points_count', 0),
                feedback=feedback_data,
                metadata=block_data.get('metadata', {})
            )
            
            self.blocks.append(block_result)
            self.logger.debug(f"Added block result: {block_result.block_id}")
            
        except Exception as e:
            self.logger.error(f"Error adding block result: {str(e)}")
    
    def save_feedback_data(self, feedback: FeedbackData) -> str:
        """Save individual feedback data to JSON file."""
        try:
            filename = f"feedback_{feedback.task_id}_{int(feedback.block_start_time)}.json"
            filepath = self.get_file_path("feedback", filename)
            
            with open(filepath, 'w') as f:
                json.dump(asdict(feedback), f, indent=2, default=str)
            
            self.logger.info(f"Saved feedback data: {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"Error saving feedback data: {str(e)}")
            return ""
    
    def save_block_summary_csv(self) -> str:
        """Save block summary to CSV file."""
        try:
            filename = f"block_summary_{self.experiment_timestamp}.csv"
            filepath = self.get_file_path("blocks", filename)
            
            # Prepare data for CSV
            csv_data = []
            for block in self.blocks:
                row = {
                    'block_id': block.block_id,
                    'block_type': block.block_type,
                    'task_name': block.task_name or '',
                    'start_time': block.start_time,
                    'end_time': block.end_time,
                    'duration': block.duration,
                    'metric': block.metric or '',
                    'data_points_count': block.data_points_count,
                }
                
                # Add feedback data if present
                if block.feedback:
                    row.update({
                        'stimulus_index': block.feedback.stimulus_index or '',
                        'response_time': block.feedback.response_time or '',
                        'button_pressed': block.feedback.button_pressed or '',
                        'response_type': block.feedback.response_type or '',
                        'accuracy': block.feedback.accuracy or '',
                        'total_stimuli': block.feedback.total_stimuli or '',
                        'correct_responses': block.feedback.correct_responses or '',
                        'incorrect_responses': block.feedback.incorrect_responses or '',
                        'missed_responses': block.feedback.missed_responses or '',
                        'false_alarms': block.feedback.false_alarms or '',
                        'mean_response_time': block.feedback.mean_response_time or '',
                        'median_response_time': block.feedback.median_response_time or ''
                    })
                
                csv_data.append(row)
            
            # Write CSV
            if csv_data:
                df = pd.DataFrame(csv_data)
                df.to_csv(filepath, index=False)
                self.logger.info(f"Saved block summary CSV: {filepath}")
                return filepath
            
        except Exception as e:
            self.logger.error(f"Error saving block summary CSV: {str(e)}")
        
        return ""
    
    def save_experiment_summary(self, agent_history: Optional[List[Dict[str, Any]]] = None) -> str:
        """Save complete experiment summary."""
        try:
            self.experiment_end_time = time.time()
            
            # Count block types
            task_blocks = len([b for b in self.blocks if b.block_type == 'task'])
            rest_blocks = len([b for b in self.blocks if b.block_type == 'rest'])
            
            # Create experiment result
            experiment_result = ExperimentResult(
                experiment_id=self.experiment_timestamp,
                start_time=self.experiment_start_time or 0,
                end_time=self.experiment_end_time,
                duration=self.experiment_end_time - (self.experiment_start_time or 0),
                modality=self.config_summary.get('modality', 'unknown'),
                offline_mode=self.config_summary.get('offline_mode', True),
                total_blocks=len(self.blocks),
                task_blocks=task_blocks,
                rest_blocks=rest_blocks,
                blocks=self.blocks,
                config_summary=self.config_summary,
                agent_type=self.config_summary.get('agent_type', 'unknown'),
                bayesian_results=self._extract_bayesian_results(agent_history)
            )
            
            # Save to JSON
            filename = f"experiment_summary_{self.experiment_timestamp}.json"
            filepath = self.get_file_path("experiments", filename)
            
            with open(filepath, 'w') as f:
                json.dump(asdict(experiment_result), f, indent=2, default=str)
            
            self.logger.info(f"Saved experiment summary: {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"Error saving experiment summary: {str(e)}")
            return ""
    
    def save_feedback_summary_csv(self) -> str:
        """Save feedback summary to CSV file."""
        try:
            # Filter blocks with feedback
            feedback_blocks = [b for b in self.blocks if b.feedback is not None]
            
            if not feedback_blocks:
                self.logger.info("No feedback data to save")
                return ""
            
            filename = f"feedback_summary_{self.experiment_timestamp}.csv"
            filepath = self.get_file_path("feedback", filename)
            
            # Prepare feedback data
            feedback_data = []
            for block in feedback_blocks:
                feedback = block.feedback
                row = {
                    'block_id': block.block_id,
                    'task_id': feedback.task_id,
                    'task_name': feedback.task_name,
                    'block_start_time': feedback.block_start_time,
                    'block_end_time': feedback.block_end_time,
                    'stimulus_index': feedback.stimulus_index or '',
                    'response_time': feedback.response_time or '',
                    'button_pressed': feedback.button_pressed or '',
                    'expected_response': feedback.expected_response or '',
                    'response_type': feedback.response_type or '',
                    'accuracy': feedback.accuracy or '',
                    'total_stimuli': feedback.total_stimuli or '',
                    'correct_responses': feedback.correct_responses or '',
                    'incorrect_responses': feedback.incorrect_responses or '',
                    'missed_responses': feedback.missed_responses or '',
                    'false_alarms': feedback.false_alarms or '',
                    'mean_response_time': feedback.mean_response_time or '',
                    'median_response_time': feedback.median_response_time or '',
                    'block_metric': block.metric or ''
                }
                feedback_data.append(row)
            
            # Write CSV
            df = pd.DataFrame(feedback_data)
            df.to_csv(filepath, index=False)
            self.logger.info(f"Saved feedback summary CSV: {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"Error saving feedback summary CSV: {str(e)}")
            return ""
    
    def save_bayesian_results(self, bayesian_data: Dict[str, Any]) -> str:
        """Save Bayesian optimization results to JSON file."""
        try:
            filename = f"bayesian_results_{self.experiment_timestamp}.json"
            filepath = self.get_file_path("bayesian", filename)
            
            with open(filepath, 'w') as f:
                json.dump(bayesian_data, f, indent=2, default=str)
            
            self.logger.info(f"Saved Bayesian results: {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"Error saving Bayesian results: {str(e)}")
            return ""
    
    def save_all_results(self, agent_history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, str]:
        """Save all experiment results and return file paths."""
        try:
            saved_files = {}
            
            # Save block summary
            csv_path = self.save_block_summary_csv()
            if csv_path:
                saved_files['block_summary_csv'] = csv_path
            
            # Save feedback summary
            feedback_csv_path = self.save_feedback_summary_csv()
            if feedback_csv_path:
                saved_files['feedback_summary_csv'] = feedback_csv_path
            
            # Save experiment summary
            summary_path = self.save_experiment_summary(agent_history)
            if summary_path:
                saved_files['experiment_summary_json'] = summary_path
            
            # Save individual feedback files
            feedback_files = []
            for block in self.blocks:
                if block.feedback:
                    feedback_path = self.save_feedback_data(block.feedback)
                    if feedback_path:
                        feedback_files.append(feedback_path)
            
            if feedback_files:
                saved_files['individual_feedback_files'] = feedback_files
            
            # Save Bayesian results if available
            if agent_history:
                bayesian_data = self._extract_bayesian_results(agent_history)
                if bayesian_data:
                    bayesian_json = self.save_bayesian_results(bayesian_data)
                    if bayesian_json:
                        saved_files['bayesian_results'] = bayesian_json
            
            self.logger.info(f"Saved all experiment results: {list(saved_files.keys())}")
            return saved_files
            
        except Exception as e:
            self.logger.error(f"Error saving all results: {str(e)}")
            return {}
    
    def _extract_config_summary(self, config: Any) -> Dict[str, Any]:
        """Extract relevant config parameters for summary."""
        try:
            return {
                'modality': getattr(config, 'modality', 'unknown'),
                'offline_mode': getattr(config, 'offline_mode', True),
                'experiment_duration': getattr(config, 'experiment_duration', 0),
                'task_duration': getattr(config, 'task_duration', 0),
                'rest_duration': getattr(config, 'rest_duration', 0),
                'agent_type': getattr(config, 'agent_type', 'unknown'),
                'target_metric': getattr(config, 'target_metric', 'unknown'),
                'bayesian_strategy': getattr(config, 'bayesian_strategy', 'unknown'),
                'bayesian_exploration_weight': getattr(config, 'bayesian_exploration_weight', 0),
                'bayesian_min_samples': getattr(config, 'bayesian_min_samples', 0)
            }
        except Exception as e:
            self.logger.error(f"Error extracting config summary: {str(e)}")
            return {}
    
    def _extract_bayesian_results(self, agent_history: Optional[List[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
        """Extract Bayesian optimization results if available."""
        if not agent_history:
            return None
        
        try:
            # Extract BO information from task history
            bo_info_available = any('bo_info' in h for h in agent_history)
            
            result = {
                'total_trials': len(agent_history),
                'task_history': agent_history,
                'best_performance': max([h.get('metric', 0) for h in agent_history]) if agent_history else 0,
                'average_performance': np.mean([h.get('metric', 0) for h in agent_history]) if agent_history else 0,
                'unique_tasks_tried': len(set([h.get('task_id', '') for h in agent_history])),
                'bo_info_available': bo_info_available
            }
            
            # Add BO-specific analysis if available
            if bo_info_available:
                bo_trials = [h for h in agent_history if 'bo_info' in h]
                result['bo_analysis'] = {
                    'bo_trials': len(bo_trials),
                    'acquisition_functions_used': list(set([h['bo_info'].get('acquisition_function', 'unknown') for h in bo_trials])),
                    'exploration_phase_trials': len([h for h in bo_trials if h['bo_info'].get('exploration_phase', False)]),
                    'average_acquisition_value': np.mean([h['bo_info'].get('acquisition_value', 0) for h in bo_trials]),
                    'average_gp_uncertainty': np.mean([h['bo_info'].get('gp_std', 0) for h in bo_trials if h['bo_info'].get('gp_std') is not None])
                }
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting Bayesian results: {str(e)}")
            return None 