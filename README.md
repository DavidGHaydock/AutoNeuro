# Automatic Neuroscientist

A real-time neuroscience experiment system that uses Bayesian optimization to intelligently select tasks based on participant performance.

## Quick Start

### For Real-time Experiments (fMRI/EEG)
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your experiment:**
   - Edit `autoNeuro/core/config.py` to set your modality (fMRI/EEG) and parameters
   - Set `offline_mode = False` for real-time data collection
   - Configure your data acquisition parameters (ports, device settings)
   - Add your task JSON files to the `tasks/` directory (in root)

3. **Connect your equipment:**
   - Ensure your fMRI/EEG equipment is connected and streaming
   - Verify the system can receive data on the configured ports

4. **Run the experiment:**
   ```bash
   python run_experiment.py
   ```

### For Testing/Simulation (Offline Mode)
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your experiment:**
   - Edit `autoNeuro/core/config.py` to set your modality (fMRI/EEG) and parameters
   - Set `offline_mode = True` for testing with sample data
   - Add your task JSON files to the `tasks/` directory (in root)

3. **Add sample data (optional):**
   - Place sample data files in `Data/eegData/` or `Data/testData/` for testing
   - If no sample data is provided, the system will generate simulated data

4. **Run the experiment:**
   ```bash
   python run_experiment.py
   ```

## Project Structure

The project is organized for clarity and ease of use:

```
AUTOMATIC_NEUROSCIENTIST/
├── autoNeuro/              # Core application code
│   ├── core/               # Main pipeline components
│   │   ├── config.py       # User configures here
│   │   ├── main.py         # Entry point
│   │   ├── pipeline.py     # Main experiment flow
│   │   └── data_structures.py  # Core data types
│   ├── managers/           # Task and block management
│   │   ├── agent.py        # Bayesian optimization agent
│   │   ├── block_manager.py # Experimental block handling
│   │   ├── task_manager.py # Task space management
│   │   └── timing_manager.py # Timing control
│   ├── presentation/       # Stimulus presentation
│   │   ├── StimPresenter.py # Main presenter
│   │   ├── feedback_handler.py # Button press and response tracking
│   │   ├── persistent_window_manager.py # Persistent display
│   │   ├── task_loader.py  # Task file loading
│   │   └── visualization.py # Real-time plots
│   ├── processing/         # Data processing
│   │   ├── acquisition.py  # Data acquisition
│   │   ├── processing.py   # Preprocessing
│   │   └── metrics.py      # Metric calculation
│   ├── utils/              # Utilities
│   │   ├── data_saver.py   # Experiment results and feedback saving
│   │   ├── error_handling.py # Error management
│   │   └── logging_utils.py # Logging system
│   ├── visualization/      # Analysis and plotting
│   │   └── bayesian_visualization.py # Bayesian results
│   └── requirements.txt    # Dependencies
├── tasks/                  # Task files and utilities
│   ├── generate_tasks.py   # Task generation script
│   ├── create_task_index.py # Task indexing
│   └── [your_task_files.json] # Add your tasks here
├── Data/                   # Offline data storage (for testing/simulation)
│   ├── eegData/           # Sample EEG data files (offline mode only)
│   ├── testData/          # Sample fMRI data (offline mode only)
│   └── mask/              # Brain masks for preprocessing
├── docs/                   # Documentation
├── logs/                   # Experiment logs
├── results/                # Experiment results and plots
│   ├── blocks/             # Block summaries with feedback
│   ├── feedback/           # Feedback analysis files
│   ├── experiments/        # Complete experiment summaries
│   └── bayesian_optimization_plots/  # Bayesian optimization visualizations
├── run_experiment.py       # Main entry point
└── plot_bayesian_results.py # Results visualization script
```

## Configuration

### Modality Switching

To switch between fMRI and EEG:

1. **Edit `autoNeuro/core/config.py`:**
   ```python
   # Change this line in create_default method:
   modality = 'fmri'  # or 'eeg'
   
   # For fMRI, also set:
   target_metric = 'mean_bold'
   
   # For EEG, also set:
   target_metric = 'shannon_entropy'
   ```

2. **Key parameters to adjust:**
   - `experiment_duration`: Total experiment time
   - `task_duration`: Duration of each task block
   - `rest_duration`: Duration of rest periods
   - `agent_type`: 'bayesian' or 'binary'

### Adding Your Own Tasks

1. **Create task JSON files** in the `tasks/` directory (root level)
2. **Update the config** to point to your task file:
   ```python
   task_space_json_path = "tasks/your_tasks.json"
   ```

3. **Task JSON format:**
   ```json
   {
     "dimensions": ["cognitive_load", "modality_weight", "emotional_intensity"],
     "tasks": [
       {
         "id": "task_1",
         "cognitive_load": 0.5,
         "modality_weight": 0.3,
         "emotional_intensity": 0.2
       }
     ]
   }
   ```

## Bayesian Optimization

The system uses Bayesian optimization to intelligently select tasks:

- **Exploration**: Tries new task combinations
- **Exploitation**: Focuses on high-performing tasks
- **Balanced**: Combines both strategies

### Agent Configuration

In `autoNeuro/core/config.py`:
```python
agent_type = 'bayesian'  # 'bayesian' or 'binary'
bayesian_strategy = 'balanced'  # 'exploration', 'exploitation', 'balanced'
bayesian_exploration_weight = 0.1
bayesian_min_samples = 3
```

## Data Collection and Feedback

### Feedback Handler (`presentation/feedback_handler.py`)

The system automatically tracks participant responses during tasks:

- **Button presses** and response times
- **Response types**: correct, incorrect, missed, false alarm
- **Accuracy calculations** and statistics
- **Response window validation**

The feedback handler integrates with the stimulus presentation system to collect comprehensive response data for each task.

### Data Saver (`utils/data_saver.py`)

When your experiment finishes, the system automatically saves all results to structured files:

- **Block summaries** with timing and metrics
- **Feedback analysis** with response statistics
- **Experiment metadata** and configuration
- **Bayesian optimization results**

#### Saved Files Structure

```
results/
├── blocks/
│   └── block_summary_[experiment_id].csv      # All blocks with feedback
├── feedback/
│   ├── feedback_summary_[experiment_id].csv   # Dedicated feedback analysis
│   └── feedback_[task_id]_[timestamp].json    # Individual task feedback
├── experiments/
│   └── experiment_summary_[experiment_id].json # Complete experiment data
└── bayesian_optimization_plots/               # Bayesian optimization results
```

#### Feedback Data Fields

- **Response times** and accuracy
- **Button presses** and expected responses
- **Response types** (correct/incorrect/missed/false alarm)
- **Task metadata** and timing information
- **Comprehensive statistics** (mean/median response times)

## Visualization

### Real-time Plots
- Performance over time
- Task space exploration
- Metric evolution

### Post-experiment Analysis
```bash
python plot_bayesian_results.py
```

This generates comprehensive plots showing:
- Performance trends
- Task selection patterns
- Bayesian optimization behavior

Plots are saved to `results/bayesian_optimization_plots/`

## Cross-Platform Compatibility

### Windows Setup
1. Install Python 3.8+
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `python run_experiment.py`

### macOS/Linux Setup
1. Install Python 3.8+
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `python run_experiment.py`

## Troubleshooting

### Common Issues

1. **Import errors**: Make sure you're running from the root directory
2. **Path issues**: Check that `autoNeuro/core/config.py` paths are correct for your system
3. **Missing data (offline mode)**: Ensure sample data files exist in `Data/` directories if using offline mode
4. **Real-time connection issues**: Check port numbers and device connections for real-time data collection

### Logs

Check the `logs/` directory for detailed error information:
- `MainApplication.log`: Main application flow
- `Pipeline.log`: Pipeline execution
- `AgentDecisions.log`: Bayesian agent decisions
- `DataDebug.log`: Data processing details
- `FeedbackHandler.log`: Response tracking
- `DataSaver.log`: Data saving operations

## Advanced Usage

### Custom Metrics

Add new metrics in `autoNeuro/processing/metrics.py`:
```python
def compute_custom_metric(self, data: np.ndarray) -> float:
    # Your custom metric calculation
    return metric_value
```

### Custom Agents

Extend the agent system in `autoNeuro/managers/agent.py`:
```python
def agent_custom(previous_metric, completed_task_name, completed_task_metric, config, agent_logger):
    # Your custom agent logic
    return next_task_name
```

### Real-time Data

For real-time fMRI/EEG:
1. Set `offline_mode = False` in config
2. Configure data acquisition parameters (port numbers, device settings)
3. Ensure your fMRI/EEG equipment is connected and streaming
4. The system will collect data directly from your equipment in real-time

### Offline Data (Testing/Simulation)

For testing or simulation:
1. Set `offline_mode = True` in config
2. Place sample data files in the `Data/` directory:
   - `Data/eegData/` for EEG sample files
   - `Data/testData/` for fMRI sample files
3. The system will use these files to simulate real-time data collection

---

**For detailed documentation, see the individual module docstrings and comments in the code.**
