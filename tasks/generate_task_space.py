#!/usr/bin/env python3
"""
Self-configuring task space generator (updated with:
- automatic task type detection,
- per-task instructions from TASK_FUNCTIONS,
- sequence length and instruction duration in metadata).
"""

import itertools
import random
import shutil
import json
import numpy as np
from pathlib import Path
from scipy.stats import gamma
from datetime import datetime
import soundfile as sf

# ============================================================
# USER CONFIGURATION SECTION
# ============================================================

STIMULUS_ROOT = Path("stimuli")
OUTPUT_ROOT   = Path("generated_test")

dimension_config = {
    "modality_weight": {
        "type": "stimulus",
        "levels": ["visual", "auditory"]
    },
    "emotional_intensity": {
        "type": "stimulus",
        "levels": ["neutral", "emotional"]
    },
    "cognitive_load": {
        "type": "task",
        "levels": ["target_detection", "1-back", "2-back"]
    }
}

axis_limits = [-1, 1]

N_STIMULUS_PER_BLOCK = 10
N_VARIANTS_PER_TASK_COMBO = 4
INSTRUCTION_DURATION_S = 10

N_AUDIO_REPEATS = 1 # for any audio stimuli

TARGET_RATIO = 0.2
DEFAULT_VISUAL_STIMULUS_DURATION = 2.0 # visual only

DEFAULT_ISI = 1.0

ISI_JITTER_RANGE = (-0.3, 0.3) # RANGE AROUND THE DEFAULT ISI
TR = 1.0  # seconds per volume

# Drift regressors (polynomial baseline terms)
ADD_DRIFT_TERMS = True     # set False to disable
DRIFT_POLY_DEGREE = 2      # 0=intercept only, 1=+linear, 2=+quadratic, etc.
STANDARDIZE_DESIGN = True  # z-score non-constant columns for numeric stability



# ============================================================
# TASK SEQUENCE GENERATION FUNCTIONS
# ============================================================

def generate_target_detection_sequence(stimuli, target_ratio):
    """Target detection: press when the same stimulus as the FIRST appears again."""
    target = stimuli[0]
    sequence = stimuli.copy()
    num_targets = max(1, int(len(stimuli) * target_ratio))
    for _ in range(num_targets):
        pos = random.randint(1, len(sequence))
        sequence.insert(pos, target)
    targets = [i for i, s in enumerate(sequence) if s == target and i != 0]
    return sequence, targets


def generate_one_back_sequence(stimuli, target_ratio):
    """1-back: press when the same stimulus repeats immediately after itself."""
    base = stimuli.copy()
    random.shuffle(base)
    num_targets = max(1, int(len(stimuli) * target_ratio))
    positions = sorted(random.sample(range(1, len(base)), k=min(num_targets, max(1, len(base)-1))))
    seq = []
    target_indices = []
    for i, item in enumerate(base):
        if i in positions and len(seq) >= 1:
            seq.append(seq[-1])
            target_indices.append(len(seq) - 1)
        seq.append(item)
    return seq, target_indices


def generate_two_back_sequence(stimuli, target_ratio):
    """2-back: press when the same stimulus appears as two before."""
    base = stimuli.copy()
    random.shuffle(base)
    num_targets = max(1, int(len(stimuli) * target_ratio))
    if len(base) < 2:
        return base, []
    positions = sorted(random.sample(range(2, len(base)), k=min(num_targets, max(1, len(base)-2))))
    seq = [base[0], base[1]]
    target_indices = []
    for i in range(2, len(base)):
        if i in positions and len(seq) >= 2:
            seq.append(seq[-2])
            target_indices.append(len(seq) - 1)
        seq.append(base[i])
    return seq, target_indices


# Each task label now includes a function + instructions text
TASK_FUNCTIONS = {
    "target_detection": {
        "function": generate_target_detection_sequence,
        "instructions": "Press the button when the same stimulus as the first appears again."
    },
    "1-back": {
        "function": generate_one_back_sequence,
        "instructions": "Press the button when the same stimulus repeats immediately after itself."
    },
    "2-back": {
        "function": generate_two_back_sequence,
        "instructions": "Press the button when the current stimulus matches the one two before."
    },
}


# ============================================================
# INITIALISE PARAMETER SPACE & MAPPING
# ============================================================

PARAMETER_SPACE = {}
STIMULUS_MAPPING = {}

for dim_name, cfg in dimension_config.items():
    dim_labels = cfg["levels"]
    n_levels = len(dim_labels)
    values = [np.mean(axis_limits)] if n_levels == 1 else np.linspace(axis_limits[0], axis_limits[1], n_levels).tolist()
    PARAMETER_SPACE[dim_name] = values
    STIMULUS_MAPPING[dim_name] = {val: label for val, label in zip(values, dim_labels)}


# ============================================================
# DESIGN MATRIX FUNCTIONS
# ============================================================

def spm_hrf(tr, oversampling=16, time_length=32.0):
    """Canonical SPM double-gamma HRF."""
    dt = tr / oversampling
    time = np.arange(0, time_length, dt)
    peak1 = gamma.pdf(time, 6)
    peak2 = gamma.pdf(time, 16) / 6
    hrf = peak1 - peak2
    hrf /= np.max(hrf)
    return hrf

def build_polynomial_drift(n_timepoints: int, degree: int) -> (np.ndarray, list):
    """
    Return an (n_timepoints x (degree+1)) matrix with columns:
      poly0 (intercept), poly1 (linear), poly2 (quadratic), ...
    The time base is scaled to [-1, 1] for numerical conditioning.
    """
    t = np.linspace(-1.0, 1.0, n_timepoints)
    cols = []
    names = []
    for d in range(degree + 1):
        cols.append(t**d)                 # d=0 is the intercept
        names.append(f"poly{d}")
    X = np.column_stack(cols)
    return X, names


def build_design_matrix(
    onsets: list,
    total_duration: float,
    TR: float,
    add_drift_terms: bool = True,
    drift_poly_degree: int = 2,
    standardize: bool = True,
) -> tuple[np.ndarray, list]:
    """
    Build a design matrix containing:
      - HRF-convolved task regressor
      - optional low-order polynomial drift terms
    Returns (design_matrix, column_names).
    """
    # --- HRF-convolved task regressor ---
    n_timepoints = int(np.ceil(total_duration) / TR)
    stim_vector = np.zeros(n_timepoints)
    for onset in onsets:
        idx = int(onset / TR)
        if idx < len(stim_vector):
            stim_vector[idx] = 1.0

    hrf = spm_hrf(TR)
    task_reg = np.convolve(stim_vector, hrf)[:len(stim_vector)].reshape(-1, 1)

    design_cols = [task_reg]
    design_names = ["task_hrf"]

    # --- Polynomial drifts ---
    if add_drift_terms and drift_poly_degree >= 0:
        drift_X, drift_names = build_polynomial_drift(n_timepoints, drift_poly_degree)
        if standardize and drift_X.shape[1] > 1:
            stds = drift_X[:, 1:].std(axis=0, ddof=1)
            stds[stds == 0] = 1.0  # prevent division by zero
            drift_X[:, 1:] = (drift_X[:, 1:] - drift_X[:, 1:].mean(axis=0)) / stds

        design_cols.append(drift_X)
        design_names.extend(drift_names)

    # --- Stack all columns ---
    design_matrix = np.hstack(design_cols)

    if standardize:
        design_matrix[:, 0] = (design_matrix[:, 0] - design_matrix[:, 0].mean()) / (
            design_matrix[:, 0].std(ddof=1) or 1.0
        )

    return design_matrix, design_names



# ============================================================
# TYPE DETECTION (visual vs auditory)
# ============================================================

def detect_task_type(stim_files):
    """Infer task type based on stimulus file extensions."""
    audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".m4a"}
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif"}
    if not stim_files:
        return "unknown"
    ext = stim_files[0].suffix.lower()
    if ext in audio_exts:
        return "auditory"
    elif ext in image_exts:
        return "visual"
    return "unknown"


# ============================================================
# AUDIO DURATION DETECTION
# ============================================================


def get_stimulus_duration(stim_file: Path, default_duration: float) -> float:
    """
    Determine the playback duration of a stimulus file.
    For audio, read its actual duration; for other types, return the default.
    """
    audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".m4a"}

    ext = stim_file.suffix.lower()

    # --- Audio stimuli ---
    if ext in audio_exts:
        try:
            with sf.SoundFile(str(stim_file)) as f:
                duration = len(f) / f.samplerate
            return float(duration)
        except Exception as e:
            print(f"⚠️ Could not read duration for {stim_file}: {e}")
            return default_duration

    # --- Images or others ---
    return default_duration



# ============================================================
# MAIN TASK SPACE GENERATION
# ============================================================

def generate_task_space():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    dimension_names = list(PARAMETER_SPACE.keys())
    dimension_ids = [f"dimension_{i+1}" for i in range(len(dimension_names))]

    task_index_entries = []
    task_space_summary = {
        "dimensions": dimension_ids,
        "dimension_labels": dict(zip(dimension_ids, dimension_names)),
        "tasks": []
    }

    combo_iter = list(itertools.product(*PARAMETER_SPACE.values()))

    for combo in combo_iter:
        label_map = dict(zip(dimension_ids, dimension_names))
        value_map = dict(zip(dimension_ids, combo))

        folder_labels = []
        task_function = None
        task_label = None
        task_instructions = ""

        # Identify what this combo means
        for dim_id, dim_name in zip(dimension_ids, dimension_names):
            val = value_map[dim_id]
            label = STIMULUS_MAPPING[dim_name][val]
            dim_type = dimension_config[dim_name]["type"]

            if dim_type == "stimulus":
                folder_labels.append(label)
            elif dim_type == "task":
                task_label = label
                entry = TASK_FUNCTIONS.get(label, {})
                task_function = entry.get("function")
                task_instructions = entry.get("instructions", "")

        # Locate stimulus directory
        stim_dir = STIMULUS_ROOT.joinpath(*folder_labels)
        if not stim_dir.exists():
            raise FileNotFoundError(f"Stimulus folder not found: {stim_dir}")

        all_stimulus_files = sorted(stim_dir.glob("*"))
        if not all_stimulus_files:
            raise ValueError(f"No stimulus files found in: {stim_dir}")

        task_type = detect_task_type(all_stimulus_files)

        for variant_idx in range(1, N_VARIANTS_PER_TASK_COMBO + 1):
            task_id = "_".join(folder_labels + ([task_label] if task_label else []))
            variant_id = f"{task_id}_variant_{variant_idx}"
            task_output_dir = OUTPUT_ROOT / variant_id
            task_output_dir.mkdir(parents=True, exist_ok=True)

            base_count = min(N_STIMULUS_PER_BLOCK, len(all_stimulus_files))
            stimulus_files = random.sample(all_stimulus_files, base_count)

            if callable(task_function):
                sequence, target_indices = task_function(stimulus_files, TARGET_RATIO)
            else:
                sequence = stimulus_files
                target_indices = []

            copied_files = []
            for i, stim_file in enumerate(sequence, start=1):
                dest = task_output_dir / f"{variant_id}_stimulus_{i:03d}{stim_file.suffix}"
                shutil.copy(stim_file, dest)
                copied_files.append(dest)

            # get the duration of the sound file, otherwise just use defaultß
            stimulus_durations = [
                get_stimulus_duration(f, DEFAULT_VISUAL_STIMULUS_DURATION) for f in copied_files
            ]

            isis = [round(DEFAULT_ISI + random.uniform(*ISI_JITTER_RANGE), 3) for _ in range(len(copied_files))]

            onsets = []
            current_time = 0.0
            for isi, dur in zip(isis, stimulus_durations):
                onsets.append(current_time)
                current_time += dur + isi
            
            total_duration = current_time
            
            # Add instruction duration at the start of the task
            onsets = [t + INSTRUCTION_DURATION_S for t in onsets]
            total_duration += INSTRUCTION_DURATION_S


            design_matrix, design_names = build_design_matrix(
                onsets=onsets,
                total_duration=total_duration,
                TR=TR,
                add_drift_terms=ADD_DRIFT_TERMS,
                drift_poly_degree=DRIFT_POLY_DEGREE,
                standardize=STANDARDIZE_DESIGN,
            )
            
            design_matrix_out_path = task_output_dir / "design_matrix.npy"
            stim_onsets_out_path = task_output_dir / "stim_onsets.npy"
            
            np.save(design_matrix_out_path, design_matrix)
            np.save(stim_onsets_out_path, np.array(onsets))


            # =========================
            # Metadata (clean + rich)
            # =========================
            metadata = {
                "task_id": task_id,
                "variant_id": variant_id,
                "type": task_type,
                "instructions": task_instructions,
                "instruction_duration": INSTRUCTION_DURATION_S,
                "sequence": [f.stem for f in copied_files],
                "sequence_length": len(copied_files),
                "stimulus_files": [str(f) for f in copied_files],
                "stimulus_source": str(stim_dir),
                "stimulus_durations": stimulus_durations,
                "isis": isis,
                "total_duration": total_duration,
                "target_indices": target_indices,
                "dimension_values": value_map,
                "dimension_labels": label_map,
                "hrf_convolved_design": str(design_matrix_out_path),
                "design_matrix_columns": design_names,
                "stim_onsets": str(stim_onsets_out_path),
                "n_repeats": N_AUDIO_REPEATS

            }

            with open(task_output_dir / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)

            task_index_entries.append({
                "variant_id": variant_id,
                "task_id": task_id,
                "path": str(task_output_dir),
                "dimension_values": value_map
            })

            task_space_summary["tasks"].append({
                "task_id": task_id,
                "variant_id": variant_id,
                "dimension_values": value_map
            })

        generation_info = {
        "tasks": task_index_entries,
        "total_tasks": len(task_index_entries),
        "generation_timestamp": datetime.now().isoformat()
    }
    
    with open(OUTPUT_ROOT / "task_index.json", "w") as f:
        json.dump(generation_info, f, indent=2)
    
    with open(OUTPUT_ROOT / "task_space_summary.json", "w") as f:
        json.dump(task_space_summary, f, indent=2)
    
    print(f"✅ Task space generation complete. Total tasks: {len(task_index_entries)}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    generate_task_space()
