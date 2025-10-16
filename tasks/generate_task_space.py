#!/usr/bin/env python3
"""
==============================================================
Task Space Generator
==============================================================

Generates:
 - Per-task folders containing metadata.json, design_matrix.npy, and stimulus files
 - task_index.json listing all generated variants
 - task_space.json describing the overall parameter space

Usage:
    python generate_task_space.py
"""

import itertools
import json
import shutil
from pathlib import Path
from datetime import datetime
import random
import numpy as np
from scipy.stats import gamma

# ============================================================
# USER CONFIGURATION SECTION
# ============================================================

# Root folders
STIMULUS_ROOT = Path("tasks/stimuli")   # Where original stimuli are stored
OUTPUT_ROOT   = Path("tasks/generated") # Where generated task folders go

# Parameter space (fully generalisable — add/remove dimensions freely)
PARAMETER_SPACE = {
    "modality_weight":      [0.3, 0.7],      # visual vs auditory
    "emotional_intensity":  [0.1, 0.9],      # neutral vs emotional
    "cognitive_load":       [0.1, 0.5, 0.8]  # target detection, 1-back, 2-back
}

# Mapping from dimension values to folder/label names
STIMULUS_MAPPING = {
    "modality_weight": {
        PARAMETER_SPACE["modality_weight"][0]: "visual",
        PARAMETER_SPACE["modality_weight"][1]: "auditory"
    },
    "emotional_intensity": {
        PARAMETER_SPACE["emotional_intensity"][0]: "neutral",
        PARAMETER_SPACE["emotional_intensity"][1]: "emotional"
    },
    "cognitive_load": {
        PARAMETER_SPACE["cognitive_load"][0]: "target_detection",
        PARAMETER_SPACE["cognitive_load"][1]: "1-back",
        PARAMETER_SPACE["cognitive_load"][2]: "2-back",
    }
}

# How many stimuli per block (base, before injected repeats)
N_STIMULUS_PER_BLOCK = 10

# How many *variants* to generate per parameter combo
N_VARIANTS_PER_TASK_COMBO = 4

# Proportion of target events (injections) relative to base stimuli count
TARGET_RATIO = 0.2  # e.g., 20% of stimuli are target events

# Default per-stimulus timing settings
DEFAULT_STIMULUS_DURATION = 2.0
DEFAULT_ISI = 1.0
ISI_JITTER_RANGE = (-0.3, 0.3)
TR = 1.0  # seconds per volume for design matrix

# Optional: set a seed for reproducibility (comment out to keep fully random)
# random.seed(42)
# np.random.seed(42)

# ============================================================
# HRF FUNCTION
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

# ============================================================
# GENERATOR IMPLEMENTATION
# ============================================================

def generate_task_space():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    dimension_names = list(PARAMETER_SPACE.keys())
    dimension_ids   = [f"dimension_{i+1}" for i in range(len(dimension_names))]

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
        
        # Resolve stimulus folder based on dimension mappings
        modality_folder = STIMULUS_MAPPING["modality_weight"][value_map["dimension_1"]]
        emotion_folder  = STIMULUS_MAPPING["emotional_intensity"][value_map["dimension_2"]]
        cog_task_type   = STIMULUS_MAPPING["cognitive_load"][value_map["dimension_3"]]

        # Nice, folder-safe label for cognitive task type
        COG_FOLDER_LABEL = {
            "target_detection": "target",
            "1-back": "1back",
            "2-back": "2back",
        }[cog_task_type]

        stim_dir = STIMULUS_ROOT / modality_folder / emotion_folder
        if not stim_dir.exists():
            raise FileNotFoundError(f"Stimulus folder not found: {stim_dir}")

        all_stimulus_files = sorted(stim_dir.glob("*"))
        if not all_stimulus_files:
            raise ValueError(f"No stimulus files found in: {stim_dir}")

        # Generate multiple variants for this combo
        for variant_idx in range(1, N_VARIANTS_PER_TASK_COMBO + 1):
            # Define task/folder names
            task_id    = f"{modality_folder}_{emotion_folder}_{COG_FOLDER_LABEL}"
            variant_id = f"{task_id}_variant_{variant_idx}"
            task_output_dir = OUTPUT_ROOT / variant_id
            task_output_dir.mkdir(parents=True, exist_ok=True)

            # Randomly sample base stimuli (without replacement)
            base_count = min(N_STIMULUS_PER_BLOCK, len(all_stimulus_files))
            stimulus_files = random.sample(all_stimulus_files, base_count)

            # Generate sequence based on cognitive load type
            if cog_task_type == "target_detection":
                sequence, target_indices = generate_target_detection_sequence(stimulus_files, TARGET_RATIO)
            elif cog_task_type == "1-back":
                sequence, target_indices = generate_one_back_sequence(stimulus_files, TARGET_RATIO)
            elif cog_task_type == "2-back":
                sequence, target_indices = generate_two_back_sequence(stimulus_files, TARGET_RATIO)
            else:
                raise ValueError(f"Unknown cognitive task type: {cog_task_type}")

            # Copy files in generated order
            copied_files = []
            for i, stim_file in enumerate(sequence, start=1):
                dest = task_output_dir / f"{variant_id}_stimulus_{i:03d}{stim_file.suffix}"
                shutil.copy(stim_file, dest)
                copied_files.append(dest)

            # Stimulus timings
            stimulus_durations = [DEFAULT_STIMULUS_DURATION] * len(copied_files)
            isis = [
                round(DEFAULT_ISI + random.uniform(*ISI_JITTER_RANGE), 3)
                for _ in range(len(copied_files))
            ]

            # Compute onset times
            onsets = []
            current_time = 0.0
            for isi, dur in zip(isis, stimulus_durations):
                onsets.append(current_time)
                current_time += dur + isi
            total_duration = current_time

            # Build pre-convolved design matrix
            n_timepoints = int(total_duration / TR) + 10  # pad a little
            stim_vector = np.zeros(n_timepoints)
            for onset in onsets:
                idx = int(onset / TR)
                if idx < len(stim_vector):
                    stim_vector[idx] = 1.0

            hrf = spm_hrf(TR)
            convolved = np.convolve(stim_vector, hrf)[:len(stim_vector)]

            np.save(task_output_dir / "design_matrix.npy", convolved)
            np.save(task_output_dir / "stim_onsets.npy", np.array(onsets))

            # Build metadata
            metadata = {
                "task_id": task_id,
                "variant_id": variant_id,
                "dimension_values": value_map,         # machine-facing
                "dimension_labels": label_map,         # human-readable mapping
                "stimulus_source": str(stim_dir),
                "stimulus_files": [str(f) for f in copied_files],
                "sequence": [f.stem for f in copied_files],
                "stimulus_durations": stimulus_durations,
                "isis": isis,
                "total_duration": total_duration,
                "target_indices": target_indices,
                "task_type": cog_task_type,
                "hrf_convolved_design": "design_matrix.npy",
                "stim_onsets": "stim_onsets.npy"
            }

            # Save metadata.json
            with open(task_output_dir / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)

            # Add to task index
            task_index_entries.append({
                "variant_id": variant_id,
                "task_id": task_id,
                "path": str(task_output_dir),
                "dimension_values": value_map
            })

            # Add to task space summary
            task_space_summary["tasks"].append({
                "task_id": task_id,
                "variant_id": variant_id,
                "dimension_values": value_map
            })

    # ============================================================
    # SAVE MASTER FILES
    # ============================================================

    task_index = {
        "tasks": task_index_entries,
        "total_tasks": len(task_index_entries),
        "generation_timestamp": datetime.now().isoformat()
    }
    with open(OUTPUT_ROOT / "generated" / "task_index.json", "w") as f:
        json.dump(task_index, f, indent=2)

    with open(OUTPUT_ROOT / "task_space.json", "w") as f:
        json.dump(task_space_summary, f, indent=2)

    print(f"✅ Generated {len(task_index_entries)} tasks into {OUTPUT_ROOT}")


# --------------------------------------
# Task sequence generation functions
# --------------------------------------

def generate_target_detection_sequence(stimuli, target_ratio):
    """
    Target detection: press when the same stimulus as the FIRST appears again.
    Inserts proportional number of target events.
    """
    target = stimuli[0]
    sequence = stimuli.copy()
    num_targets = max(1, int(len(stimuli) * target_ratio))

    inserted_positions = []
    for _ in range(num_targets):
        pos = random.randint(1, len(sequence))  # not at 0
        sequence.insert(pos, target)
        inserted_positions.append(pos)

    # All positions where the target occurs excluding the very first (0)
    targets = [i for i, s in enumerate(sequence) if s == target and i != 0]
    return sequence, targets


def generate_one_back_sequence(stimuli, target_ratio):
    """
    1-back: press when the same stimulus repeats immediately after itself.
    Inserts a proportional number of immediate repeats at random positions.
    """
    base = stimuli.copy()
    random.shuffle(base)
    num_targets = max(1, int(len(stimuli) * target_ratio))
    # Choose base indices (>=1) where we'll insert repeats of the previous element
    positions = sorted(random.sample(range(1, len(base)), k=min(num_targets, max(1, len(base)-1))))

    seq = []
    target_indices = []
    for i, item in enumerate(base):
        if i in positions and len(seq) >= 1:
            # Insert repeat of previous element -> 1-back target at this position
            seq.append(seq[-1])
            target_indices.append(len(seq) - 1)
        seq.append(item)

    return seq, target_indices


def generate_two_back_sequence(stimuli, target_ratio):
    """
    2-back: press when the same stimulus appears as two before.
    Inserts a proportional number of 2-back matches at random positions.
    """
    base = stimuli.copy()
    random.shuffle(base)
    num_targets = max(1, int(len(stimuli) * target_ratio))
    # Choose base indices (>=2) where we'll insert a duplicate of the element two back
    if len(base) < 2:
        return base, []

    positions = sorted(random.sample(range(2, len(base)), k=min(num_targets, max(1, len(base)-2))))

    seq = [base[0], base[1]]
    target_indices = []
    for i in range(2, len(base)):
        if i in positions and len(seq) >= 2:
            # Insert a duplicate of the element two back -> 2-back target at this position
            seq.append(seq[-2])
            target_indices.append(len(seq) - 1)
        seq.append(base[i])

    return seq, target_indices


if __name__ == "__main__":
    generate_task_space()
