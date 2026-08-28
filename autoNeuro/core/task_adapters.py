"""Task-source adapters.

TaskSourceAdapter protocol: materialise(spec) -> VariantBundle (stimulus files, metadata, design).
Implemented:
  - BIDSEventsTaskSource: parse events.tsv (onset/duration/trial_type) into variants.
  - BatteryMaterialiser: compile a task battery table (name/type/stimuli/durations) into a task
    space + variants, building HRF design matrices with the existing spm_hrf machinery .
  - CognitiveAtlasEmbedding: task -> concept incidence matrix over the Cognitive Atlas ontology,
    reduced to components, for EmbeddedTaskSpace . Offline fallback bundle included so the
    capability works without network; no empirical claims about the ontology.
"""
import json
import os
import numpy as np
from scipy.stats import gamma

# --- HRF / design matrix machinery (mirrors tasks/generate_task_space.py) ---


def spm_hrf(tr=1.0, oversampling=16, time_length=32.0):
    dt = tr / oversampling
    t = np.arange(0, time_length, dt)
    p1 = gamma.pdf(t, 6)
    p2 = gamma.pdf(t, 16) / 6
    h = p1 - p2
    h /= np.max(h)
    return h


def build_design_matrix(onsets, total_duration, tr=1.0, drift_poly_degree=2):
    n = int(np.ceil(total_duration / tr))
    stim = np.zeros(n)
    for o in onsets:
        idx = int(round(o / tr))
        if idx < n:
            stim[idx] = 1.0
    h = spm_hrf(tr)
    task = np.convolve(stim, h)[:n]
    task = (task - task.mean()) / (task.std(ddof=1) or 1.0)
    t = np.linspace(-1, 1, n)
    cols = [task]
    for d in range(drift_poly_degree + 1):
        cols.append(t ** d)
    X = np.column_stack(cols)
    return X


class VariantBundle:
    """Materialised task variant: stimulus files + metadata + design matrix."""

    def __init__(self, task_id, variant_id, stimulus_files, stimulus_durations, isis,
                 instructions, total_duration, dimension_values, task_type="visual"):
        self.task_id = task_id
        self.variant_id = variant_id
        self.stimulus_files = list(stimulus_files)
        self.stimulus_durations = list(stimulus_durations)
        self.isis = list(isis)
        self.instructions = instructions
        self.total_duration = float(total_duration)
        self.dimension_values = dict(dimension_values)
        self.task_type = task_type
        onsets = []
        t0 = 0.0
        for dur, isi in zip(self.stimulus_durations, self.isis):
            onsets.append(t0 + 4.0)  # instruction offset
            t0 += dur + isi
        self.design_matrix = build_design_matrix(onsets, self.total_duration)

    def metadata(self):
        return {
            "task_id": self.task_id,
            "variant_id": self.variant_id,
            "type": self.task_type,
            "instructions": self.instructions,
            "instructions_duration": 4.0,
            "stimulus_files": [os.path.basename(f) for f in self.stimulus_files],
            "stimulus_durations": self.stimulus_durations,
            "isis": self.isis,
            "total_duration": self.total_duration,
            "dimension_values": self.dimension_values,
            "design_matrix_columns": ["task_hrf", "poly0", "poly1", "poly2"],
        }


class BIDSEventsTaskSource:
    """Parse a BIDS events.tsv into a VariantBundle (materialised tier)."""

    def __init__(self, events_path, stimulus_dir=None, instruction="Complete the task."):
        self.events_path = events_path
        self.stimulus_dir = stimulus_dir
        self.instruction = instruction

    def materialise(self, spec=None):
        events = []
        with open(self.events_path) as f:
            header = f.readline().strip().split("	")
            for line in f:
                parts = line.strip().split("	")
                if len(parts) >= 3:
                    events.append((float(parts[0]), float(parts[1]), parts[2]))
        total = max((o + d for o, d, _ in events), default=1.0) + 4.0
        files = [os.path.join(self.stimulus_dir, f"{t}.png") for _, _, t in events]             if self.stimulus_dir else [f"{t}.png" for _, _, t in events]
        return VariantBundle(
            task_id="bids_events", variant_id="bids_events_v1",
            stimulus_files=files, stimulus_durations=[d for _, d, _ in events],
            isis=[1.0] * len(events), instructions=self.instruction,
            total_duration=total, dimension_values={"task": events[0][2] if events else "rest"})


class BatteryMaterialiser:
    """Compile a task battery table (list of dicts: name, type, stimuli, durations, coords) into
    a task space + variant bundles . spec = {"tasks": [...], "dimension_labels": [...]}."""

    def __init__(self, output_dir=None):
        self.output_dir = output_dir

    def materialise(self, spec):
        tasks = spec["tasks"]
        bundles = []
        for t in tasks:
            files = t["stimulus_files"]
            durs = t.get("stimulus_durations", [12.0] * len(files))
            isis = t.get("isis", [1.0] * len(files))
            total = sum(d + i for d, i in zip(durs, isis)) + 4.0
            bundles.append(VariantBundle(
                task_id=t["task_id"], variant_id=f"{t['task_id']}_variant_1",
                stimulus_files=files, stimulus_durations=durs, isis=isis,
                instructions=t.get("instructions", "Complete the task."),
                total_duration=total, dimension_values=t.get("dimension_values", {})))
        # task space summary
        dims = spec.get("dimension_labels", {})
        summary = {"dimensions": list(dims), "dimension_labels": dims,
                   "tasks": [{"task_id": b.task_id, "variant_id": b.variant_id,
                              "dimension_values": b.dimension_values} for b in bundles]}
        return {"bundles": bundles, "task_space_summary": summary,
                "task_index": [{"task_id": b.task_id, "variant_id": b.variant_id} for b in bundles]}


# --- Cognitive Atlas embedding  with offline fallback ---

_COGNITIVE_ATLAS_FALLBACK = {
    "n_back": ["working_memory", "attention", "task_switching"],
    "stroop": ["conflict_monitoring", "attention", "response_inhibition"],
    "go_nogo": ["response_inhibition", "attention"],
    "flanker": ["conflict_monitoring", "attention"],
    "finger_tapping": ["motor_execution", "motor_planning"],
    "visual_checkerboard": ["visual_perception", "attention"],
    "mental_rotation": ["spatial_cognition", "mental_imagery"],
    "reading": ["reading", "language_comprehension"],
}


class CognitiveAtlasEmbedding:
    """task -> concept incidence over the Cognitive Atlas ontology, reduced to components.
    fetch() hits the live API (https://cognitiveatlas.org/api/v-alpha/task?id=...) with an offline
    fallback bundle; embedding() returns an EmbeddedTaskSpace. Capability only - no empirical
    claims about the ontology."""

    CONCEPTS = sorted({c for v in _COGNITIVE_ATLAS_FALLBACK.values() for c in v})

    def __init__(self, n_components=2, method="pca", seed=0):
        self.n_components = n_components
        self.method = method
        self.seed = seed

    def fetch(self, task_ids, use_network=True):
        """Return task -> concepts (list). Tries the live API per task; falls back to the bundle."""
        import urllib.request
        out = {}
        for tid in task_ids:
            concepts = _COGNITIVE_ATLAS_FALLBACK.get(tid, [])
            if use_network:
                try:
                    url = f"https://cognitiveatlas.org/api/v-alpha/task?id={tid}"
                    with urllib.request.urlopen(url, timeout=5) as r:
                        data = json.load(r)
                    concepts = [c.get("name") for t in data.get("data", [])
                                for c in t.get("concepts", [])] or concepts
                except Exception:
                    pass
            out[tid] = concepts
        return out

    def incidence(self, task_ids, use_network=True):
        concepts = self.fetch(task_ids, use_network=use_network)
        rows = []
        for tid in task_ids:
            row = [1.0 if c in concepts.get(tid, []) else 0.0 for c in self.CONCEPTS]
            rows.append(row)
        return np.array(rows)

    def embedding(self, task_ids, use_network=False):
        from ..core.task_space import EmbeddedTaskSpace
        inc = self.incidence(task_ids, use_network=use_network)
        if inc.shape[0] < 2:
            raise ValueError("need >= 2 tasks")
        return EmbeddedTaskSpace(inc, n_components=self.n_components, method=self.method, seed=self.seed)
