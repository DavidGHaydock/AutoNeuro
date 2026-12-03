"""Tasks (one folder each under tasks/), task spaces, and the task loader used in the scanner."""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class DiscreteSpace:
    def __init__(self, dimensions: Iterable[str], tasks: list[dict]):
        self.dimensions = list(dimensions)
        if not self.dimensions:
            raise ValueError("a space needs at least one dimension")
        self.tasks = list(tasks)
        if not self.tasks:
            raise ValueError("a space needs at least one task")
        self.task_ids = [t["task_id"] for t in self.tasks]
        self.coordinates = np.array(
            [[t["dimension_values"][d] for d in self.dimensions] for t in self.tasks], dtype=float
        )

    @classmethod
    def from_dict(cls, d: dict) -> "DiscreteSpace":
        if "dimensions" not in d or "tasks" not in d:
            raise ValueError("task space needs top-level keys 'dimensions' and 'tasks'")
        return cls(d["dimensions"], d["tasks"])

    @classmethod
    def from_summary(cls, path: str | Path) -> "DiscreteSpace":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_file(cls, path: str | Path) -> "DiscreteSpace":
        """A space file: YAML ({dimensions, tasks: [{task, at}]}) or the old JSON summary."""
        path = Path(path)
        if path.suffix == ".json":
            return cls.from_summary(path)
        with open(path) as f:
            d = yaml.safe_load(f)
        if not isinstance(d, dict) or "dimensions" not in d or "tasks" not in d:
            raise ValueError(f"{path}: a space file needs top-level 'dimensions' and 'tasks'")
        dims = list(d["dimensions"])
        tasks = []
        for entry in d["tasks"]:
            if "subspace" in entry:
                raise NotImplementedError("subspaces arrive with roadmap step 6")
            if "task" not in entry or "at" not in entry:
                raise ValueError(f"{path}: each task needs 'task' and 'at'; got {entry!r}")
            at = list(entry["at"])
            if len(at) != len(dims):
                raise ValueError(f"{path}: task {entry['task']!r} has {len(at)} coordinates for {len(dims)} dimensions")
            tasks.append({"task_id": str(entry["task"]), "dimension_values": dict(zip(dims, map(float, at)))})
        return cls(dims, tasks)

    def as_dict(self) -> dict:
        return {"dimensions": list(self.dimensions),
                "tasks": [{"task_id": t, "dimension_values": {d: float(v) for d, v in zip(self.dimensions, row)}}
                          for t, row in zip(self.task_ids, self.coordinates)]}

    def index_of(self, task_id: str) -> int:
        return self.task_ids.index(task_id)

    def task_at(self, coord, atol: float = 1e-9) -> str:
        """Task id sitting at a coordinate (exact up to atol). KeyError if none."""
        c = np.asarray(coord, dtype=float).reshape(-1)
        hits = np.where(np.all(np.abs(self.coordinates - c) <= atol, axis=1))[0]
        if len(hits) == 0:
            raise KeyError(f"no task at coordinate {c.tolist()}")
        return self.task_ids[int(hits[0])]

    def coordinate_of(self, task_id: str) -> np.ndarray:
        return self.coordinates[self.index_of(task_id)]

    def nearest_neighbour_distance(self) -> float:
        """Smallest distance between two distinct points; the natural GP length-scale floor."""
        if len(self) < 2:
            return float("nan")
        diffs = self.coordinates[:, None, :] - self.coordinates[None, :, :]
        d = np.sqrt((diffs ** 2).sum(-1))
        d[np.eye(len(self), dtype=bool)] = np.inf
        return float(d.min())

    def __len__(self) -> int:
        return len(self.tasks)

    def __repr__(self) -> str:
        return f"DiscreteSpace({len(self)} tasks over {self.dimensions})"


TASK_TYPES = ("visual", "auditory")


@dataclass
class Stimulus:
    file: str
    duration: float
    isi: float
    target: bool = False


@dataclass
class Timeline:
    onsets: list[float]
    durations: list[float]
    total_duration: float

    def n_samples(self, sample_period: float) -> int:
        return int(math.ceil(self.total_duration / sample_period))


@dataclass
class TaskManifest:
    task_id: str
    type: str
    stimuli: list[Stimulus]
    instructions: str
    instructions_duration: float
    folder: Path
    n_repeats: int = 1
    response: dict | None = None

    @property
    def response_kind(self) -> str:
        """What a press means in this task."""
        kind = (self.response or {}).get("kind")
        if kind:
            return kind
        if any(s.target for s in self.stimuli) or self.response is not None:
            return "targets"
        return "passive"

    @property
    def asks_for_responses(self) -> bool:
        return self.response_kind != "passive"

    @property
    def expected_rate(self) -> float | None:
        r = (self.response or {}).get("expected_rate")
        return None if r is None else float(r)

    def response_window(self, s: "Stimulus") -> float:
        """Seconds after a stimulus's onset in which a press counts for it."""
        w = (self.response or {}).get("window")
        if w:
            return float(w)
        return float(s.duration) if self.response_kind == "rate" else float(s.duration + s.isi)

    @classmethod
    def load(cls, folder) -> "TaskManifest":
        folder = Path(folder)
        path = folder / "manifest.yaml"
        if not path.exists():
            raise FileNotFoundError(f"no manifest.yaml in {folder}")
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        for key in ("task_id", "type", "stimuli"):
            if key not in d:
                raise ValueError(f"{path}: manifest needs '{key}'")
        if d["type"] not in TASK_TYPES:
            raise ValueError(f"{path}: type must be one of {TASK_TYPES}, not {d['type']!r}")
        stimuli = [Stimulus(str(s["file"]), float(s["duration"]), float(s.get("isi", 0.0)), bool(s.get("target", False)))
                   for s in d["stimuli"]]
        response = d.get("response")
        if isinstance(response, str):
            response = {"kind": response}
        elif response is not None and not isinstance(response, dict):
            response = {}
        kind = (response or {}).get("kind")
        if kind not in (None, "targets", "rate", "passive"):
            raise ValueError(f"{path}: response kind must be targets, rate or passive, not {kind!r}")
        if kind == "passive":
            response = None
        if not stimuli:
            raise ValueError(f"{path}: at least one stimulus required")
        for s in stimuli:
            if not (folder / s.file).exists():
                raise FileNotFoundError(f"{path}: stimulus file missing: {folder / s.file}")
        return cls(
            task_id=str(d["task_id"]),
            type=d["type"],
            stimuli=stimuli,
            instructions=str(d.get("instructions", "") or ""),
            instructions_duration=float(d.get("instructions_duration", 0.0) or 0.0),
            folder=folder,
            n_repeats=int(d.get("n_repeats", 1)),
            response=response,
        )

    def timeline(self) -> Timeline:
        onsets, durations = [], []
        t = self.instructions_duration if self.instructions else 0.0
        for s in self.stimuli:
            onsets.append(t)
            durations.append(s.duration)
            t += s.duration + s.isi
        return Timeline(onsets=onsets, durations=durations, total_duration=t)


class TaskLibrary:
    def __init__(self, root):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"task library folder not found: {self.root}")
        self.variants: dict[str, list[TaskManifest]] = {}
        for folder in self._task_folders(self.root):
            m = TaskManifest.load(folder)
            self.variants.setdefault(m.task_id, []).append(m)
        self.task_ids = sorted(self.variants)

    @staticmethod
    def _task_folders(root: Path) -> list[Path]:
        out = []
        for p in sorted(root.iterdir()):
            if not p.is_dir() or p.name.startswith((".", "_")) or p.name.endswith(" 2"):
                continue
            if (p / "manifest.yaml").exists():
                out.append(p)
            else:
                out.extend(TaskLibrary._task_folders(p))
        return out

    def pick(self, task_id: str, rng: np.random.Generator | None = None) -> TaskManifest:
        if task_id not in self.variants:
            raise KeyError(f"no task '{task_id}' in {self.root}; have {self.task_ids}")
        options = self.variants[task_id]
        if len(options) == 1:
            return options[0]
        rng = rng if rng is not None else np.random.default_rng()
        return options[int(rng.integers(len(options)))]

    def __len__(self) -> int:
        return len(self.task_ids)


def presentation_plan(m: TaskManifest) -> list[dict]:
    """The event list the presentation process executes (same shape as the old task_loader built)."""
    plan: list[dict] = []
    if m.instructions:
        plan.append({"type": "instructions", "text": m.instructions, "duration": m.instructions_duration})
    for i, s in enumerate(m.stimuli):
        with open(m.folder / s.file, "rb") as f:
            data = f.read()
        resp = {"target": bool(s.target), "response_window": m.response_window(s), "task_id": m.task_id,
                "response_kind": m.response_kind, "expected_rate": m.expected_rate}
        if m.type == "visual":
            plan.append({"type": "stimulus", "stimulus_data": data, "stimulus_item": s.file, "index": i,
                         "total": len(m.stimuli), "stim_duration": s.duration, "isi_duration": s.isi, **resp})
        else:
            plan.append({"type": "playing_audio", "stimulus_data": data, "word": s.file, "index": i,
                         "total": len(m.stimuli), "stim_duration": s.duration, "isi_duration": s.isi,
                         "n_repeats": m.n_repeats, **resp})
    plan.append({"type": "done", "text": "Task completed!", "duration": 1.0})
    return plan


def target_detection(items: list, target_ratio: float, rng: np.random.Generator):
    """Press when the first item appears again."""
    target = items[0]
    seq = list(items)
    for _ in range(max(1, int(len(items) * target_ratio))):
        seq.insert(int(rng.integers(1, len(seq) + 1)), target)
    return seq, [i for i, s in enumerate(seq) if s == target and i != 0]


def one_back(items: list, target_ratio: float, rng: np.random.Generator):
    base = list(items)
    rng.shuffle(base)
    k = min(max(1, int(len(items) * target_ratio)), max(1, len(base) - 1))
    positions = set(rng.choice(np.arange(1, len(base)), size=k, replace=False).tolist())
    seq, targets = [], []
    for i, item in enumerate(base):
        if i in positions and seq:
            seq.append(seq[-1])
            targets.append(len(seq) - 1)
        seq.append(item)
    return seq, targets


def two_back(items: list, target_ratio: float, rng: np.random.Generator):
    base = list(items)
    rng.shuffle(base)
    if len(base) < 3:
        return base, []
    k = min(max(1, int(len(items) * target_ratio)), max(1, len(base) - 2))
    positions = set(rng.choice(np.arange(2, len(base)), size=k, replace=False).tolist())
    seq, targets = [base[0], base[1]], []
    for i in range(2, len(base)):
        if i in positions:
            seq.append(seq[-2])
            targets.append(len(seq) - 1)
        seq.append(base[i])
    return seq, targets


BUILDERS = {"target_detection": target_detection, "one_back": one_back, "two_back": two_back}


AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".m4a"}
IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif"}


def _audio_duration(path: Path) -> float:
    import soundfile as sf
    with sf.SoundFile(str(path)) as f:
        return len(f) / f.samplerate


def make_task(out_root, task_id, stimuli, type_=None, duration=12.0, isi=1.0, instructions="",
              instructions_duration=4.0, sequence="none", target_ratio=0.2, seed=0, variant=None) -> Path:
    """duration=None means the file length for audio and 12 s for images."""
    stimuli = [Path(s) for s in stimuli]
    if not stimuli:
        raise ValueError("at least one stimulus file")
    ext = stimuli[0].suffix.lower()
    type_ = type_ or ("auditory" if ext in AUDIO else "visual" if ext in IMAGE else None)
    if type_ is None:
        raise ValueError(f"cannot infer task type from {ext!r}; pass type_")
    rng = np.random.default_rng(seed)
    order, targets = (list(stimuli), []) if sequence == "none" else BUILDERS[sequence](list(stimuli), target_ratio, rng)
    targets = set(targets)
    folder = Path(out_root) / (task_id if variant is None else f"{task_id}_variant_{variant}")
    folder.mkdir(parents=True, exist_ok=False)
    entries = []
    for k, src in enumerate(order):
        dst = folder / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        if duration is None:
            dur = _audio_duration(src) if type_ == "auditory" else 12.0
        else:
            dur = float(duration)
        e = {"file": src.name, "duration": dur, "isi": float(isi)}
        if k in targets:
            e["target"] = True
        entries.append(e)
    manifest = {"task_id": task_id, "type": type_, "instructions": instructions,
                "instructions_duration": float(instructions_duration), "stimuli": entries}
    if sequence != "none":
        manifest["response"] = {"window": None}
    if type_ == "auditory":
        manifest["n_repeats"] = 1
    with open(folder / "manifest.yaml", "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    return folder


def _make_task_cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--stimuli", nargs="+", required=True)
    ap.add_argument("--out", default=str(REPO_ROOT / "tasks"))
    ap.add_argument("--type", choices=["visual", "auditory"])
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds per stimulus (default 12 for images, the file length for audio)")
    ap.add_argument("--isi", type=float, default=1.0)
    ap.add_argument("--instructions", default="")
    ap.add_argument("--instructions-duration", type=float, default=4.0)
    ap.add_argument("--sequence", choices=["none", *BUILDERS], default="none")
    ap.add_argument("--target-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", type=int, default=None)
    a = ap.parse_args(argv)
    folder = make_task(a.out, a.id, a.stimuli, a.type, a.duration, a.isi, a.instructions, a.instructions_duration,
                       a.sequence, a.target_ratio, a.seed, a.variant)
    print(f"wrote {folder}")


class TaskLoader:
    """Loads tasks for the scanner loop."""

    def __init__(self, logger, error_handler):
        from core.config import config
        self.config = config
        self.logger = logger
        self.error_handler = error_handler
        self.library = TaskLibrary(config.task_library_dir)
        self.rng = np.random.default_rng()
        self.logger.info(f"Task library {self.library.root}: {len(self.library)} tasks "
                         f"({sum(len(v) for v in self.library.variants.values())} variants)")

    def get_task(self, task_id: str) -> TaskManifest:
        m = self.library.pick(task_id, self.rng)
        self.logger.info(f"Loaded task {task_id} (variant folder {m.folder.name})")
        return self._apply_design_overrides(m)

    def _apply_design_overrides(self, m: TaskManifest) -> TaskManifest:
        """Run-config timing overrides (stimulus duration, gap, instructions) win over the manifest."""
        c = self.config
        if c.stimulus_duration is None and c.isi is None and c.instructions_duration is None:
            return m
        stimuli = [dataclasses.replace(s,
                                       duration=float(c.stimulus_duration) if c.stimulus_duration is not None else s.duration,
                                       isi=float(c.isi) if c.isi is not None else s.isi) for s in m.stimuli]
        return dataclasses.replace(m, stimuli=stimuli,
                                   instructions_duration=float(c.instructions_duration) if c.instructions_duration is not None else m.instructions_duration)

    def build_plan(self, m: TaskManifest):
        plan = presentation_plan(m)
        return plan, m.timeline().total_duration

    def block_regressor(self, m: TaskManifest) -> np.ndarray:
        from processing.processing import block_regressor
        return block_regressor(m.timeline(), self.config.tr_in_seconds,
                               standardize=getattr(self.config, "standardize_block_regressor", True))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "make-task":
        _make_task_cli(sys.argv[2:])
    else:
        print("usage: python autoNeuro/core/experiment.py make-task --id NAME --stimuli FILE... [--type visual|auditory] "
              "[--duration S] [--isi S] [--instructions TEXT] [--instructions-duration S] [--sequence none|target_detection|one_back|two_back]")
