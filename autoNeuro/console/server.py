"""Local web console: edit spaces and run configs, start a run, watch the results folder."""
from __future__ import annotations

import inspect
import json
import os
import pickle
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "autoNeuro"))
sys.path.insert(0, str(REPO))  # research.benchmark resolves as a namespace package

from agent.agent import make_agent, AGENTS, available_agents  # noqa: E402
from core.config import RunConfig  # noqa: E402
from core.experiment import DiscreteSpace, TaskLibrary, make_task  # noqa: E402
from processing.metrics import make_metric, METRICS, available_metrics  # noqa: E402

PYTHON = sys.executable
_BLOCK_RE = re.compile(r"block(\d+)\.json$")


class Console:
    def __init__(self, repo: Path = REPO, results_root: Path | None = None):
        self.repo = Path(repo)
        # All repo paths are absolute (self.repo-derived); pinning the cwd to the
        # repo keeps cwd-relative globals (core.config's defaults, task-relative
        # paths) consistent no matter where the console process was started.
        os.chdir(self.repo)
        self.repo = Path.cwd()  # the repo, absolute, whatever form it was given in
        self.tasks_dir = self.repo / "tasks"
        self.spaces_dir = self.repo / "spaces"
        self.configs_dir = self.repo / "configs"
        self.results_root = Path(results_root) if results_root else self.repo / "results"
        self.proc: subprocess.Popen | None = None
        self.proc_config: str | None = None
        self.proc_started: float | None = None
        # the run log always lives in the repo's own (ignored) results dir, never in a
        # custom --results-root like research/recorded_runs
        self.log_path = self.repo / "results" / "console_run.log"
        # the run lock (one live run at a time) lives there too
        self.lock_path = self.repo / "results" / ".console.lock"
        # per-folder decision-map cache (G9): live polls must not re-parse decisions
        self._decision_cache: dict = {}

    def tasks(self) -> list[dict]:
        lib = TaskLibrary(self.tasks_dir)
        out = []
        for tid in lib.task_ids:
            m = lib.variants[tid][0]
            tl = m.timeline()
            out.append({"id": tid, "type": m.type, "n_stimuli": len(m.stimuli), "block_s": tl.total_duration,
                        "responses": m.asks_for_responses, "n_targets": sum(1 for s in m.stimuli if s.target),
                        "response_kind": m.response_kind, "expected_rate": m.expected_rate,
                        "stimulus": m.stimuli[0].file, "duration": m.stimuli[0].duration, "isi": m.stimuli[0].isi,
                        "instructions": m.instructions, "instructions_duration": m.instructions_duration,
                        "folder": str(m.folder.relative_to(self.repo)), "variants": len(lib.variants[tid])})
        return out

    def _set_files(self, kind: str) -> dict[str, Path]:
        out = {}
        if self.tasks_dir.is_dir():
            for d in sorted(p for p in self.tasks_dir.iterdir() if p.is_dir()):
                for f in sorted((d / kind).glob("*.yaml")) if (d / kind).is_dir() else []:
                    out[f"{d.name}/{f.name}"] = f
        return out

    def space_path(self, name: str) -> Path:
        if "/" in name:
            sets = self._set_files("spaces")
            if name not in sets:
                raise FileNotFoundError(name)
            return sets[name]
        return self.spaces_dir / name

    def space_names(self) -> list[str]:
        return sorted(p.name for p in self.spaces_dir.glob("*.yaml")) + list(self._set_files("spaces"))

    def space(self, name: str) -> dict:
        path = self.space_path(name)
        with open(path) as f:
            d = yaml.safe_load(f)
        DiscreteSpace.from_file(path)
        rel = Path("..") / path.relative_to(self.repo) if path.is_relative_to(self.repo) else path
        return {"name": name, "path": str(rel), "dimensions": list(d["dimensions"]),
                "tasks": [{"task": t["task"], "at": [float(x) for x in t["at"]]} for t in d["tasks"]]}

    def save_space(self, name: str, dimensions: list[str], tasks: list[dict]) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.yaml", name):
            raise ValueError("space name must be a .yaml file name")
        if not dimensions:
            raise ValueError("at least one axis")
        d = {"dimensions": list(dimensions),
             "tasks": [{"task": t["task"], "at": [float(x) for x in t["at"]]} for t in tasks]}
        DiscreteSpace.from_dict({"dimensions": d["dimensions"],
                                 "tasks": [{"task_id": t["task"], "dimension_values": dict(zip(d["dimensions"], t["at"]))} for t in d["tasks"]]})
        known = {t["id"] for t in self.tasks()}
        missing = [t["task"] for t in d["tasks"] if t["task"] not in known]
        if missing:
            raise ValueError(f"not in tasks/: {missing}")
        self.spaces_dir.mkdir(exist_ok=True)
        with open(self.spaces_dir / name, "w") as f:
            yaml.safe_dump(d, f, sort_keys=False)
        return name

    def agents(self) -> dict:
        out = {}
        for n in available_agents():
            cls = AGENTS[n]
            params = []
            for k, v in inspect.signature(cls.__init__).parameters.items():
                if k in ("self", "params", "kernel_settings"):
                    continue
                params.append({"name": k, "default": None if v.default is inspect._empty else v.default,
                               "choices": list(cls.param_choices.get(k, ())) or None})
            if n == "gp":
                params.append({"name": "len_scale_bounds", "default": "fixed", "choices": ["fixed", "auto"]})
            out[n] = {"summary": cls.summary, "params": params}
        return out

    def metrics(self) -> dict:
        out = {}
        for n in available_metrics():
            params = []
            for pname, par in inspect.signature(METRICS[n].__init__).parameters.items():
                if pname == "self" or par.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                params.append({"name": pname, "default": None if par.default is inspect.Parameter.empty else par.default,
                               "choices": list(getattr(METRICS[n], "param_choices", {}).get(pname, ())) or None})
            standalone = not any(p["name"] == "parts" for p in params)
            lo, hi = getattr(METRICS[n], "requires_regions", (1, None))
            info = {"summary": METRICS[n].summary, "params": params, "standalone": standalone,
                    "requires_regions": {"min": lo, "max": hi}, "accepts_voxels": bool(getattr(METRICS[n], "accepts_voxels", False))}
            out[n] = info
        return out

    _mask_cache: dict = {}

    def masks(self) -> list[dict]:
        import nibabel as nib
        from core.config import region_names_for
        folder = self.repo / "Data" / "mask"
        out = [{"file": "none", "kind": "voxels", "regions": None, "n_labels": None, "n_voxels": None}]
        for p in sorted(folder.glob("*.nii*")) if folder.is_dir() else []:
            key = (str(p), p.stat().st_mtime)
            if key not in self._mask_cache:
                try:
                    data = np.asanyarray(nib.load(str(p)).dataobj)
                    labels = np.unique(data[data > 0])
                    self._mask_cache[key] = (int(len(labels)), int((data > 0).sum()))
                except Exception:
                    self._mask_cache[key] = (None, None)
            n_labels, n_vox = self._mask_cache[key]
            names = region_names_for(p)
            kind = "parcellation" if (n_labels or 0) > 1 else "voxels" if n_labels == 1 else "unknown"
            out.append({"file": p.name, "kind": kind, "regions": names if kind == "parcellation" else None,
                        "n_labels": n_labels if kind == "parcellation" else None, "n_voxels": n_vox})
        return out

    def mask_info(self, mask: str | None) -> dict | None:
        if mask is None:
            from core.config import config as c
            mask = c.mask_file or "none"
        return next((m for m in self.masks() if m["file"] == mask), None)

    def mask_regions(self, mask: str | None) -> int | None:
        """How many regions a parcellation provides; None for voxel-wise or unknown masks."""
        m = self.mask_info(mask)
        return m["n_labels"] if m else None

    def check_metric_against_mask(self, metric_name: str, mask: str | None) -> None:
        """Refuse a metric the mask cannot feed."""
        cls = METRICS[metric_name]
        lo, hi = getattr(cls, "requires_regions", (1, None))
        m = self.mask_info(mask)
        if m is None or m["kind"] == "unknown":
            return
        name = m["file"]
        if m["kind"] == "voxels":
            if not getattr(cls, "accepts_voxels", False):
                raise ValueError(f"{metric_name} works on named regions; mask {name} is voxel-wise (no regions). "
                                 f"Choose a parcellation, or a metric that works on voxels (dysco_entropy)")
            return
        n = m["n_labels"]
        if n is not None and (n < lo or (hi is not None and n > hi)):
            need = f"{lo}" if hi == lo else f"at least {lo}" if hi is None else f"{lo} to {hi}"
            raise ValueError(f"{metric_name} needs {need} regions; mask {name} provides {n}")

    def references(self) -> list[str]:
        folder = self.repo / "Data" / "standardImage"
        return sorted(p.name for p in folder.glob("*.nii*")) if folder.is_dir() else []

    def config_names(self) -> list[str]:
        return sorted(p.name for p in self.configs_dir.glob("*.yaml")) + list(self._set_files("configs"))

    def config(self, name: str) -> dict:
        if "/" in name:
            sets = self._set_files("configs")
            if name not in sets:
                raise FileNotFoundError(name)
            path = sets[name]
        else:
            path = self.configs_dir / name
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        if "/" in name and cfg.get("space"):
            target = (path.parent / cfg["space"]).resolve()
            cfg["space"] = os.path.relpath(target, self.configs_dir.resolve())
        return cfg

    def save_config(self, name: str, cfg: dict) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.yaml", name):
            raise ValueError("config name must be a .yaml file name")
        rc = RunConfig.from_dict(json.loads(json.dumps(cfg)), source=self.configs_dir / name)
        make_agent(rc.agent.name, **rc.agent.params)
        make_metric(rc.metric.name, **rc.metric.params)
        mask = (rc.modality or {}).get("mask")
        self.check_metric_against_mask(rc.metric.name, mask)
        for part in (rc.metric.params or {}).get("parts") or []:
            self.check_metric_against_mask(part["name"], mask)
        # burn-in tasks must exist in the referenced space: fail at Save, not at run time
        burn_in = list((rc.run or {}).get("burn_in") or [])
        if burn_in:
            spath = rc.space_path()
            if not spath.exists():
                raise ValueError(f"space {rc.space} cannot be read; burn-in tasks cannot be validated")
            sp = yaml.safe_load(open(spath)) or {}
            known = {str(t.get("task")) for t in (sp.get("tasks") or [])}
            missing = [t for t in burn_in if t not in known]
            if missing:
                raise ValueError(f"burn-in tasks not in the space {rc.space}: {missing}")
        self.configs_dir.mkdir(exist_ok=True)
        with open(self.configs_dir / name, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        return name

    def results_folders(self) -> list[str]:
        if not self.results_root.exists():
            return []
        dirs = [p for p in self.results_root.glob("results_*") if p.is_dir()]
        dirs += [p for p in self.results_root.glob("*/results_*") if p.is_dir()]  # recorded-run layout: <date>/results_*
        return [str(p.relative_to(self.results_root)) for p in
                sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)]

    def results(self, folder: str) -> dict:
        root = self.results_root / folder
        if not root.is_dir():
            raise FileNotFoundError(folder)

        def pk(name):
            p = root / f"{name}_data.pkl"
            if not p.exists():
                return None
            try:
                with open(p, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return None

        coords = pk("visited_coords"); metrics = pk("visited_metrics")
        task_names = pk("task_names") or []; block_ids = pk("block_ids") or []
        seq, last = [], None
        for t, b in zip(task_names, block_ids):
            if b > 0 and b != last:
                seq.append(t); last = b
        try:
            dkey = (str(root), root.stat().st_mtime)
        except OSError:
            dkey = None
        cached = None if dkey is None else self._decision_cache.get(dkey)
        if cached is not None:
            decisions, normalised = cached
        else:
            decisions = {}
            for f in (root / "agent_decision_debug").glob("agent_decision_block*.json"):
                m = _BLOCK_RE.search(f.name)
                if m:
                    try:
                        with open(f) as fh:
                            decisions[int(m.group(1))] = json.load(fh)
                    except Exception:
                        pass
            agent_params = None
            if (root / "run_config.yaml").exists():
                try:
                    _rc = yaml.safe_load(open(root / "run_config.yaml")) or {}
                    agent_params = (_rc.get("agent") or {}).get("params")
                except Exception:
                    agent_params = None
            normalised = {}
            for B, d in decisions.items():
                try:
                    n = normalise_decision(int(B), d)
                    n["health"] = decision_health(n, agent_params)
                    normalised[int(B)] = n
                except Exception:
                    pass
            if dkey is not None:
                self._decision_cache[dkey] = (decisions, normalised)
                if len(self._decision_cache) > 64:
                    self._decision_cache.pop(next(iter(self._decision_cache)))
        latest = normalised.get(max(normalised)) if normalised else None
        timing, init = [], None
        log = root / "logs" / "Acquisition.log"
        if log.exists():
            for line in open(log, errors="ignore"):
                m = re.search(r"Preprocessing volume (\d+) took ([\d.]+)s", line)
                if m:
                    timing.append([int(m.group(1)), float(m.group(2))])
                m = re.search(r"Initial preprocessing of volume \d+ took ([\d.]+)s", line)
                if m:
                    init = float(m.group(1))
        run_cfg = None
        if (root / "run_config.yaml").exists():
            try:
                rc = yaml.safe_load(open(root / "run_config.yaml")) or {}
                run = rc.get("run") or {}
                run_cfg = {"total_task_blocks": run.get("total_task_blocks"), "burn_in": run.get("burn_in") or [],
                           "motion_threshold_mm": run.get("motion_threshold_mm"), "motion_action": run.get("motion_action"),
                           "warm_start": run.get("warm_start_folder"), "block_regressor": run.get("block_regressor", "standardised"),
                           "overrides": {k: run.get(k) for k in ("stimulus_duration", "isi", "instructions_duration") if run.get(k) is not None},
                           "mask": (rc.get("modality") or {}).get("mask"),
                           "tr": (rc.get("modality") or {}).get("tr_in_seconds"), "n_dummy_seconds": (rc.get("modality") or {}).get("n_dummy_seconds"),
                           "agent": rc.get("agent"), "metric": rc.get("metric"), "space": rc.get("space")}
            except Exception:
                run_cfg = None
        motion = []
        mp = pk("motion_parameters"); vids = pk("vol_ids") or []
        if mp is not None and len(mp):
            try:
                from processing.motion import framewise_displacement
                fd = framewise_displacement(mp)
                motion = [[int(v) if v is not None else i, float(f)] for i, (v, f) in enumerate(zip(vids if len(vids) == len(fd) else range(len(fd)), fd))]
            except Exception:
                motion = []
        responses = None
        if (root / "responses_blocks.json").exists():
            try:
                responses = {int(k): {kk: vv for kk, vv in v.items() if kk != "trials"} for k, v in json.load(open(root / "responses_blocks.json")).items()}
            except Exception:
                responses = None
        motion_blocks = None
        if (root / "motion_blocks.json").exists():
            try:
                motion_blocks = json.load(open(root / "motion_blocks.json"))
            except Exception:
                motion_blocks = None
        metric_list = [float(x) for x in np.asarray(metrics, float).reshape(-1)] if metrics is not None else []
        by_task = {}
        for t, v in zip(seq, metric_list):
            by_task.setdefault(t, []).append(v)
        by_task = {t: {"n": len(v), "mean": float(np.mean(v))} for t, v in by_task.items()}
        for t in seq[len(metric_list):]:
            by_task.setdefault(t, {"n": 0, "mean": None})
        space = self.space_of_run(root)
        m = re.search(r"results_(\d{8})_(\d{6})", folder)
        started = time.mktime(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")) if m else None
        return {"folder": folder, "n_volumes": len(task_names), "sequence": seq, "run_config": run_cfg,
                "motion": motion, "motion_blocks": motion_blocks, "by_task": by_task, "space": space, "responses": responses,
                "started": started, "block_seconds": self.block_seconds(run_cfg, space),
                "metrics": metric_list,
                "coords": [list(map(float, c)) for c in coords] if coords is not None else [],
                "n_decisions": len(decisions), "latest": latest, "decisions": normalised, "timing": timing, "init_seconds": init,
                "running": self.running() and self.proc_started is not None and (root.stat().st_mtime >= self.proc_started - 5)}

    # ---------------------------------------------------------------- replay player
    def replay_runs(self) -> list[dict]:
        """The recorded runs the replay player can drive (independent of results_root)."""
        from research.benchmark import RecordedRun, list_recorded_runs
        root = self.repo / "research" / "recorded_runs"
        if not root.is_dir():
            return []
        out = []
        for p in sorted(list_recorded_runs(root)):
            try:
                run = RecordedRun(p)
                out.append({"folder": str(p.relative_to(self.repo)), "name": p.name,
                            "n_blocks": run.n_blocks_with_metric, "tasks": len(run.space)})
            except Exception:
                continue
        return out

    def replay(self, run: str | None, agent: dict, burn_in: list | None, blocks: int | None, seed: int,
               env: dict | None = None) -> dict:
        """One full replay episode through the benchmark engine (identical decisions),
        with the agent's state captured after every agent-driven block.

        env selects the environment: {"kind": "recorded", "run": <folder>} (default;
        `run` alone also works), {"kind": "synthetic", "curve": peaked|ramp|flat,
        "noise_sd", "spread"} on the paper's space, or {"kind": "synthetic",
        "surface": "user", "space": <spaces file>, "values": {task: value}} /
        {"peak": {"task": ..., "height": ...}} on a user-designed experiment space.
        """
        from research.benchmark import (PAPER_BURN_IN, PAPER_SPACE, RECORDED_NOISE_SD, RECORDED_SPREAD,
                                        Replay, RecordedRun, Synthetic, build_agent, simulate_session,
                                        synthetic_curves)
        env = dict(env or {})
        kind = env.get("kind") or "recorded"
        space_name, space_path = "paper_space.json", "research/recorded_runs/paper_space.json"
        if kind == "synthetic" and env.get("surface") == "user":
            space_file = str(env["space"])
            space = DiscreteSpace.from_file(self.repo / space_file)
            space_name, space_path = Path(space_file).name, space_file
            noise_sd = float(env.get("noise_sd") or RECORDED_NOISE_SD)
            if "peak" in env:
                p = env["peak"]
                means = np.zeros(len(space))
                if p.get("task") not in space.task_ids:
                    raise ValueError(f"peak task {p.get('task')!r} not in the space")
                means[space.index_of(p["task"])] = float(p.get("height") or 3.0)
            else:
                values = dict(env.get("values") or {})
                unknown = [t for t in values if t not in space.task_ids]
                if unknown:
                    raise ValueError(f"values name tasks not in the space: {unknown}")
                means = np.array([float(values.get(t, 0.0)) for t in space.task_ids])
            source = Synthetic(space, means, noise_sd, "user")
        elif kind == "synthetic":
            curve = str(env.get("curve") or "peaked")
            noise_sd = float(env.get("noise_sd") or RECORDED_NOISE_SD)
            spread = float(env.get("spread") or RECORDED_SPREAD)
            space_file = env.get("space")
            if space_file:
                # a user-chosen experiment space: the same three curves, generalized
                space = DiscreteSpace.from_file(self.repo / space_file)
                space_name, space_path = Path(space_file).name, space_file
                x = np.asarray(space.coordinates)[:, 0]
                if curve == "peaked":
                    peak_at = float(env.get("peak_at", x[min(3, len(x) - 1)]))
                    width = max(space.nearest_neighbour_distance(), 1e-6)
                    bump = np.exp(-0.5 * ((x - peak_at) / width) ** 2)
                    means = (bump - bump.min()) / (bump.max() - bump.min()) * spread
                elif curve == "ramp":
                    means = (x - x.min()) / (x.max() - x.min()) * spread if x.max() > x.min() else np.zeros_like(x)
                else:
                    means = np.zeros_like(x)
                source = Synthetic(space, means, noise_sd, curve)
            else:
                space = DiscreteSpace.from_summary(PAPER_SPACE)
                source = next((s for s in synthetic_curves(space, noise_sd, spread) if s.name == curve), None)
                if source is None:
                    raise ValueError(f"unknown synthetic curve {curve!r} (peaked, ramp, flat)")
        else:
            run_dir = (self.repo / (env.get("run") or run)).resolve()
            if not run_dir.is_dir():
                raise FileNotFoundError(env.get("run") or run)
            rec = RecordedRun(run_dir)
            source = Replay(rec)
            space = DiscreteSpace.from_summary(PAPER_SPACE)
        agent_name = str(agent.get("name") or "gp")
        params = dict(agent.get("params") or {})
        burn = list(burn_in or [])
        if not burn:
            burn = PAPER_BURN_IN if kind == "recorded" else space.task_ids[:min(5, len(space))]
        known = set(space.task_ids)
        missing = [t for t in burn if t not in known]
        if missing:
            raise ValueError(f"burn-in tasks not in the space: {missing}")
        n_default = rec.n_blocks_with_metric if kind == "recorded" else int(env.get("blocks") or 50)
        n = min(int(blocks or n_default), len(space) * 6 if kind != "recorded" else rec.n_blocks_with_metric)
        ag = build_agent(agent_name, **params)
        df = simulate_session(ag, source, space, n, burn, int(seed), label=agent_name, capture_state=True)
        blocks_out = []
        for i, row in df.iterrows():
            task_id = space.task_ids[int(row["arm"])]
            st = row["state"]
            norm = None
            if st is not None:
                norm = normalise_decision(int(row["block"]) + 1,
                                          {"agent_state": st, "optimum": {"discrete_task_id": task_id}})
                norm["health"] = decision_health(norm, params)
            blocks_out.append({"block": int(row["block"]) + 1, "task": task_id,
                               "value": float(row["reward"]),
                               "kind": "burn-in" if st is None else "agent",
                               "decision_ms": None if st is None else float(row["decision_seconds"]) * 1000.0,
                               "state": norm})
        return {"run": env.get("run") or run, "env": {"kind": kind,
                                                      "curve": env.get("curve") if kind == "synthetic" else None,
                                                      "surface": env.get("surface") if kind == "synthetic" else None,
                                                      "space": env.get("space") if kind == "synthetic" else None},
                "agent": {"name": agent_name, "params": params}, "seed": int(seed),
                "n_blocks": n, "burn_in": burn,
                "space": {"name": space_name, "path": space_path,
                          "dimensions": list(space.dimensions),
                          "tasks": [{"task": t, "at": [float(c) for c in coord]}
                                    for t, coord in zip(space.task_ids, space.coordinates)]},
                "blocks": blocks_out}

    def space_of_run(self, root: Path) -> dict | None:
        name = None
        try:
            if (root / "run_config.yaml").exists():
                rc = yaml.safe_load(open(root / "run_config.yaml")) or {}
                sp = str(rc.get("space") or "")
                target = (self.configs_dir / sp).resolve() if sp else None
                for cand, path in [(n, self.space_path(n)) for n in self.space_names()]:
                    if target is not None and path.resolve() == target:
                        name = cand; break
                name = name or (Path(sp).name or None)
        except Exception:
            name = None
        for cand in ([name] if name else []) + [Path(self._default_space()).name]:
            try:
                return self.space(cand)
            except Exception:
                continue
        return None

    def _default_space(self) -> str:
        from core.config import config as c
        return c.space_file

    def block_seconds(self, run_cfg: dict | None, space: dict | None) -> float | None:
        """Seconds per task block for a run: the longest task in the space, so the
        estimate is an honest upper bound rather than the first task's number."""
        try:
            lib = TaskLibrary(self.tasks_dir)
            tids = [t.get("task") for t in (space or {}).get("tasks", []) if t.get("task")]
            tids = tids or lib.task_ids[:1]
            run = (run_cfg or {}).get("overrides") or {}
            durations = []
            for tid in tids:
                m = lib.variants[tid][0]
                sd = run.get("stimulus_duration") or m.stimuli[0].duration
                isi = run.get("isi") if run.get("isi") is not None else m.stimuli[0].isi
                ins = run.get("instructions_duration") if run.get("instructions_duration") is not None else m.instructions_duration
                durations.append(float(ins + len(m.stimuli) * (sd + isi)))
            return max(durations) if durations else None
        except Exception:
            return None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    # ------------------------------------------------------- run lock (one live run at a time)
    def _lock_held_by_live_process(self) -> bool:
        """Is the lock file present and owned by a process that is still alive?"""
        if not self.lock_path.exists():
            return False
        try:
            pid = int(self.lock_path.read_text().strip())
        except (ValueError, OSError):
            return False  # corrupt lock -> treat as stale
        if pid == os.getpid():
            return True
        try:
            os.kill(pid, 0)  # signal 0: existence check only
            return True
        except ProcessLookupError:
            return False  # stale: the owning process is gone
        except PermissionError:
            return True   # alive but owned elsewhere; be conservative

    def _acquire_run_lock(self) -> None:
        self.lock_path.parent.mkdir(exist_ok=True)
        if self._lock_held_by_live_process():
            holder = self.lock_path.read_text().strip()
            raise RuntimeError(f"another run is in progress (pid {holder} holds {self.lock_path}); "
                               "stop it first or remove the lock if it is stale")
        self.lock_path.write_text(str(os.getpid()))

    def _release_run_lock(self) -> None:
        try:
            if self.lock_path.exists() and self.lock_path.read_text().strip() == str(os.getpid()):
                self.lock_path.unlink()
        except OSError:
            pass

    def start(self, config_name: str) -> dict:
        if self.running():
            raise RuntimeError("a run is already in progress")
        self._acquire_run_lock()
        cfg_path = self.configs_dir / config_name
        if not cfg_path.exists():
            self._release_run_lock()
            raise FileNotFoundError(config_name)
        self.results_root.mkdir(exist_ok=True)
        log = open(self.log_path, "w")
        self.proc = subprocess.Popen([PYTHON, "run_experiment.py", "--config", str(cfg_path.relative_to(self.repo))],
                                     cwd=self.repo, stdout=log, stderr=subprocess.STDOUT)
        self.proc_config, self.proc_started, self._log_kept = config_name, time.time(), False
        return self.run_state()

    def stop(self) -> dict:
        if self.running():
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._release_run_lock()
        return self.run_state()

    _RESULTS_RE = re.compile(r"RESULTS_FOLDER:\s*(\S+)")

    def run_folder(self) -> str | None:
        """The results folder of the current or last run.

        Read from the marker line the run prints (RESULTS_FOLDER: ...); fall
        back to the newest-folder heuristic for runs started outside this console."""
        name = self._results_folder_from_log()
        if name:
            return name
        if self.proc_started is None:
            return None
        for name in self.results_folders():
            if (self.results_root / name).stat().st_mtime >= self.proc_started - 5:
                return name
        return None

    def _results_folder_from_log(self) -> str | None:
        if not self.log_path.exists():
            return None
        try:
            size = self.log_path.stat().st_size
            with open(self.log_path, "rb") as f:
                if size > self.TAIL_BYTES:
                    f.seek(size - self.TAIL_BYTES)
                data = f.read().decode(errors="ignore")
        except OSError:
            return None
        hits = self._RESULTS_RE.findall(data)
        if not hits:
            return None
        folder = Path(hits[-1]).name
        if (self.results_root / folder).is_dir():
            return folder
        return None

    def run_state(self) -> dict:
        rc = None if self.proc is None else self.proc.poll()
        state = "RUNNING" if self.running() else "IDLE" if self.proc is None else "DONE" if rc == 0 else "STOPPED" if rc == -15 else "FAILED"
        folder = self.run_folder()
        if state in ("DONE", "STOPPED", "FAILED"):
            self._release_run_lock()
            if folder and not getattr(self, "_log_kept", True):
                self.save_log()
        return {"state": state, "config": self.proc_config, "started": self.proc_started, "folder": folder,
                "returncode": rc}

    def log_text(self) -> str:
        if not self.log_path.exists():
            return ""
        size = self.log_path.stat().st_size
        with open(self.log_path, "rb") as f:
            if size > self.TEXT_BYTES:
                f.seek(size - self.TEXT_BYTES)
                return f"[log is {size // 1024 // 1024} MB; the last {self.TEXT_BYTES // 1024 // 1024} MB follow]\n" + f.read().decode(errors="ignore")
            return f.read().decode(errors="ignore")

    def save_log(self) -> str:
        """Copy the console log into the run's results folder as console.log."""
        if not self.log_path.exists():
            raise FileNotFoundError("no run log yet")
        folder = self.run_folder()
        dest = (self.results_root / folder / "console.log") if folder else (self.results_root / f"console_{time.strftime('%Y%m%d_%H%M%S')}.log")
        dest.write_text(self.log_text())
        self._log_kept = True
        return str(dest.relative_to(self.repo)) if dest.is_relative_to(self.repo) else str(dest)

    TAIL_BYTES = 512 * 1024
    TEXT_BYTES = 50 * 1024 * 1024

    def log_tail(self, n: int = 60) -> list[str]:
        if not self.log_path.exists():
            return []
        size = self.log_path.stat().st_size
        with open(self.log_path, "rb") as f:
            if size > self.TAIL_BYTES:
                f.seek(size - self.TAIL_BYTES)
            data = f.read().decode(errors="ignore")
        lines = data.splitlines()[1:] if size > self.TAIL_BYTES else data.splitlines()
        return [l for l in lines if "warnings.warn" not in l and "ConvergenceWarning" not in l and not l.startswith("DEBUG:")][-n:]

    def state(self) -> dict:
        from core.config import config as c
        return {"tasks": self.tasks(), "spaces": self.space_names(), "agents": self.agents(), "metrics": self.metrics(), "masks": self.masks(), "references": self.references(),
                "configs": self.config_names(), "results": self.results_folders(), "run": self.run_state(),
                "defaults": {"tr": c.tr_in_seconds, "dummy_s": c.n_dummy_seconds, "blocks": c.total_task_blocks,
                             "source": c.acquisition_source, "offline_data_dir": c.offline_data_dir,
                             "mask": c.mask_file, "reference_image": c.reference_image, "voxel_size_mm": c.voxel_size_mm,
                             "port": c.port_number, "image_dimensions": list(c.image_dimensions),
                             "simulated_effects": {k: list(v) for k, v in c.simulated_effects.items()},
                             "screen": c.screen_number, "space_file": c.space_file}}

    def add_task(self, d: dict) -> str:
        files = [Path(p) for p in d.get("files", [])]
        if not files:
            raise ValueError("no stimulus files")
        for p in files:
            if not p.exists():
                raise FileNotFoundError(str(p))
        folder = make_task(self.tasks_dir, d["id"], files, d.get("type") or None,
                           d.get("duration", 12.0), d.get("isi", 1.0), d.get("instructions", ""),
                           d.get("instructions_duration", 4.0), d.get("sequence", "none"), 0, None)
        return str(folder.relative_to(self.repo))

    def open_folder(self, rel: str) -> None:
        target = (self.repo / rel).resolve()
        if self.repo.resolve() not in target.parents and target != self.repo.resolve():
            raise ValueError("outside the repository")
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        elif sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", str(target)])
        else:
            subprocess.Popen(["explorer", str(target)])


def make_handler(console: Console):
    static = HERE / "static"
    types = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8"}

    class H(BaseHTTPRequestHandler):
        server_version = "AutoNeuroConsole/0.1"

        def log_message(self, fmt, *args):
            pass

        def _json(self, code: int, payload) -> None:
            body = json.dumps(payload, default=_jsonable).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, name: str) -> None:
            p = static / name
            if not p.is_file():
                self.send_error(404); return
            data = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", types.get(p.suffix, "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    return self._file("index.html")
                if u.path.startswith("/static/"):
                    return self._file(u.path[len("/static/"):])
                if u.path == "/api/state":
                    return self._json(200, console.state())
                if u.path == "/api/space":
                    return self._json(200, console.space(q["name"]))
                if u.path == "/api/config":
                    return self._json(200, console.config(q["name"]))
                if u.path == "/api/results":
                    return self._json(200, console.results(q["folder"]))
                if u.path == "/api/replay/runs":
                    return self._json(200, console.replay_runs())
                if u.path == "/api/run":
                    return self._json(200, {**console.run_state(), "log": console.log_tail(int(q.get("n", 60)))})
                if u.path == "/api/run/log":
                    return self._json(200, {"text": console.log_text()})
                self.send_error(404)
            except KeyError as e:
                self._json(400, {"error": f"missing parameter {e}"})
            except (FileNotFoundError, ValueError, RuntimeError) as e:
                self._json(400, {"error": str(e)})

        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            try:
                if u.path == "/api/space":
                    return self._json(200, {"saved": console.save_space(body["name"], body["dimensions"], body["tasks"])})
                if u.path == "/api/config":
                    return self._json(200, {"saved": console.save_config(body["name"], body["config"])})
                if u.path == "/api/run/start":
                    return self._json(200, console.start(body["config"]))
                if u.path == "/api/run/stop":
                    return self._json(200, console.stop())
                if u.path == "/api/run/log/save":
                    return self._json(200, {"saved": console.save_log()})
                if u.path == "/api/replay":
                    return self._json(200, console.replay(body.get("run"), body.get("agent") or {},
                                                          body.get("burn_in"), body.get("blocks"),
                                                          body.get("seed", 0), body.get("env")))
                if u.path == "/api/task":
                    return self._json(200, {"folder": console.add_task(body)})
                if u.path == "/api/open":
                    console.open_folder(body.get("path", ".")); return self._json(200, {"ok": True})
                self.send_error(404)
            except KeyError as e:
                self._json(400, {"error": f"missing field {e}"})
            except (FileNotFoundError, ValueError, RuntimeError, FileExistsError) as e:
                self._json(400, {"error": str(e)})

    return H


def _clean(xs):
    """A list of floats with NaN/inf as None, or None."""
    if xs is None:
        return None
    out = []
    for x in np.asarray(xs, dtype=float).reshape(-1):
        out.append(None if not np.isfinite(x) else float(x))
    return out


def decision_health(norm: dict, params: dict | None = None) -> dict:
    """Degeneracy flags for one decision record — the paper's posterior checks, live.

    Surfaces (never suppresses) the fits the paper diagnosed post-hoc: the length
    scale sitting on its configured bounds, the white-noise term at/near its
    maximal value (Supp Fig 2's regime), a collapsed posterior sigma, and a flat
    posterior mean. Purely observational: computed in the console from the
    decision record, zero pipeline cost.
    """
    flags, level = [], "ok"
    ls = norm.get("length_scale")
    bounds = None
    if params:
        b = params.get("len_scale_bounds")
        if isinstance(b, (list, tuple)) and len(b) == 2:
            bounds = (float(b[0]), float(b[1]))
    if ls is not None and bounds:
        lo, hi = bounds
        eps = 0.01 * (hi - lo)
        if ls <= lo + eps or ls >= hi - eps:
            flags.append(f"length scale {ls:.3f} at its bounds {bounds}")
    noise = norm.get("noise_level")
    if noise is not None and noise >= 0.8:
        flags.append(f"noise level {noise:.2f} dominant (the paper's maximal-noise regime)")
    sigma = [s for s in (norm.get("sigma") or []) if s is not None]
    if len(sigma) >= 2 and float(np.mean(sigma)) < 0.05:
        flags.append("posterior sigma collapsed (overconfident fit)")
    mu = [m for m in (norm.get("mu") or []) if m is not None]
    if len(mu) >= 2 and max(mu) - min(mu) < 1e-6:
        flags.append("posterior mean flat across the space")
    if len(flags) >= 2:
        level = "degenerate"
    elif flags:
        level = "watch"
    return {"level": level, "flags": flags}


def normalise_decision(block: int, d: dict) -> dict:
    """One shape for every agent's decision record."""
    st = d.get("agent_state", {}) or {}
    preds = d.get("predictions", {}) or {}
    acq_block = d.get("acquisition", {}) or {}
    mu = preds.get("mu") or st.get("mu")
    sigma = preds.get("sigma") or st.get("sigma")
    kind = "gp" if mu is not None else "none"
    if mu is None and (st.get("post_mean") is not None or st.get("means") is not None):
        kind = "bandit"
        mu = st.get("post_mean") if st.get("post_mean") is not None else st.get("means")
        sigma = st.get("post_sd")
    acq = acq_block.get("values") if acq_block.get("values") is not None else st.get("acq")
    if acq is None and st.get("sample") is not None:
        acq = st.get("sample")
    return {"block": block, "kind": kind, "mu": _clean(mu), "sigma": _clean(sigma), "acq": _clean(acq),
            "counts": st.get("counts"), "sample": _clean(st.get("sample")),
            "acquisition": st.get("acquisition") or acq_block.get("name"), "reason": st.get("reason"),
            "noise_sd": st.get("noise_sd"), "length_scale": st.get("length_scale"), "noise_level": st.get("noise_level"),
            "next": (d.get("optimum", {}) or {}).get("discrete_task_id") or st.get("chosen_task_id")}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(str(type(o)))


def serve(port: int = 8765, open_browser: bool = True, console: Console | None = None) -> ThreadingHTTPServer:
    console = console or Console()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(console))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}/"
    print(f"AutoNeuro console: {url}")
    print(f"runs started from this console will use: {PYTHON}")
    if open_browser:
        webbrowser.open(url)
    return httpd


if __name__ == "__main__":
    port = 8765
    results_root = None
    for a in sys.argv[1:]:
        if a.startswith("--results-root="):
            results_root = Path(a.split("=", 1)[1])
        elif not a.startswith("--"):
            port = int(a)
    httpd = serve(port, console=Console(results_root=results_root))
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        httpd.shutdown()
