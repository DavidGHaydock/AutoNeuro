"""Button presses: scored per block (hits, false alarms, d', RT, tap rate)."""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Onset:
    block: int
    index: int
    target: bool
    window: float
    t: float
    task_id: str | None = None
    kind: str = "targets"
    expected_rate: float | None = None


@dataclass
class Press:
    block: int | None
    t: float
    source: str = "button"


def _z(p: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(p))


def _empty(kind: str, n_stimuli: int, n_presses: int) -> dict:
    return {"kind": kind, "n_stimuli": n_stimuli, "n_targets": 0, "hits": None, "misses": None, "false_alarms": None,
            "correct_rejections": None, "hit_rate": None, "false_alarm_rate": None, "accuracy": None, "d_prime": None,
            "mean_rt": None, "n_presses": n_presses, "presses_outside_windows": 0, "rate": None, "expected_rate": None,
            "rate_error": None, "unexpected_presses": None, "trials": []}


def score_block(onsets: list[Onset], presses: list[Press]) -> dict:
    onsets = sorted(onsets, key=lambda o: o.t)
    kind = onsets[0].kind if onsets else "targets"
    if kind == "passive":
        s = _empty("passive", len(onsets), len(presses)); s["unexpected_presses"] = len(presses)
        return s
    if kind == "rate":
        inside = [p for p in presses if any(o.t <= p.t < o.t + o.window for o in onsets)]
        seconds = sum(o.window for o in onsets)
        s = _empty("rate", len(onsets), len(presses))
        s["rate"] = len(inside) / seconds if seconds > 0 else None
        s["expected_rate"] = onsets[0].expected_rate
        if s["rate"] is not None and s["expected_rate"]:
            s["rate_error"] = s["rate"] - s["expected_rate"]
        s["presses_outside_windows"] = len(presses) - len(inside)
        return s
    used = set()
    trials = []
    for o in onsets:
        hits = [k for k, p in enumerate(presses) if k not in used and o.t <= p.t < o.t + o.window]
        rt = None
        if hits:
            used.add(hits[0]); rt = presses[hits[0]].t - o.t
            for k in hits[1:]:
                used.add(k)
        outcome = ("hit" if rt is not None else "miss") if o.target else ("false_alarm" if rt is not None else "correct_rejection")
        trials.append({"index": o.index, "target": o.target, "outcome": outcome, "rt": rt})
    n_t = sum(1 for t in trials if t["target"]); n_n = len(trials) - n_t
    hits = sum(1 for t in trials if t["outcome"] == "hit"); fa = sum(1 for t in trials if t["outcome"] == "false_alarm")
    cr = n_n - fa
    rts = [t["rt"] for t in trials if t["outcome"] == "hit"]
    dprime = _z((hits + 0.5) / (n_t + 1)) - _z((fa + 0.5) / (n_n + 1)) if trials else None
    return {"kind": "targets", "rate": None, "expected_rate": None, "rate_error": None, "unexpected_presses": None,
            "n_stimuli": len(trials), "n_targets": n_t, "hits": hits, "misses": n_t - hits, "false_alarms": fa,
            "correct_rejections": cr, "hit_rate": hits / n_t if n_t else None, "false_alarm_rate": fa / n_n if n_n else None,
            "accuracy": (hits + cr) / len(trials) if trials else None, "d_prime": dprime,
            "mean_rt": float(np.mean(rts)) if rts else None, "n_presses": len(presses),
            "presses_outside_windows": len(presses) - len(used), "trials": trials}


class ResponseLog:
    """Collects onsets and presses as they arrive and keeps the per-block scores on disk."""

    def __init__(self, folder: str | None = None):
        self.folder = folder
        self.onsets: list[Onset] = []
        self.presses: list[Press] = []

    def handle(self, msg: dict) -> bool:
        """Take a presentation status message; True when it was a response event."""
        st = msg.get("status")
        if st == "stimulus_onset" and msg.get("block_id") is not None:
            self.onsets.append(Onset(int(msg["block_id"]), int(msg.get("index") or 0), bool(msg.get("target")),
                                     float(msg.get("window") or 0.0), float(msg["timestamp"]), msg.get("task_id"),
                                     msg.get("kind") or "targets", msg.get("expected_rate")))
        elif st == "button_pressed":
            self.presses.append(Press(None if msg.get("block_id") is None else int(msg["block_id"]), float(msg["timestamp"]),
                                      msg.get("source", "button")))
        else:
            return False
        self.save()
        return True

    def blocks(self) -> dict[int, dict]:
        out = {}
        for b in sorted({o.block for o in self.onsets}):
            ons = [o for o in self.onsets if o.block == b]
            prs = [p for p in self.presses if p.block == b]
            s = score_block(ons, prs)
            s["task_id"] = next((o.task_id for o in ons if o.task_id), None)
            out[b] = s
        return out

    def per_block(self, n_blocks: int, measure: str) -> np.ndarray:
        """One behavioural value per task block 1..n_blocks (the metric input)."""
        bl = self.blocks()
        vals = np.full(n_blocks, np.nan)
        for b in range(1, n_blocks + 1):
            s = bl.get(b)
            if not s or not s["n_stimuli"]:
                continue
            if measure in ("rate", "rate_match"):
                if s["kind"] != "rate" or s["rate"] is None:
                    continue
                if measure == "rate":
                    vals[b - 1] = s["rate"]
                elif s["rate_error"] is not None:
                    vals[b - 1] = -abs(s["rate_error"])
                continue
            if s["kind"] != "targets":
                continue
            if measure == "accuracy":
                vals[b - 1] = s["accuracy"]
            elif measure == "hit_rate":
                vals[b - 1] = s["hit_rate"] if s["hit_rate"] is not None else np.nan
            elif measure == "d_prime":
                vals[b - 1] = s["d_prime"]
            elif measure == "speed":
                win = max((o.window for o in self.onsets if o.block == b), default=2.0)
                vals[b - 1] = -(s["mean_rt"] if s["mean_rt"] is not None else win)
            else:
                raise ValueError(f"unknown behaviour measure {measure!r}")
        return vals

    def save(self) -> None:
        if not self.folder:
            return
        try:
            with open(os.path.join(self.folder, "responses.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["event", "block", "index", "target", "window_s", "time_s", "source", "task_id"])
                t0 = min([o.t for o in self.onsets] + [p.t for p in self.presses], default=0.0)
                for o in self.onsets:
                    w.writerow(["onset", o.block, o.index, int(o.target), f"{o.window:.3f}", f"{o.t - t0:.4f}", "", o.task_id or ""])
                for p in self.presses:
                    w.writerow(["press", "" if p.block is None else p.block, "", "", "", f"{p.t - t0:.4f}", p.source, ""])
            with open(os.path.join(self.folder, "responses_blocks.json"), "w") as f:
                json.dump({str(b): {k: v for k, v in s.items() if k != "trials"} | {"trials": s["trials"]}
                           for b, s in self.blocks().items()}, f)
        except OSError:
            pass


@dataclass
class SimulatedParticipant:
    """Presses for the simulated scanner."""
    hit_rate: float = 0.9
    false_alarm_rate: float = 0.05
    rt_mean: float = 0.55
    rt_sd: float = 0.12
    rate_scale: float = 1.0
    tap_rate: float = 2.0
    stray_press_rate: float = 0.0
    by_task: dict = field(default_factory=dict)
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    @classmethod
    def from_config(cls, d: dict | None) -> "SimulatedParticipant | None":
        if not d:
            return None
        keys = ("hit_rate", "false_alarm_rate", "rt_mean", "rt_sd", "rate_scale", "tap_rate", "stray_press_rate", "by_task", "seed")
        return cls(**{k: v for k, v in d.items() if k in keys})

    def respond(self, onset_msg: dict) -> list[dict]:
        """button_pressed messages for this onset (possibly none)."""
        p = dict(hit_rate=self.hit_rate, false_alarm_rate=self.false_alarm_rate, rt_mean=self.rt_mean, rt_sd=self.rt_sd,
                 rate_scale=self.rate_scale, tap_rate=self.tap_rate, stray_press_rate=self.stray_press_rate)
        p.update((self.by_task or {}).get(onset_msg.get("task_id"), {}) or {})
        t0, window, block = float(onset_msg["timestamp"]), float(onset_msg.get("window") or 2.0), onset_msg.get("block_id")
        press = lambda t: {"status": "button_pressed", "block_id": block, "timestamp": t, "source": "simulated"}
        kind = onset_msg.get("kind") or "targets"
        if kind == "rate":
            rate = float(onset_msg.get("expected_rate") or p["tap_rate"]) * float(p["rate_scale"])
            if rate <= 0:
                return []
            out, t = [], t0 + float(self.rng.uniform(0.2, 0.6))
            while t < t0 + window:
                out.append(press(t)); t += float(max(0.08, self.rng.normal(1.0 / rate, 0.15 / rate)))
            return out
        if kind == "passive":
            return [press(t0 + float(self.rng.uniform(0, window)))] if self.rng.random() < p["stray_press_rate"] else []
        prob = p["hit_rate"] if onset_msg.get("target") else p["false_alarm_rate"]
        if self.rng.random() >= prob:
            return []
        rt = float(np.clip(self.rng.normal(p["rt_mean"], p["rt_sd"]), 0.15, max(0.16, window - 0.01)))
        return [press(t0 + rt)]
