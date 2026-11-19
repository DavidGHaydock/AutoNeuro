from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "example_2"
N_STIM, N_TARGETS = 12, 3
STIM_S, GAP_S, INSTR_S = 0.5, 1.5, 4.0
LETTERS = list("BCDFGHJKLMNPRST")
ZERO_BACK_LETTER = "X"
TONES = {"C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00, "A4": 440.00, "B4": 493.88, "C5": 523.25}
ZERO_BACK_TONE = ("A5", 880.0)
LOADS = (0, 1, 2, 3)
MODALITY_AT = {"letters": -1.0, "tones": 1.0}


def nback_sequence(items: list[str], n: int, rng, zero_back_target: str) -> tuple[list[str], list[int]]:
    """N_STIM items with exactly N_TARGETS targets and no accidental ones."""
    for _ in range(10000):
        pos = sorted(rng.choice(np.arange(max(n, 1), N_STIM), N_TARGETS, replace=False).tolist())
        seq: list[str] = []
        ok = True
        for i in range(N_STIM):
            if i in pos:
                seq.append(zero_back_target if n == 0 else seq[i - n])
            else:
                banned = {zero_back_target} if n == 0 else ({seq[i - n]} if i >= n else set())
                if i >= 1:
                    banned.add(seq[i - 1])
                choices = [x for x in items if x not in banned]
                seq.append(str(rng.choice(choices)))
        targets = [i for i in range(N_STIM) if (seq[i] == zero_back_target if n == 0 else i >= n and seq[i] == seq[i - n])]
        if targets == pos and ok:
            return seq, pos
    raise RuntimeError("could not build a sequence")


def letter_png(path: Path, letter: str) -> None:
    import matplotlib
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"), 260)
    img = Image.new("RGB", (800, 600), (40, 40, 40))
    d = ImageDraw.Draw(img)
    l, t, r, b = d.textbbox((0, 0), letter, font=font)
    d.text(((800 - (r - l)) / 2 - l, (600 - (b - t)) / 2 - t), letter, font=font, fill=(235, 235, 235))
    img.save(path)


def fixation_png(path: Path) -> None:
    img = Image.new("RGB", (800, 600), (40, 40, 40))
    d = ImageDraw.Draw(img)
    d.rectangle([390, 280, 410, 320], fill=(235, 235, 235)); d.rectangle([380, 290, 420, 310], fill=(235, 235, 235))
    img.save(path)


def tone_wav(path: Path, hz: float, seconds: float = STIM_S, sr: int = 44100) -> None:
    t = np.arange(int(seconds * sr)) / sr
    y = 0.4 * np.sin(2 * np.pi * hz * t)
    ramp = int(0.01 * sr)
    env = np.ones_like(y); env[:ramp] = np.linspace(0, 1, ramp); env[-ramp:] = np.linspace(1, 0, ramp)
    sf.write(str(path), (y * env).astype(np.float32), sr, subtype="PCM_16")


INSTRUCTIONS = {
    ("letters", 0): f"Press the button whenever you see the letter {ZERO_BACK_LETTER}.",
    ("letters", 1): "Press the button when the letter is the same as the one just before it.",
    ("letters", 2): "Press the button when the letter is the same as the one two before it.",
    ("letters", 3): "Press the button when the letter is the same as the one three before it.",
    ("tones", 0): "Keep your eyes on the cross. Press the button whenever you hear the highest tone.",
    ("tones", 1): "Keep your eyes on the cross. Press the button when the tone is the same as the one just before it.",
    ("tones", 2): "Keep your eyes on the cross. Press the button when the tone is the same as the one two before it.",
    ("tones", 3): "Keep your eyes on the cross. Press the button when the tone is the same as the one three before it.",
}


README = """# example_2: an n-back working-memory space

A second task space to demo AutoNeuro with: eight tasks on two axes.

| axis | values |
|---|---|
| load | 0-, 1-, 2- and 3-back |
| modality | letters on screen (−1) or tones through the headphones (+1) |

Each block is 4 s of instructions, then 12 stimuli of 0.5 s with a 1.5 s gap: 28 s in all. Three of the 12 are
targets, and the participant presses the response button for each. Every task has two variants (folders `_a`
and `_b`) with different sequences; one is picked at random each block.

## Install

Copy this whole folder into `tasks/`, so you have `tasks/example_2/`. Then, in the console:

1. **Tasks** page → Rescan. The space `example_2/nback.yaml` appears in the space menu.
2. **Run** page → load `example_2/nback_demo.yaml` → Start.

Nothing else needs copying: the console finds the space and the config inside the folder.

## What the demo config does

- Runs on the **simulated scanner** with a **simulated participant**, whose hit rate falls and reaction time
  rises with load. Tones are a little harder than letters.
- The metric is **behaviour, d′**: the participant's sensitivity in each block, from their presses.
- The agent is a GP with acquisition **ivr**, which maps the whole space rather than hunting for one task.
- It also logs the visual − motor contrast every block, as a logged metric, so you can compare brain and behaviour.

For a real participant, set `acquisition_source: online` and remove `simulated_participant`. Presses then come
from the button box, on the key set as `keypress_code`, which defaults to 6.

## What gets recorded

Each run's results folder gains:

- `responses.csv`: every stimulus onset and every press, with times.
- `responses_blocks.json`: per block, the hits, misses, false alarms, correct rejections, hit rate, false-alarm
  rate, accuracy, d′ and mean reaction time.

The Monitor shows the last block's hits, false alarms and reaction time.

## How a task folder works

`manifest.yaml` lists the stimuli in the order they are shown:

```yaml
task_id: nback_2_letters        # the name in spaces; folders sharing it are variants
type: visual                    # visual (png, jpg, gif) or auditory (wav, mp3, flac)
instructions: Press the button when the letter is the same as the one two before it.
instructions_duration: 4.0
response: {window: 2.0}         # this task asks for presses; a press within 2 s of a stimulus counts for it
stimuli:
  - {file: B.png, duration: 0.5, isi: 1.5}
  - {file: L.png, duration: 0.5, isi: 1.5}
  - {file: B.png, duration: 0.5, isi: 1.5, target: true}   # press for this one
```

A task without `response` and `target` is passive. That covers the original five tasks.

To make your own n-back from a folder of images:

```bash
.venv/bin/python autoNeuro/core/experiment.py make-task --id my_2back --stimuli pics/*.png --sequence two_back --duration 0.5 --isi 1.5
```

That writes the targets for you. `spaces/nback.yaml` places the tasks, and editing it, or the Tasks page,
moves them.

Rebuild this folder with `.venv/bin/python examples/build_example_2.py`.
"""


def build() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "spaces").mkdir(parents=True); (OUT / "configs").mkdir()
    space_tasks = []
    for mod in ("letters", "tones"):
        for n in LOADS:
            task_id = f"nback_{n}_{mod}"
            for v, seed in (("a", 100 * n + (0 if mod == "letters" else 50)), ("b", 100 * n + (0 if mod == "letters" else 50) + 1)):
                rng = np.random.default_rng(seed)
                folder = OUT / f"{task_id}_{v}"; folder.mkdir()
                if mod == "letters":
                    items, zero = LETTERS, ZERO_BACK_LETTER
                    seq, targets = nback_sequence(items, n, rng, zero)
                    for x in set(seq):
                        letter_png(folder / f"{x}.png", x)
                    files = [f"{x}.png" for x in seq]
                    kind = "visual"
                else:
                    items, zero = list(TONES), ZERO_BACK_TONE[0]
                    seq, targets = nback_sequence(items, n, rng, zero)
                    for x in set(seq):
                        tone_wav(folder / f"{x}.wav", ZERO_BACK_TONE[1] if x == ZERO_BACK_TONE[0] else TONES[x])
                    files = [f"{x}.wav" for x in seq]
                    kind = "auditory"
                stimuli = []
                for i, f in enumerate(files):
                    e = {"file": f, "duration": STIM_S, "isi": GAP_S}
                    if i in targets:
                        e["target"] = True
                    stimuli.append(e)
                manifest = {"task_id": task_id, "type": kind, "instructions": INSTRUCTIONS[(mod, n)],
                            "instructions_duration": INSTR_S, "response": {"window": STIM_S + GAP_S}, "stimuli": stimuli}
                if kind == "auditory":
                    manifest["n_repeats"] = 1
                with open(folder / "manifest.yaml", "w") as fh:
                    fh.write(f"# {n}-back, {mod}, variant {v}: {N_STIM} stimuli, targets at positions {[t + 1 for t in targets]}\n")
                    yaml.safe_dump(manifest, fh, sort_keys=False, allow_unicode=True)
            space_tasks.append({"task": task_id, "at": [float(n), MODALITY_AT[mod]]})
    with open(OUT / "spaces" / "nback.yaml", "w") as fh:
        fh.write("# example_2: n-back load (0-3) by modality (letters -1, tones +1)\n")
        yaml.safe_dump({"dimensions": ["load", "modality"], "tasks": space_tasks}, fh, sort_keys=False)
    effects = {}
    hits, fas, rts = {}, {}, {}
    for mod in ("letters", "tones"):
        for n in LOADS:
            tid = f"nback_{n}_{mod}"
            effects[tid] = [0.02 + 0.004 * n if mod == "letters" else 0.0, 0.008 + 0.002 * n]
            hits[tid] = {"hit_rate": round((0.97 - 0.11 * n) - (0.04 if mod == "tones" else 0.0), 2),
                         "false_alarm_rate": round(0.03 + 0.03 * n, 2), "rt_mean": round(0.45 + 0.09 * n, 2)}
    config = {
        "space": "../spaces/nback.yaml",
        "agent": {"name": "gp", "params": {"acquisition": "ivr", "len_scale_bounds": "auto"}},
        "metric": {"name": "behaviour", "params": {"measure": "d_prime"}},
        "run": {"total_task_blocks": 20, "burn_in": ["nback_0_letters", "nback_3_tones", "nback_3_letters", "nback_0_tones"],
                "block_regressor": "level", "logged_metrics": ["two_regions_glm_diff"]},
        "modality": {"name": "fmri", "acquisition_source": "simulated", "tr_in_seconds": 1, "n_dummy_seconds": 4,
                     "mask": "visual_motor_parcellation.nii.gz", "simulated_effects": effects,
                     "simulated_participant": {"hit_rate": 0.9, "false_alarm_rate": 0.05, "rt_mean": 0.55, "rt_sd": 0.12, "seed": 1, "by_task": hits}},
        "presentation": {"screen_number": 0},
    }
    (OUT / "README.md").write_text(README)
    with open(OUT / "configs" / "nback_demo.yaml", "w") as fh:
        fh.write("# example_2 demo: map the n-back space by the participant's d' (simulated scanner and participant)\n")
        yaml.safe_dump(config, fh, sort_keys=False)


if __name__ == "__main__":
    build()
    print(f"wrote {OUT.relative_to(HERE.parent)}")
