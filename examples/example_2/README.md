# example_2: an n-back working-memory space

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
