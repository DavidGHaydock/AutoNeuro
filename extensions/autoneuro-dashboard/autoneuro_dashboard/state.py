"""state.py — TR-rate state strip (text; <1 ms budget) from telemetry events."""
import json


def render_state(events):
    """Latest volume_qc / block event -> a plain-text state line (spec §5)."""
    latest_vol = latest_block = None
    for e in events:
        if e.get("type") == "volume_qc":
            latest_vol = e
        elif e.get("type") == "block":
            latest_block = e
    parts = []
    if latest_vol is not None:
        parts.append(f"vol {latest_vol.get('volume_idx', '?')} "
                     f"FD {latest_vol.get('fd', '?')} DVARS {latest_vol.get('dvars', '?')} "
                     f"preproc {latest_vol.get('preproc_ms', '?')} ms")
    if latest_block is not None:
        parts.append(f"block {latest_block.get('block_idx', '?')} "
                     f"task {latest_block.get('task', '?')} "
                     f"selection {latest_block.get('selection_ms', '?')} ms")
    return " | ".join(parts) or "(no telemetry yet)"
