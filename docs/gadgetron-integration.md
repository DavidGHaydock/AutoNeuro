# Gadgetron integration — the established process

This document is the single source of truth for connecting AutoNeuro to a
Gadgetron-based scanner pipeline. It makes two commitments explicit:

1. **Gadgetron is an option, not an assumption.** The acquisition seam is the
   config-driven volume-source registry (`volume_source` config key). Sites
   that do not run Gadgetron use `offline` (nibabel 4-D NIfTI replay),
   `directory_watcher` (DICOM/NIfTI drop folder), `bids_replay`, or `nitorch`.
   Nothing else in the loop depends on Gadgetron.
2. **When Gadgetron is used, it must work — verifiably.** The integration is
   exercised by protocol-level tests against a mock server that speaks the real
   ISMRMRD framing, and every scanner integration runs the verification script
   below. A deployment that has not passed this process is not considered
   integrated.

## Topology

Gadgetron 4's Python client implements the *external module* pattern: the
Gadgetron server (running on the scanner-side workstation) connects **out** to
a listening socket on the AutoNeuro machine. The chain ends in a terminal
gadget that forwards reconstructed ISMRMRD images over that connection.

```
scanner → Gadgetron (recon chain … → external-module gadget) ──TCP──▶ AutoNeuro GadgetronVolumeSource
```

`GadgetronVolumeSource` (registry name `gadgetron`):

- binds the configured port (`volume_source_kwargs.port`, default 18000) —
  the bind is synchronous in `start()`, so `source.port` is known and bind
  errors surface before scanning;
- performs the XML config + ISMRMRD-header handshake via the `gadgetron`
  client;
- assembles per-slice streams **by ISMRMRD header slice index** (interleaved
  or out-of-order delivery is handled; `n_slices` must be set for per-slice
  streams), accepts whole-volume image messages and image-array (batch)
  messages, and raises an actionable error for raw k-space acquisitions
  (the chain must reconstruct before the external gadget);
- yields `(volume, meta)` per TR with `tr`, `image_series_index`,
  `acquisition_time_stamp_ms`, `matrix_size`, and `field_of_view_mm` metadata,
  identical in protocol to every other volume source.

```python
Config(volume_source="gadgetron",
       volume_source_kwargs={"port": 18000, "tr": 1.0, "n_slices": 60})
```

## The established verification process

### Layer A — protocol tests (no scanner, no server; runs everywhere)

    python -m pytest tests/test_gadgetron_source.py -v

Five tests run the source against a mock server that speaks the real Gadgetron
framing (uint16 message id + payload; config/header handshake): out-of-order
slice assembly by header index, whole-volume image messages, image-array
batches, the raw-k-space error path, and registry wiring. These tests fail on
protocol regressions before any scanner is involved. They are part of the
normal test suite (skipped only where the optional `gadgetron` client is not
installed).

### Layer B — deployment check (on site, against the real chain)

    python scripts/verify_gadgetron.py --port 18000 --host 127.0.0.1

This runs Layer A, checks the `gadgetron` client version, health-checks the
server host:port, performs a listen-verify cycle (start the chain so the
external module connects; the script must receive at least one volume within
the timeout), and prints the on-site checklist. Run it before the first
participant and after any change to the chain, firewall, or network path.

### On-site checklist (every scanner)

1. Gadgetron server installed and running on the scanner-side workstation,
   version compatible with the Python client (`pip show gadgetron`).
2. The chain's terminal stage sends reconstructed ISMRMRD **images** (not raw
   k-space); raw acquisitions raise a clear error in AutoNeuro.
3. The external-module gadget connects OUT to the AutoNeuro host on the
   configured port (not the reverse).
4. Firewall: inbound TCP on that port to the AutoNeuro machine is open.
5. Slice-order calibration: dummy scan, inspect the first assembled volume,
   set `slice_reindex` if the vendor's slice order is reversed/interleaved.
6. `n_slices` set to slices-per-volume for per-slice streams.
7. Dummy volumes: discard count configured (`n_dummy_seconds`).
8. TR: set `tr`, or leave None and rely on arrival cadence.
9. Fallback validated: `offline` and `directory_watcher` sources verified on
   the same machine, so a Gadgetron outage has a rehearsed alternative.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `RuntimeError: could not listen on port …` at start | port taken / bind denied | choose another port; check firewall/ownership |
| `RuntimeError: Gadgetron stream failed: …` with traceback | malformed stream / client exception | check chain output; run Layer A to isolate client vs server |
| `received raw k-space ISMRMRD acquisitions` | chain has no reconstruction before the external gadget | add recon + image formation to the chain config |
| Volumes arrive but slices are scrambled | vendor slice ordering | calibrate `slice_reindex` (checklist item 5) |
| No volumes within the timeout | firewall / wrong host:port / chain not started | checklist items 1, 3, 4; re-run Layer B |
| Client hangs with no error | connection dropped without close message | check server logs; the source logs stream errors with tracebacks |

## History

- The original pre-overhaul codebase (archived) connected via
  `gadgetron.external.listen` and stacked slices in arrival order with a fixed
  `slice_reindex`; it was not carried into the released codebase and had no
  tests. `feat/gadgetron-source` re-implements the integration inside the
  volume-source seam with header-ordered assembly, batch support, actionable
  errors, and the verification process above.
