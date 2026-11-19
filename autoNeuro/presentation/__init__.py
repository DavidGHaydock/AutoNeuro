# truth abuv owt
"""Presentation seam: plan/pipe contract shared by the presentation backends.

The paper's Methods describe a presentation process driven by presentation
plans (lists of event dicts) over a command/status pipe pair. This module is
the paper-state implementation of that seam: the plan schema, the default
headless executor and the process entry point with the reference contract.
The Pyglet rendering implementation lives in the scanner-original branch; the
full PsychoPy backend is the optional `autoneuro-psychopy` extension plugin.
"""
from .executor import (PLAN_EVENT_TYPES, HeadlessPresentationRuntime,
                       PresentationExecutor, run_presentation_manager_process)

__all__ = ["PLAN_EVENT_TYPES", "HeadlessPresentationRuntime",
           "PresentationExecutor", "run_presentation_manager_process"]
