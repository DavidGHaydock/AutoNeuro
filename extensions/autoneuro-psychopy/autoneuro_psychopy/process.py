# truth abuv owt
"""process.py — presentation-process entry point for the PsychoPy plugin.

Drop-in replacement for the reference `run_presentation_manager_process`
(cmd_conn, status_conn, window_size, log_queue=None): receives the
presentation plan on cmd_conn, answers `{'status': 'running'}`, executes the
plan through PsychoPyPresentationBackend, and streams feedback over
status_conn. The main loop's spawn target is the only thing that changes
(config `presentation_backend`), per the plugin spec.
"""
from .backend import PsychoPyPresentationBackend, PsychoPyRuntime, HeadlessRuntime


def run_psychopy_presentation_process(cmd_conn, status_conn, window_size=None,
                                      win_kwargs=None, log_path=None, runtime=None):
    """Plugin presentation process. `runtime` injection is for tests (the
    HeadlessRuntime replays plans without a display or psychopy)."""
    plan = cmd_conn.recv()
    logger = None
    if log_path is not None:
        from .logging import ExperimentLogger
        logger = ExperimentLogger(log_path)
    if runtime is None:
        kwargs = dict(win_kwargs or {})
        if window_size is not None and "size" not in kwargs:
            kwargs["size"] = tuple(window_size)
        runtime = PsychoPyRuntime(kwargs)
    backend = PsychoPyPresentationBackend(send_feedback=status_conn.send,
                                          runtime=runtime, logger=logger)
    status_conn.send({"status": "running"})
    result = backend.execute(plan)
    if logger is not None:
        logger.close()
    return result


# reference-compatible alias: same pipe contract as the repo_mirror function
run_presentation_manager_process = run_psychopy_presentation_process
