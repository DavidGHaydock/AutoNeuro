"""
StimPresenter: Unified stimulus presentation interface for the pipeline.

Usage:
    presenter = StimPresenter(window_size=(800, 600), config=config)
    presenter.present_task(task_dict)  # task_dict from TaskGenerator/task space
    presenter.cleanup()

- Handles both visual and auditory tasks.
- Uses TaskGenerator for all stimulus generation.
- No test or main block included.
"""

import pyglet
import pyglet.media
import os
from typing import Dict, Any, List
# from utils.logging_utils import LoggerSetup # Remove this import if not used elsewhere
from multiprocessing import Process, Pipe
from presentation.feedback_handler import SimpleFeedbackHandler
from utils.error_handling import ErrorHandler


# FOR RUNNING AUDIO IN A SEPARATE PROCESS
def run_audio_process_standalone(conn, task_data: Dict[str, Any]) -> None:
    """Standalone function to run audio playback in a separate process."""
    try:
        stimulus_files = task_data.get('stimulus_files', [])
        if not stimulus_files:
            conn.send(
                {'status': 'failed', 'error': 'No stimulus files found in task'})
            return

        audio_bytes = []
        for file_path in stimulus_files:
            try:
                with open(file_path, 'rb') as f:
                    audio_bytes.append(f.read())
            except Exception as e:
                conn.send(
                    {'status': 'failed', 'error': f'Failed to load audio file: {e}'})
                return

        conn.send({'status': 'started'})
        success = present_audio_only_standalone(task_data, audio_bytes)
        conn.send({'status': 'completed'})

    except Exception as e:
        conn.send({'status': 'failed', 'error': str(e)})
    finally:
        conn.close()


def present_audio_only_standalone(task_data: Dict[str, Any], audio_bytes: List[bytes]) -> bool:
    """Standalone function to present audio only (no visual window)."""
    try:
        import time
        from io import BytesIO
        from pyglet.window import key

        # Audio playback method: 'pyglet (None)', 'pydub', or 'pygame'
        # audio_method = 'pyglet'  # Use pygame since pyglet is broken after macOS update
        audio_method = 'pydub'
        instruction_duration = task_data.get('instruction_duration', 8.0)
        stimulus_duration = task_data.get('stimulus_duration', 1.5)
        isi_duration = task_data.get('isi_duration', 1.0)
        pre_stimulus_buffer = task_data.get('pre_stimulus_buffer', 3.0)
        post_stimulus_buffer = task_data.get('post_stimulus_buffer', 3.0)
        sequence = task_data.get('sequence', [])

        # Create a simple window for input handling
        window = pyglet.window.Window(width=1, height=1, visible=False)

        task_start_time = time.time()
        # Use config duration (fallback to 30s)
        task_duration = task_data.get('duration', 90.0)

        time.sleep(instruction_duration)
        time.sleep(pre_stimulus_buffer)

        for i, audio_data in enumerate(audio_bytes):
            # Check if we've exceeded task duration
            if time.time() - task_start_time >= task_duration:
                print(
                    f"Task duration reached ({task_duration}s), "
                    f"stopping audio at word {i}."
                )
                break
            try:
                if audio_method == 'pygame':
                    # Use pygame for audio playback
                    import pygame
                    pygame.mixer.init()

                    audio_stream = BytesIO(audio_data)
                    sound = pygame.mixer.Sound(audio_stream)
                    sound.play()
                elif audio_method == 'pydub':
                    # Use pydub for audio playback
                    from pydub import AudioSegment
                    from pydub.playback import play

                    audio_stream = BytesIO(audio_data)
                    audio_segment = AudioSegment.from_wav(audio_stream)
                    play(audio_segment)
                else:
                    # Use pyglet for audio playback (default)
                    audio_stream = BytesIO(audio_data)
                    sound = pyglet.media.load('_', file=audio_stream)
                    sound.play()

                if i < len(sequence):
                    word = sequence[i]
                    print(f"Playing word: {word}")

                # Process events during stimulus presentation
                start_time = time.time()
                while time.time() - start_time < stimulus_duration:
                    pyglet.clock.tick()
                    window.dispatch_events()
                    time.sleep(0.01)

                # Add ISI for pygame and pyglet (pydub already includes this in its ffmpeg processing)
                if audio_method in ['pygame', 'pyglet'] and i < len(audio_bytes) - 1:
                    time.sleep(isi_duration)

            except Exception as e:
                print(f"Error playing audio {i}: {str(e)}")

        time.sleep(post_stimulus_buffer)

        # Close window
        window.close()

        return True

    except Exception as e:
        print(f"Error in present_audio_only_standalone: {str(e)}")
        return False


class StimPresenter:
    """
    StimPresenter requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """

    def __init__(self, window_size=(800, 600), config=None, logger=None, experiment_manager=None, persistent_window_manager=None):
        self.window_size = window_size
        self.config = config
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component(
                "StimPresenter")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError(
                "StimPresenter requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        self.persistent_window_manager = persistent_window_manager

        self._state = 'idle'  # 'instructions', 'stimulus', 'done'
        self._instructions = ''

        # Timing parameters - now configurable from config
        if config and hasattr(config, 'stimulus_timing') and config.stimulus_timing is not None: # TODO: the stimulus timings need to come from the metadata loaded in on the task design, not from some  arbitrary duration defined in the config
            timing = config.stimulus_timing
            self._instruction_duration = timing.get(
                'instruction_duration', 8.0)  # New epilepsy-friendly timing
            self._stimulus_duration = timing.get(
                'stimulus_duration', 1.5)  # New epilepsy-friendly timing
            # New epilepsy-friendly timing
            self._isi_duration = timing.get('isi_duration', 1.0)
            self._pre_stimulus_buffer = timing.get(
                'pre_stimulus_buffer', 3.0)  # New epilepsy-friendly timing
            self._post_stimulus_buffer = timing.get(
                'post_stimulus_buffer', 3.0)  # New epilepsy-friendly timing
        else:
            # Fallback defaults - epilepsy-friendly timing
            self._instruction_duration = 8.0  # Show instructions for 8 seconds
            self._stimulus_duration = 1.5    # 1.5s per stimulus
            self._isi_duration = 1.0         # 1.0s inter-stimulus interval
            self._pre_stimulus_buffer = 3.0   # 3s buffer before first stimulus
            self._post_stimulus_buffer = 3.0  # 3s buffer after last stimulus

        self._feedback_handler = None  # For compatibility with BlockManager
        self._total_duration = None
        self._task_type = None  # 'visual', 'auditory', or 'rest'
        self._start_time = None
        self._audio_conn = None  # Connection to audio process
        self._audio_process = None  # Audio process handle

    def present_task(self, task: Dict[str, Any]) -> bool:
        """Present a task (visual, auditory, or rest) using unified plan-based approach."""
        try:
            self.logger.info("Starting task presentation...")
            print("\rPresentation Status: Initializing...", end='', flush=True)

            self.cleanup()

            # Determine task type
            self._task_type = task.get('type', 'rest')

            # Set appropriate instructions based on task type
            if self._task_type == 'rest':
                self._instructions = "Please rest. Keep your eyes open and stay still."
            elif self._task_type == 'burn_in':
                self._instructions = "Preparing experiment..."
            elif self._task_type == 'visual':
                self._instructions = task.get(
                    'description', 'No instructions.')
            elif self._task_type == 'auditory':
                self._instructions = task.get(
                    'description', 'No instructions.')

            # --- FEEDBACK HANDLER INTEGRATION ---
            # Create feedback handler for visual and auditory tasks (audio process feedback handler is commented out)
            if self._task_type in ['visual', 'auditory']:
                self._feedback_handler = SimpleFeedbackHandler(
                    task_id=task.get('task_id', 'unknown'),
                    variant_id=task.get('variant_id', 'unknown')
                )
                self._feedback_handler.start_task()
                print(f"Created feedback handler for {self._task_type} task")
            else:
                self._feedback_handler = None

            # Calculate total duration needed
            if self._task_type == 'rest':
                self._total_duration = self.config.rest_duration # TODO: rest duration can also be in task design per block
            else:  # Both visual and auditory use the same timing structure
                n_stimuli = len(task.get('sequence', []))
                self._total_duration = (
                    self._instruction_duration +
                    self._pre_stimulus_buffer +
                    (n_stimuli * (self._stimulus_duration + self._isi_duration)) +
                    self._post_stimulus_buffer
                )

            self.logger.info(
                f"Total presentation duration: {self._total_duration:.2f}s"
            )

            # Always use persistent window manager (it's always provided)
            return self._present_with_persistent_window(task)

        except Exception as e:
            self.logger.error(f"Error in present_task: {str(e)}")
            print(
                f"\rPresentation Status: Failed - {str(e)}", end='', flush=True)
            return False

    def _present_with_persistent_window(self, task: Dict[str, Any]) -> bool:
        """Present task using persistent window with unified plan-based approach."""
        try:
            self.logger.info("Using persistent window for task presentation")

            if not self.persistent_window_manager:
                self.logger.error("Persistent window manager not available")
                return False

            # Generate appropriate plan based on task type
            if self._task_type == 'auditory':
                presentation_plan = self._generate_auditory_presentation_plan(
                    task)
                # Start audio process first to ensure synchronization
                audio_success = self._start_audio_process(task)
                if audio_success:
                    success = self.present_plan(presentation_plan)
                    return success
                return False

            elif self._task_type == 'visual':
                presentation_plan = self._generate_visual_presentation_plan(
                    task)
                return self.present_plan(presentation_plan)
            elif self._task_type == 'burn_in':
                presentation_plan = self._generate_burn_in_presentation_plan(
                    task)
                return self.present_plan(presentation_plan)
            else:  # rest or unknown types
                presentation_plan = self._generate_rest_presentation_plan(task)
                return self.present_plan(presentation_plan)

        except Exception as e:
            self.logger.error(
                f"Error in persistent window presentation: {str(e)}")
            return False

    def _start_audio_process(self, task: Dict[str, Any]) -> bool:
        """Start a separate process to handle audio playback."""
        try:
            # Create a pipe for communication
            parent_conn, child_conn = Pipe()
            self._audio_conn = parent_conn

            # Extract only the necessary picklable data from task
            picklable_task_data = {
                'type': task.get('type', 'auditory'),
                'description': task.get('description', ''),
                'sequence': task.get('sequence', []),
                'stimulus_files': task.get('stimulus_files', []),
                'task_id': task.get('task_id', 'unknown'),
                'variant_id': task.get('variant_id', 'unknown'),
                # Use config duration instead of task metadata
                'duration': self.config.task_duration, # TODO: task duration should be based on stimuli in folder, not on arbitrary config value
                'instruction_duration': self._instruction_duration,
                'stimulus_duration': self._stimulus_duration,
                'isi_duration': self._isi_duration,
                'pre_stimulus_buffer': self._pre_stimulus_buffer,
                'post_stimulus_buffer': self._post_stimulus_buffer
            }

            self.logger.info("Starting audio playback process...")
            self._audio_process = Process(
                target=run_audio_process_standalone,
                args=(child_conn, picklable_task_data)
            )
            self._audio_process.daemon = True
            self._audio_process.start()

            # Wait for process to initialize
            timeout = 10.0
            if self._audio_conn.poll(timeout=timeout):
                status = self._audio_conn.recv()
                if status.get('status') == 'started':
                    self.logger.info(
                        "Audio playback process initialised successfully")
                    return True
                else:
                    error_msg = status.get('error', 'Unknown error')
                    self.logger.error(
                        f"Audio playback failed to initialise: {error_msg}")
                    return False
            else:
                self.logger.error(
                    "Audio playback process failed to initialise within timeout")
                return False

        except Exception as e:
            self.logger.error(f"Error starting audio process: {str(e)}")
            return False

    def _generate_visual_presentation_plan(self, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate a presentation plan for visual tasks."""

        plan = []

        # Instructions phase
        plan.append({
            'type': 'instructions',
            'text': self._instructions,
            'duration': self._instruction_duration
        })

        # Pre-stimulus buffer
        plan.append({
            'type': 'blank',
            'duration': self._pre_stimulus_buffer
        })

        # Stimulus sequence (only for visual tasks)
        stimulus_files = task.get('stimulus_files', [])
        sequence = task.get('sequence', [])

        # Debug: Log the actual data being processed
        self.logger.debug(f"Task data keys: {list(task.keys())}")
        self.logger.debug(f"Stimulus files count: {len(stimulus_files)}")
        self.logger.debug(f"Sequence count: {len(sequence)}")
        self.logger.debug(
            f"First few stimulus files: "
            f"{stimulus_files[:3] if stimulus_files else 'None'}"
        )
        self.logger.debug(
            f"First few sequence items: {sequence[:3] if sequence else 'None'}"
        )

        # Debug: Check for mismatches
        if len(stimulus_files) != len(sequence):
            self.logger.warning(
                f"Mismatch: "
                f"{len(stimulus_files)} stimulus files vs {len(sequence)}"
                "sequence items"
            )
            # Use the minimum length to avoid index errors
            min_length = min(len(stimulus_files), len(sequence))
            stimulus_files = stimulus_files[:min_length]
            sequence = sequence[:min_length]
            self.logger.info(f"Truncated to {min_length} items to match")

        for i, (file_path, stimulus_item) in enumerate(zip(stimulus_files, sequence)):
            # For visual tasks, load the image data
            try:
                if not os.path.exists(file_path):
                    raise FileNotFoundError(
                        f"Stimulus file not found: {file_path}")

                with open(file_path, 'rb') as f:
                    stimulus_data = f.read()

                if len(stimulus_data) == 0:
                    raise ValueError(f"Stimulus file is empty: {file_path}")

                plan.append({
                    'type': 'stimulus',
                    'stimulus_data': stimulus_data,
                    'stimulus_item': stimulus_item,
                    'index': i,
                    'total': len(stimulus_files),
                    'duration': self._stimulus_duration
                })
            except Exception as e:
                self.logger.error(
                    f"Failed to load stimulus file {file_path}: {e}")
                # Fallback to text display
                plan.append({
                    'type': 'stimulus',
                    'stimulus_item': stimulus_item,
                    'index': i,
                    'total': len(stimulus_files),
                    'duration': self._stimulus_duration
                })

            # Add ISI (except after last stimulus)
            if i < len(stimulus_files) - 1:
                plan.append({
                    'type': 'blank',
                    'duration': self._isi_duration
                })

        # Post-stimulus buffer
        plan.append({
            'type': 'blank',
            'duration': self._post_stimulus_buffer
        })

        # Done message
        plan.append({
            'type': 'done',
            'text': 'Task completed!',
            'duration': 1.0
        })

        self.logger.info(
            f"Generated presentation plan with {len(plan)} events"
        )
        return plan

    def _generate_auditory_presentation_plan(self, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate a presentation plan for auditory tasks that keeps window interactive."""

        plan = []

        # Instructions phase
        plan.append({
            'type': 'instructions',
            'text': self._instructions,
            'duration': self._instruction_duration
        })

        # Pre-stimulus buffer
        plan.append({
            'type': 'blank',
            'duration': self._pre_stimulus_buffer
        })

        # # Pre-stimulus buffer
        # plan.append({
        #     'type': 'blank',
        #     'duration': 5.0
        # })

        # During audio playback - cycle through playing_audio events (one per word)
        sequence = task.get('sequence', [])
        self.logger.info(
            f"Creating auditory presentation plan with "
            f"{len(sequence)} words, "
            f"stimulus_duration={self._stimulus_duration}s, "
            f"isi_duration={self._isi_duration}s"
        )

        for i, word in enumerate(sequence):
            plan.append({
                'type': 'playing_audio',
                # 'text': f"Playing audio...\n\nPress Button to respond",
                'text': f"",
                'word': word,
                'index': i,
                'total': len(sequence),
                'duration': self._stimulus_duration
            })
            self.logger.info(
                f"Added playing_audio event for word {i+1}/{len(sequence)} "
                f"with duration {self._stimulus_duration}s"
            )

            # Add ISI (except after last word)
            if i < len(sequence) - 1:
                plan.append({
                    'type': 'blank',
                    'duration': self._isi_duration
                })

        # Post-stimulus buffer
        plan.append({
            'type': 'blank',
            'duration': self._post_stimulus_buffer
        })

        # Done message
        plan.append({
            'type': 'done',
            'text': 'Task completed!',
            'duration': 1.0
        })

        self.logger.info(
            f"Generated auditory presentation plan with {len(plan)} events"
        )
        return plan

    def _generate_rest_presentation_plan(self, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate a presentation plan for rest display."""
        duration = getattr(self.config, 'rest_duration', 30.0)
        return [
            {
                'type': 'rest',
                'duration': duration,
                'instructions': self._instructions
            }
        ]

    def _generate_burn_in_presentation_plan(self, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate a presentation plan for burn-in display."""
        duration = getattr(self.config, 'burn_in_duration', 5.0) # TODO: what is called "burn in" here is actually the dummy volume collection. Real burn-in happens naturally during the first few volumes in when the agent is choosing random points before training
        return [
            {
                'type': 'burn_in',
                'duration': duration,
                'text': self._instructions
            }
        ]

    def cleanup(self):
        """Clean up resources."""
        try:
            # Terminate audio process if it exists
            if hasattr(self, '_audio_process') and self._audio_process is not None:
                try:
                    if self._audio_process.is_alive():
                        self._audio_process.terminate()
                        self._audio_process.join(timeout=5.0)
                        if self._audio_process.is_alive():
                            self._audio_process.kill()
                except Exception as e:
                    self.logger.error(
                        f"Error terminating audio process: {str(e)}")

            # Clean up audio connection if it exists
            if hasattr(self, '_audio_conn') and self._audio_conn is not None:
                try:
                    self._audio_conn.close()
                except Exception as e:
                    self.logger.error(
                        f"Error closing audio connection: {str(e)}")

            # Reset state
            self._state = 'idle'

            self._start_time = None
            self._total_duration = None
            self._task_type = None
            self._feedback_handler = None  # Reset for next task
            self._audio_conn = None  # Reset audio connection
            self._audio_process = None  # Reset audio process

            print("\rPresentation Status: Cleaned up", end='', flush=True)

        except Exception as e:
            self.logger.error(f"Error in cleanup: {str(e)}")
            print(
                f"\rPresentation Status: Cleanup failed - {str(e)}", end='', flush=True)

    def check_presentation_status(self) -> str:
        """Check the current status of the presentation.
        Returns one of: 'idle', 'initializing', 'started', 'running', 'completed', 'failed'
        """
        try:
            # Always check persistent window status first (for spacebar signals, quit requests, etc.)
            if self.persistent_window_manager:
                window_status = self.persistent_window_manager.get_presentation_status()

                # If window has immediate signals (spacebar, quit), return them immediately
                if window_status in ['spacebar_pressed', 'quit_requested']:
                    return window_status

                # For auditory tasks, also check audio process status
                if self._task_type == 'auditory' and hasattr(self, '_audio_conn'):
                    # Check audio process status
                    if self._audio_conn and self._audio_conn.poll():
                        try:
                            status = self._audio_conn.recv()
                            if status.get('status') == 'completed':
                                print(
                                    "Audio task completed (using main process feedback handler)")
                                print("\rPresentation Status: Completed",
                                      end='', flush=True)
                                return 'completed'
                            elif status.get('status') == 'failed':
                                error_msg = status.get(
                                    'error', 'Unknown error')
                                print(
                                    f"\rPresentation Status: Failed - {error_msg}", end='', flush=True)
                                return 'failed'
                        except EOFError:
                            # Audio connection closed - check if process finished normally
                            if hasattr(self, '_audio_process') and self._audio_process:
                                if not self._audio_process.is_alive():
                                    if self._audio_process.exitcode == 0:
                                        self.logger.info(
                                            "Audio process completed normally")
                                        return 'completed'
                                    else:
                                        self.logger.error(
                                            f"Audio process failed with exit code: {self._audio_process.exitcode}"
                                        )
                                        return 'failed'
                                else:
                                    self.logger.info(
                                        "Audio connection closed but process still alive - continuing to run")
                                    return 'running'
                            else:
                                self.logger.error(
                                    "Audio connection closed unexpectedly")
                                return 'failed'
                        except Exception as e:
                            self.logger.error(
                                f"Error receiving audio status: {str(e)}")
                            return 'failed'

                    # Check if audio process is still alive
                    if hasattr(self, '_audio_process') and self._audio_process:
                        if not self._audio_process.is_alive():
                            if self._audio_process.exitcode == 0:
                                return 'completed'
                            else:
                                return 'failed'

                # Return window status (for visual tasks, or if audio is still running)
                return window_status

            # No persistent window manager available
            return 'idle'

        except Exception as e:
            self.logger.error(f"Error checking presentation status: {str(e)}")
            return 'failed'

    def present_plan(self, plan: list) -> bool:
        """Present any type of plan using the persistent window manager"""
        try:
            if not self.persistent_window_manager:
                self.logger.error("Persistent window manager not available")
                return False

            self.logger.info(f"Presenting plan with {len(plan)} events")
            success = self.persistent_window_manager.send_presentation_plan(
                plan)

            if success:
                print(
                    "\rPresentation Status: Plan sent to persistent window", end='', flush=True)
            else:
                print("\rPresentation Status: Failed to send plan",
                      end='', flush=True)

            return success

        except Exception as e:
            self.logger.error(f"Error presenting plan: {str(e)}")
            return False
