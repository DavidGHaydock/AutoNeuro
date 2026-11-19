"""
PresentationManager: Unified presentation process for experiment visual and auditory display.

Integrates:
- Plan execution and state stepping 
- Drawing logic
- Audio management
- Feedback event routing (all feedback/events sent via one pipe)

Usage:
    # In your main experiment process:
    # 1. Start PresentationManager in a subprocess.
    # 2. Send presentation plans and commands via a multiprocessing Pipe.
    # 3. Receive feedback/events via a Pipe.

This class is designed to replace PersistentWindowManager and StimPresenter process logic
with a single unified process handling both visual and auditory presentation.
"""

import time
import traceback
from typing import List, Optional, Callable
import logging
import tempfile
import os

from io import BytesIO

# --- Visual ---
import pyglet
from pyglet.window import key

# --- Audio ---
import io
import numpy as np
import sounddevice as sd
import soundfile as sf

from core.config import config

# project internal logging functions
from utils.logging_utils import setup_logging_for_component
from logging.handlers import QueueHandler


# =========================================================
#  PRESENTATION PLAN EXECUTION
# =========================================================

class PresentationPlanExecutor:
    """
    Handles the logic for executing a presentation plan:
    - Manages timing and state transitions
    - Steps through events defined in the plan
    - Sends feedback back to the main process

    Each plan is a list of events (dicts) like:
    {
        "type": "stimulus" | "playing_audio" | "instructions" | "rest" | "done" | ...,
        "stim_duration": float (for stimulus/audio),
        "isi_duration": float,
        "duration": float (for generic timed events like 'instructions'/'rest'),
        "stimulus_data": <bytes>  # optional
    }
    """

    def __init__(self, send_feedback: Callable[[dict], None], logger=None):
        self.presentation_plan: Optional[List[dict]] = None
        self.current_index = 0
        self.plan_start_time = None
        self.executing = False
        self.state = 'idle'
        self.data = None
        self._send_feedback = send_feedback
        self._audio_playing = False            # guard so audio doesn't retrigger
        self._audio_event_index: Optional[int] = None
        self.logger = logger
        self.in_isi = False
        self.phase_start_time = None
        self._last_stimulus_logged = None

    def start_plan(self, plan: List[dict], block_id=None):
        """
        Start executing a new presentation plan from the beginning. block_id tags the onsets and presses it reports.
        """
        self.block_id = block_id
        self.presentation_plan = plan
        self.current_index = 0
        self.plan_start_time = time.time()
        self.executing = True
        self.in_isi = False
        self.phase_start_time = self.plan_start_time
        self._audio_playing = False
        self._audio_event_index = None
        self._last_stimulus_logged = None
        self._goto_event(0)

    def step(self):
        if not self.executing or not self.presentation_plan:
            return

        now = time.time()
        current_event = self.presentation_plan[self.current_index]

        # Ensure phase timer exists
        if self.phase_start_time is None:
            self.phase_start_time = now

        # Special-case: INSTRUCTIONS (timed, no ISI, no button logic)
        if current_event.get('type') == 'instructions':
            elapsed = now - self.phase_start_time
            duration = current_event.get('duration', None)
            # Default to 5s if duration omitted, to avoid hanging forever
            if duration is None:
                duration = 5.0
            if elapsed >= duration:
                self.current_index += 1
                self.in_isi = False
                self.phase_start_time = now
                if self.current_index < len(self.presentation_plan):
                    self._goto_event(self.current_index)
                else:
                    self._finish_plan()
            return

        # Generic REST (if included in plan) uses 'duration'
        if current_event.get('type') == 'rest':
            elapsed = now - self.phase_start_time
            duration = current_event.get('duration', 0.0)
            if elapsed >= duration:
                self.current_index += 1
                self.in_isi = False
                self.phase_start_time = now
                if self.current_index < len(self.presentation_plan):
                    self._goto_event(self.current_index)
                else:
                    self._finish_plan()
            return

        # DONE marker: advance immediately
        if current_event.get('type') == 'done':
            # Allow a short dwell if a duration is provided, else finish now
            dwell = current_event.get('duration', 0.0)
            if now - self.phase_start_time >= dwell:
                self._finish_plan()
            return

        # Standard stimulus / audio event flow with optional ISI
        if not self.in_isi:
            elapsed = now - self.phase_start_time
            stim_duration = current_event.get('stim_duration')

            # Log only for real stimulus-like events
            if current_event.get('type') in ('stimulus', 'playing_audio'):
                if (self._last_stimulus_logged != self.current_index):
                    stim_idx = current_event.get('index', self.current_index)
                    total = current_event.get('total', len(self.presentation_plan))
                    self.logger.info(
                        f"[PRES] 📺 stimulus {stim_idx+1}/{total} | stim_duration: {stim_duration}"
                    )
                    self._last_stimulus_logged = self.current_index

            if stim_duration is not None and elapsed >= stim_duration:
                isi_duration = current_event.get('isi_duration', 0.0)
                if isi_duration > 0:
                    self.in_isi = True
                    self.phase_start_time = now
                    self.logger.info(f"[PRES] 📺 isi {isi_duration}")
                else:
                    self.current_index += 1
                    self.in_isi = False
                    self.phase_start_time = now
                    if self.current_index < len(self.presentation_plan):
                        self._goto_event(self.current_index)
                    else:
                        self._finish_plan()
        else:
            # In ISI phase
            elapsed = now - self.phase_start_time
            if elapsed >= current_event.get('isi_duration', 0.0):
                self.current_index += 1
                self.in_isi = False
                self.phase_start_time = now
                if self.current_index < len(self.presentation_plan):
                    self._goto_event(self.current_index)
                else:
                    self._finish_plan()

    def _finish_plan(self):
        self.executing = False
        self.state = 'idle'
        self.data = None
        self._send_feedback({'status': 'completed'})

    def _goto_event(self, idx: int):
        """
        Update the internal state to reflect the new event.
        """
        event = self.presentation_plan[idx]
        self.state = event.get('type', 'unknown')
        self.data = event
        self.phase_start_time = time.time()
        if self.state in ('stimulus', 'playing_audio'):
            self._send_feedback({'status': 'stimulus_onset', 'block_id': getattr(self, 'block_id', None),
                                 'index': event.get('index'), 'target': bool(event.get('target', False)),
                                 'window': event.get('response_window'), 'task_id': event.get('task_id'),
                                 'kind': event.get('response_kind', 'passive'), 'expected_rate': event.get('expected_rate'),
                                 'timestamp': self.phase_start_time})
        # Reset audio trigger guard when moving to a new event
        self._audio_playing = False
        self._audio_event_index = None

    def get_current(self):
        """
        Return the current event's state name and data dictionary.
        """
        return self.state, self.data


# =========================================================
#  VISUAL RENDERING
# =========================================================

class PresentationRenderer:
    """
    Handles drawing to the Pyglet window based on the current state and event data.
    Supports:
    - Displaying images from stimulus data
    - Showing instructional or feedback text
    """

    def __init__(self, window):
        self.window = window
        self.sprite = None
        self.current_stim_id = None  # track which stimulus is displayed

    def draw(self, state: str, data: Optional[dict]):
        self.window.clear()

        if state == 'stimulus' and data and data.get('stimulus_data'):
            stim_id = id(data.get('stimulus_data'))  # or some unique identifier
            if self.current_stim_id != stim_id:
                self.current_stim_id = stim_id
                try:
                    image_bytes = data.get('stimulus_data')
                    image_stream = BytesIO(image_bytes)
            
                    header = image_bytes[:6]
                    if header[:3] == b'GIF':
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".gif") as tmp:
                            tmp.write(image_bytes)
                            tmp_path = tmp.name
                        animation = pyglet.image.load_animation(tmp_path)
                        self.sprite = pyglet.sprite.Sprite(animation)
                        os.remove(tmp_path)
                    else:
                        image = pyglet.image.load('_', file=image_stream)
                        self.sprite = pyglet.sprite.Sprite(image)

                    # Center the sprite
                    self.sprite.x = (self.window.width - self.sprite.width) // 2
                    self.sprite.y = (self.window.height - self.sprite.height) // 2
                except Exception as e:
                    self._draw_text(f"Error displaying stimulus: {e}", font_size=32)

            if self.sprite:
                self.sprite.draw()
        else:
            label_text, font_size = self._label_for_state(state, data)
            self._draw_text(label_text, font_size)

    def _label_for_state(self, state, data):
        """
        Map states to display text and font sizes.
        """
        if state == 'burn_in':
            return "Preparing experiment...", 24
        elif state == 'instructions':
            return data.get("text", "No instructions") if data else "No instructions", 32
        elif state == 'stimulus_presentation':
            return "Task in progress...", 24
        elif state == 'blank':
            return "", 32
        elif state == 'done':
            return data.get('text', 'Task completed!') if data else 'Task completed!', 32
        elif state == 'playing_audio':
            return data.get('text', '+') if data else '+', 28
        else:
            return "Waiting...", 24

    def _draw_text(self, text: str, font_size: int = 36):
        """
        Draw centered multiline text in the window.
        """
        if not self.window:
            return
        label = pyglet.text.Label(
            text,
            font_name='Arial',
            font_size=font_size,
            color=(255, 255, 255, 255),
            x=self.window.width // 2,
            y=self.window.height // 2,
            anchor_x='center',
            anchor_y='center',
            width=self.window.width - 200,
            multiline=True,
            align='center'
        )
        label.draw()


# =========================================================
#  AUDIO PLAYBACK
# =========================================================

class AudioPlaybackManager:
    """
    Handles audio playback for auditory events in the presentation plan.
    Uses sounddevice to play WAV audio from bytes.
    """

    def __init__(self, send_feedback):
        self._send_feedback = send_feedback

    def play_audio(self, audio_bytes: bytes, n_repeats: int = 1):
       """
       Play audio from raw bytes, repeating it n_repeats times.
       Sends feedback on success or failure.
       Non-blocking: sounddevice plays in its own thread, so the pyglet loop keeps handling key presses (and
       their timestamps) while the sound plays. Repeats are played as one buffer.
       """
       try:
           audio_stream = io.BytesIO(audio_bytes)
           data, samplerate = sf.read(audio_stream, dtype='float32')
           n = max(1, int(n_repeats or 1))
           if n > 1:
               data = np.concatenate([data] * n, axis=0)
           sd.play(data, samplerate)

       except Exception as e:
           self._send_feedback({'status': 'audio_failed', 'error': str(e)})


# =========================================================
#  MAIN PROCESS ENTRY POINT
# =========================================================

def run_presentation_manager_process(cmd_conn, status_conn, window_size, log_queue=None):
    """
    Unified entry point for the presentation process.
    - Creates the Pyglet window
    - Sets up rendering, execution, and audio components
    - Listens for commands from the main process
    - Sends status updates and feedback back to the main process

    Args:
        cmd_conn: Pipe for receiving commands from main process
        status_conn: Pipe for sending feedback/status back
        window_size: (width, height) tuple for display
        config: Configuration object with screen_number and keypress_code attributes
    """
    
    
    # --- Proper child-process logger setup ---
    logger = setup_logging_for_component(
        component_name="PresentationManager",
        add_console_handler=False  # child won't print directly to its own stdout
    )
    
    # Attach QueueHandler to forward logs to the parent console
    if log_queue is not None:
        qh = QueueHandler(log_queue)
        qh.setLevel(logging.INFO)
        logger.addHandler(qh)
    
    logger.info("[PRES] Child process logger initialised and connected to parent QueueListener.")

    running = True

    try:
        # --- Create window on the selected screen ---
        screens = pyglet.canvas.get_display().get_screens()
        screen_index = config.screen_number
        selected_screen = screens[screen_index] if screen_index < len(screens) else screens[0]
        window = pyglet.window.Window(
            width=window_size[0],
            height=window_size[1],
            caption='Experiment Window',
            resizable=False,
            vsync=True,
            fullscreen=False,
            screen=selected_screen
        )

        # --- Initialize presentation components ---
        renderer = PresentationRenderer(window)
        feedback_buffer = []

        # Helper function to queue feedback events
        def send_feedback(feedback):
            feedback_buffer.append(feedback)

        executor = PresentationPlanExecutor(send_feedback=send_feedback, logger=logger)
        audio_manager = AudioPlaybackManager(send_feedback=send_feedback)

        # --- Key press handling ---
        last_press_time = [0]
        debounce_interval = 0.2

        @window.event
        def on_draw():
            """
            Called by Pyglet every frame. Renders the current state.
            """
            state, data = executor.get_current()
            renderer.draw(state, data)

        @window.event
        def on_key_press(symbol, modifiers=None):
            """
            Handle keypress events:
            - Q: Quit experiment
            - config.keypress_code: Register a button press (debounced + logged)
            - All others: forward event upstream
            """
            now = time.time()
            if symbol == key.Q:
                status_conn.send({'status': 'quit_requested'})
                pyglet.app.exit()
        
            elif symbol == config.keypress_code:
                # Debounce to avoid duplicate rapid presses
                if now - last_press_time[0] < debounce_interval:
                    return
                last_press_time[0] = now
        
                # --- Log and send behaviourally relevant info ---
                if executor.plan_start_time is not None:
                    rel_time = now - executor.plan_start_time
                else:
                    rel_time = 0.0
        
                current_idx = executor.current_index
                current_event = (
                    executor.presentation_plan[current_idx]
                    if executor.presentation_plan and current_idx < len(executor.presentation_plan)
                    else None
                )
                stim_label = (
                    current_event.get("word") or
                    current_event.get("stimulus_item") or
                    current_event.get("type", "unknown")
                    if current_event else "unknown"
                )
        
                # Log relative time and stimulus info to PresentationManager log
                logger.info(f"[PRES] 🎯 Button pressed at {rel_time:.3f}s (stimulus={stim_label}, idx={current_idx})")
        
                # Send message upstream to main process
                status_conn.send({
                    'status': 'button_pressed',
                    'block_id': getattr(executor, 'block_id', None),
                    'timestamp': now,
                    'relative_time': rel_time,
                    'stimulus_index': current_idx,
                    'stimulus_label': stim_label
                })
        
            else:
                status_conn.send({'status': 'key_press', 'symbol': symbol, 'modifiers': modifiers})
    
    
        # --- Command processing from main process ---
        def process_commands(dt):
            """
            Poll for commands from the main process (e.g., start plan, shutdown).
            """
            while cmd_conn.poll():
                command = cmd_conn.recv()
                if command.get('command') == 'shutdown':
                    pyglet.app.exit()

                elif command.get('command') == 'execute_presentation_plan':
                    executor.start_plan(command.get('data', []), command.get('block_id'))
                    status_conn.send({'status': 'running'})

        # --- Stepping logic for plan execution ---
        def step_executor(dt):
            """
            Periodically advance the presentation plan and handle audio playback.
            """
            executor.step()

            # If current event is auditory, trigger audio playback ONCE per event
            state, data = executor.get_current()
            if state == 'playing_audio' and data and data.get('stimulus_data'):
                # Trigger only once per event index
                if not executor._audio_playing or executor._audio_event_index != executor.current_index:
                    executor._audio_playing = True
                    executor._audio_event_index = executor.current_index
                    # Blocking call; after it returns, clear the flag
                    audio_manager.play_audio(
                        data.get('stimulus_data'),
                        data.get('n_repeats')
                    )


            # Send any feedback messages accumulated during this step
            while feedback_buffer:
                status_conn.send(feedback_buffer.pop(0))

        # --- Start event loop ---
        status_conn.send({'status': 'ready'})
        pyglet.clock.schedule_interval(process_commands, 0.05)  # Check for commands ~20Hz
        pyglet.clock.schedule_interval(step_executor, 0.02)     # Step executor ~50Hz
        pyglet.app.run()
        status_conn.send({'status': 'completed'})

    except Exception as e:
        # Report any unhandled errors upstream
        print(traceback.format_exc())
        logger.error({'status': 'error', 'error': str(e)})

    finally:
        # Ensure pipes are closed when the process ends
        try:
            cmd_conn.close()
            status_conn.close()
        except:
            pass
