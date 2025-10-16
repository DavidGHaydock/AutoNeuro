"""
PresentationManager: Unified presentation process for experiment visual and auditory display.

Integrates:
- Plan execution and state stepping (from PersistentWindowManager)
- Drawing logic (from PersistentWindowManager)
- Audio management (from StimPresenter's AudioPlaybackManager)
- Feedback event routing (all feedback/events sent via one pipe)

Usage:
    # In your main experiment process:
    # 1. Start PresentationManager in a subprocess.
    # 2. Send presentation plans and commands via a multiprocessing Pipe.
    # 3. Receive feedback/events via a Pipe.

Drop-in ready for replacing PersistentWindowManager and StimPresenter process logic.
"""

import time
import traceback
from multiprocessing import Process, Pipe
from typing import Dict, Any, List, Optional, Callable
import pyglet
from pyglet.window import key
from io import BytesIO

# --- Audio Backend ---
from pydub import AudioSegment
from pydub.playback import play

class PresentationPlanExecutor:
    """
    Handles the logic for executing a presentation plan: timing, state transitions.
    """
    def __init__(self, send_feedback: Callable[[dict], None]):
        self.presentation_plan: Optional[List[dict]] = None
        self.current_index = 0
        self.plan_start_time = None
        self.executing = False
        self.state = 'idle'
        self.data = None
        self._send_feedback = send_feedback
        self._audio_playing = False

    def start_plan(self, plan: List[dict]):
        self.presentation_plan = plan
        self.current_index = 0
        self.plan_start_time = time.time()
        self.executing = True
        self._goto_event(0)

    def step(self):
        if not self.executing or not self.presentation_plan:
            return
        now = time.time()
        current_event = self.presentation_plan[self.current_index]
        event_duration = current_event.get('duration', 1.5)
        elapsed = now - self.plan_start_time
        expected_end = sum(event.get('duration', 1.0) for event in self.presentation_plan[:self.current_index+1])
        if elapsed >= expected_end:
            self.current_index += 1
            if self.current_index >= len(self.presentation_plan):
                self.executing = False
                self.state = 'idle'
                self.data = None
                self._send_feedback({'type': 'completed'})
                return
            self._goto_event(self.current_index)

    def _goto_event(self, idx):
        event = self.presentation_plan[idx]
        self.state = event.get('type', 'unknown')
        self.data = event
        # Optionally, send feedback for event transitions here if needed.

    def get_current(self):
        return self.state, self.data

class PresentationRenderer:
    """
    Handles drawing to the pyglet window, given the current state and data.
    """
    def __init__(self, window):
        self.window = window
        self.sprite = None

    def draw(self, state: str, data: Optional[dict]):
        self.window.clear()
        if state == 'stimulus' and data and data.get('stimulus_data'):
            try:
                image_stream = BytesIO(data.get('stimulus_data'))
                image = pyglet.image.load('_', file=image_stream)
                self.sprite = pyglet.sprite.Sprite(image)
                self.sprite.x = (self.window.width - self.sprite.width) // 2
                self.sprite.y = (self.window.height - self.sprite.height) // 2
                self.sprite.draw()
            except Exception as e:
                self._draw_text(f"Error displaying stimulus: {e}", font_size=32)
        else:
            label_text, font_size = self._label_for_state(state, data)
            self._draw_text(label_text, font_size)

    def _label_for_state(self, state, data):
        if state == 'burn_in':
            return "Preparing experiment...", 24
        elif state == 'rest':
            return data.get("instructions", "Please rest") if data else "Please rest", 32
        elif state == 'instructions':
            return data.get("text", "No instructions") if data else "No instructions", 32
        elif state == 'stimulus_presentation':
            return "Task in progress...", 24
        elif state == 'blank':
            return "", 32
        elif state == 'done':
            return data.get('text', 'Task completed!') if data else 'Task completed!', 32
        elif state == 'playing_audio':
            return data.get('text', 'Playing audio...\n\nPress 6 to respond') if data else 'Playing audio...\n\nPress 6 to respond', 28
        else:
            return "Waiting...", 24

    def _draw_text(self, text: str, font_size: int = 36):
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

class AudioPlaybackManager:
    """
    Handles audio playback for auditory events in the presentation plan.
    """
    def __init__(self, send_feedback: Callable[[dict], None]):
        self._send_feedback = send_feedback
        self._audio_method = 'pydub'  # Switch to pygame or pyglet.media if needed

    def play_audio(self, audio_bytes: bytes, duration: float):
        try:
            audio_stream = BytesIO(audio_bytes)
            audio_segment = AudioSegment.from_wav(audio_stream)
            play(audio_segment)
            # Could optionally send feedback before/after playback
            self._send_feedback({'type': 'audio_played', 'duration': duration})
        except Exception as e:
            self._send_feedback({'type': 'audio_failed', 'error': str(e)})

def run_presentation_manager_process(cmd_conn, status_conn, window_size, config):
    """
    Unified process entry point for presentation: visual and auditory.
    """
    try:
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
        renderer = PresentationRenderer(window)
        feedback_buffer = []
        def send_feedback(feedback):
            feedback_buffer.append(feedback)
        executor = PresentationPlanExecutor(send_feedback=send_feedback)
        audio_manager = AudioPlaybackManager(send_feedback=send_feedback)
        last_spacebar_time = [0]
        spacebar_debounce_interval = 0.2

        @window.event
        def on_draw():
            state, data = executor.get_current()
            renderer.draw(state, data)

        @window.event
        def on_key_press(symbol, modifiers=None):
            now = time.time()
            if symbol == key.Q:
                status_conn.send({'status': 'quit_requested'})
                pyglet.app.exit()
            elif symbol == config.keypress_code:
                if now - last_spacebar_time[0] < spacebar_debounce_interval:
                    return
                last_spacebar_time[0] = now
                status_conn.send({'status': 'button_pressed'})
            else:
                status_conn.send({'status': 'key_press', 'symbol': symbol, 'modifiers': modifiers})

        def process_commands(dt):
            while cmd_conn.poll():
                command = cmd_conn.recv()
                if command.get('command') == 'shutdown':
                    pyglet.app.exit()
                elif command.get('command') == 'execute_presentation_plan':
                    executor.start_plan(command.get('data', []))
                    status_conn.send({'status': 'running'})

        def step_executor(dt):
            executor.step()
            # If current event is auditory, trigger audio playback
            state, data = executor.get_current()
            if state == 'playing_audio' and data and data.get('stimulus_data'):
                audio_manager.play_audio(
                    data.get('stimulus_data'),
                    data.get('duration', 1.5)
                )
            # Flush feedback events to main process as they occur
            while feedback_buffer:
                status_conn.send(feedback_buffer.pop(0))

        status_conn.send({'status': 'ready'})
        pyglet.clock.schedule_interval(process_commands, 0.05)
        pyglet.clock.schedule_interval(step_executor, 0.02)
        pyglet.app.run()
        status_conn.send({'status': 'completed'})
    except Exception as e:
        print(traceback.format_exc())
        status_conn.send({'status': 'error', 'error': str(e)})
    finally:
        try:
            cmd_conn.close()
            status_conn.close()
        except:
            pass