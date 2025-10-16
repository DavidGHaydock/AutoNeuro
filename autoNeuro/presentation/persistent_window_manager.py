"""
PersistentWindowManager: Modular presentation process for visual (and soon audio) experimental display.

Refactored:
- Presentation plan/state management is now handled by PresentationPlanExecutor.
- Drawing logic is separated into a PresentationRenderer.
- Feedback/events are standardized and sent via a unified channel.
- (Audio logic can be added to executor/renderer in next steps.)

Drop-in ready: preserves process/pipe interface and existing commands.
"""

import time
import traceback
from multiprocessing import Process, Pipe
from typing import Dict, Any, List, Optional, Callable
import pyglet
from pyglet.window import key
from io import BytesIO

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
        event_duration = current_event.get('duration', 1.5) # TODO change to set the event duration in the task design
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

class PersistentWindowManager:
    """
    Modular persistent window process.
    """
    def __init__(self, window_size, experiment_manager=None, logger=None):
        self.window_size = window_size
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("PersistentWindowManager")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("PersistentWindowManager requires a logger or experiment_manager.")

        self._window_process = None
        self._command_conn = None
        self._status_conn = None
        self._is_running = False
        self._last_status = 'idle'

    def start_persistent_window(self) -> bool:
        try:
            if self._is_running:
                self.logger.warning("Persistent window is already running")
                return True

            self.logger.info("Starting persistent window process...")
            cmd_parent, cmd_child = Pipe()
            status_parent, status_child = Pipe()
            self._command_conn = cmd_parent
            self._status_conn = status_parent
            self._window_process = Process(
                target=run_persistent_window_process,
                args=(cmd_child, status_child, self.window_size)
            )
            self._window_process.daemon = True
            self._window_process.start()
            timeout = 10.0
            start_time = time.time()
            while time.time() - start_time < timeout:
                if self._status_conn.poll():
                    status = self._status_conn.recv()
                    if status.get('status') == 'ready':
                        self._is_running = True
                        self.logger.info("Persistent window started successfully")
                        return True
                    elif status.get('status') == 'error':
                        error_msg = status.get('error', 'Unknown error')
                        self.logger.error(f"Persistent window failed to start: {error_msg}")
                        return False
            self.logger.error("Persistent window failed to start within timeout")
            return False
        except Exception as e:
            self.logger.error(f"Error starting persistent window: {str(e)}")
            self.logger.error(traceback.format_exc())
            return False

    def send_presentation_plan(self, presentation_plan: list) -> bool:
        try:
            if not self._is_running or not self._command_conn:
                self.logger.warning("Cannot send presentation plan: persistent window not running")
                return False
            if not self._command_conn.writable:
                self.logger.warning("Cannot send presentation plan: connection not writable")
                return False
            command_data = {
                'command': 'execute_presentation_plan',
                'data': presentation_plan,
                'timestamp': time.time()
            }
            self._command_conn.send(command_data)
            self.logger.info(f"Sent presentation plan with {len(presentation_plan)} events")
            return True
        except Exception as e:
            self.logger.error(f"Error sending presentation plan: {str(e)}")
            return False

    def get_presentation_status(self) -> str:
        try:
            if not self._is_running or not self._status_conn:
                return 'idle'
            if not self._window_process.is_alive():
                if self._window_process.exitcode == 0:
                    return 'completed'
                else:
                    return 'failed'
            if self._status_conn.poll():
                try:
                    status = self._status_conn.recv()
                    status_type = status.get('status', 'unknown')
                    if status_type in ['spacebar_pressed', 'quit_requested']:
                        return status_type
                    self._last_status = status_type
                    return status_type
                except EOFError:
                    self.logger.error("Status connection closed unexpectedly")
                    return 'failed'
                except Exception as e:
                    self.logger.error(f"Error receiving status: {str(e)}")
                    return 'failed'
            return self._last_status
        except Exception as e:
            self.logger.error(f"Error getting presentation status: {str(e)}")
            return 'error'

    def cleanup(self):
        try:
            self._is_running = False
            if self._command_conn and self._command_conn.writable:
                try:
                    self._command_conn.send({'command': 'shutdown'})
                except:
                    pass
            if self._window_process and self._window_process.is_alive():
                try:
                    self._window_process.terminate()
                    self._window_process.join(timeout=2.0)
                    if self._window_process.is_alive():
                        self._window_process.kill()
                except Exception as e:
                    self.logger.error(f"Error terminating window process: {str(e)}")
            if self._command_conn:
                try:
                    self._command_conn.close()
                except:
                    pass
            if self._status_conn:
                try:
                    self._status_conn.close()
                except:
                    pass
            self.logger.info("Persistent window cleanup completed")
        except Exception as e:
            self.logger.error(f"Error in cleanup: {str(e)}")

def run_persistent_window_process(cmd_conn, status_conn, window_size):
    """
    Process entry point for the persistent window, now using modularized plan execution and rendering.
    """
    try:
        # Window setup
        screens = pyglet.canvas.get_display().get_screens()
        screen_index = 0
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
        # Feedback callback for executor
        def send_feedback(feedback):
            feedback_buffer.append(feedback)
        executor = PresentationPlanExecutor(send_feedback=send_feedback)
        # State for key debounce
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
            elif symbol == 54:  # Key code for number 6
                if now - last_spacebar_time[0] < spacebar_debounce_interval:
                    return
                last_spacebar_time[0] = now
                status_conn.send({'status': 'spacebar_pressed'})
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