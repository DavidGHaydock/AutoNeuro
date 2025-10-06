"""
PersistentWindowManager: Manages a persistent window process that stays open throughout the experiment.

This module provides a persistent window that can display different states (burn-in, rest, task)
without creating/destroying windows for each task.
"""

import time
import traceback
from multiprocessing import Process, Pipe
from typing import Dict, Any, Optional, Tuple
import pyglet
from pyglet.window import key
from io import BytesIO

# from utils.logging_utils import LoggerSetup  # Remove this import if not used elsewhere


class PersistentWindowManager:

    """
    PersistentWindowManager requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self, window_size, config=None, experiment_manager=None):

        self.window_size = window_size
        self.config = config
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
        """Start persistent window process - called once at experiment start"""
        try:
            if self._is_running:
                self.logger.warning("Persistent window is already running")
                return True
            
            self.logger.info("Starting persistent window process...")
            
            # communication pipes
            cmd_parent, cmd_child = Pipe()
            status_parent, status_child = Pipe()
            
            self._command_conn = cmd_parent
            self._status_conn = status_parent
            
            # Start persistent window process
            self._window_process = Process(
                target=self._run_persistent_window,
                args=(cmd_child, status_child, self.window_size)
            )
            self._window_process.daemon = True
            self._window_process.start()
            
            # Wait for window to be ready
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
        """Send a complete presentation plan to the persistent window"""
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
        """Get the current presentation status from the persistent window"""
        try:
            if not self._is_running or not self._status_conn:
                return 'idle'
            
            # Check if process is still alive
            if not self._window_process.is_alive():
                if self._window_process.exitcode == 0:
                    return 'completed'
                else:
                    # TODO: IS this why audio is showing failed?
                    return 'failed'
            
            # Check for any status updates
            if self._status_conn.poll():
                try:
                    status = self._status_conn.recv()
                    status_type = status.get('status', 'unknown')
                    
                    # For spacebar and quit signals, return immediately and don't store as last_status
                    # This ensures they are consumed and not repeated
                    if status_type in ['spacebar_pressed', 'quit_requested']:
                        return status_type
                    
                    # For other statuses, store as last status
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
        """Clean up persistent window resources"""
        try:
            self._is_running = False
            
            # Send shutdown command
            if self._command_conn and self._command_conn.writable:
                try:
                    self._command_conn.send({'command': 'shutdown'})
                except:
                    pass
            
            # Terminate process
            if self._window_process and self._window_process.is_alive():
                try:
                    self._window_process.terminate()
                    self._window_process.join(timeout=2.0)
                    if self._window_process.is_alive():
                        self._window_process.kill()
                except Exception as e:
                    self.logger.error(f"Error terminating window process: {str(e)}")
            
            # Close connections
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




    def _run_persistent_window(self, cmd_conn, status_conn, window_size):
        """Persistent window process that handles all display states"""
        try:
            self.logger.info("Persistent window process starting...")
            self.logger.info(f"Window size: {window_size}")
            
            # Store connections as instance variables
            self._cmd_conn = cmd_conn
            self._status_conn = status_conn
            
            # Add debugging for connection status
            self.logger.info(f"Command connection readable: {cmd_conn.readable}")
            self.logger.info(f"Status connection writable: {status_conn.writable}")
            
            self.logger.info("About to create window...")
            
            # Create window once
            self.logger.info("Creating pyglet window...")
            
            # Get available screens
            screens = pyglet.canvas.get_display().get_screens()
            self.logger.info(f"Available screens: {len(screens)}")
            for i, screen in enumerate(screens):
                self.logger.info(f"Screen {i}: {screen.width}x{screen.height} at ({screen.x}, {screen.y})")
            
            # CHOOSE SCREEN
            screen_index = 0  # 0 = primary screen, 1 = secondary
            if screen_index < len(screens):
                selected_screen = screens[screen_index]
                self.logger.info(f"Using screen {screen_index}: {selected_screen.width}x{selected_screen.height}")
            else:
                selected_screen = screens[0]  # Fallback to primary screen
                self.logger.info(f"Screen {screen_index} not available, using primary screen")
            
            window = pyglet.window.Window(
                width=window_size[0],
                height=window_size[1],
                caption='Experiment Window',
                resizable=False,
                vsync=True,
                fullscreen=False,
                screen=selected_screen
            )
            self.logger.info("Window created successfully")
            
            # Set up window handlers
            self.logger.info("Setting up window handlers...")
            window.push_handlers(self)
            self.logger.info("Window handlers set up successfully")
            
            # Initialize display state
            self.logger.info("Initializing display state...")
            self._current_state = 'idle'
            self._current_data = None
            self._window = window

            self._presentation_plan = None
            self._current_plan_index = 0
            self._plan_start_time = None
            self._executing_plan = False
            
            # Add spacebar debouncing
            self._last_spacebar_time = 0
            self._spacebar_debounce_interval = 0.2  # 200ms debounce
            
            self.logger.info("Sending ready status to parent...")
            self._status_conn.send({'status': 'ready'})
            self.logger.info("Persistent window ready")
            self.logger.info("Entering main event loop...")
            
            # Main event loop
            loop_count = 0
            while True:
                loop_count += 1
                if loop_count % 10000 == 0:  # Log every 10000 iterations (much less frequent)
                    self.logger.debug(f"Event loop iteration {loop_count}, current state: {self._current_state}")
                
                # Check for commands from task processes
                if self._cmd_conn.poll():
                    try:
                        command = self._cmd_conn.recv()
                        self.logger.debug(f"Received command: {command.get('command')}")
                        
                        if command.get('command') == 'shutdown':
                            self.logger.info("Received shutdown command")
                            break
                        
                        self._handle_display_command(command)
                    except EOFError:
                        self.logger.info("Command connection closed")
                        break
                    except Exception as e:
                        self.logger.error(f"Error handling command: {str(e)}")
                
                if self._executing_plan:
                    self._execute_presentation_plan_step()
                
                if hasattr(self, '_last_state_log') and time.time() - self._last_state_log > 30.0:
                    self.logger.debug(f"Current state: {self._current_state}, executing plan: {self._executing_plan}")
                    self._last_state_log = time.time()
                elif not hasattr(self, '_last_state_log'):
                    self._last_state_log = time.time()
                
                # Handle window events
                pyglet.clock.tick()
                window.dispatch_events()
                window.dispatch_event('on_draw')
                window.flip()
                time.sleep(0.01)
            
            # Cleanup
            window.close()
            self._status_conn.send({'status': 'completed'})
            
        except Exception as e:
            self.logger.error(f"Error in persistent window process: {str(e)}")
            self.logger.error(traceback.format_exc())
            status_conn.send({'status': 'error', 'error': str(e)})
        finally:
            try:
                cmd_conn.close()
                status_conn.close()
            except:
                pass

    def _handle_display_command(self, command: Dict[str, Any]):
        """Handle display commands from task processes"""
        try:
            cmd_type = command.get('command')
            data = command.get('data')
            
            self.logger.debug(f"Handling command: {cmd_type}")
            
            if cmd_type == 'execute_presentation_plan':
                self._start_presentation_plan(data)
                
            else:
                self.logger.warning(f"Unknown command: {cmd_type}")
                
        except Exception as e:
            self.logger.error(f"Error handling display command: {str(e)}")

    def on_draw(self):
        """Handle drawing based on current state"""
        if not self._window:
            return
            
        self._window.clear()
        
        if self._current_state == 'burn_in':
            self._draw_text("Preparing experiment...", font_size=24)
            
        elif self._current_state == 'rest':
            instructions = self._current_data.get('instructions', 'Please rest') if self._current_data else 'Please rest'
            self._draw_text(instructions, font_size=32)
            
        elif self._current_state == 'instructions':
            text = self._current_data.get('text', 'No instructions') if self._current_data else 'No instructions'
            self._draw_text(text, font_size=32)
            
        elif self._current_state == 'stimulus_presentation':
            self._draw_text("Task in progress...", font_size=24)
            
        elif self._current_state == 'stimulus':
            if self._current_data and self._current_data.get('stimulus_data'):
                # Display the actual stimulus image
                try:
                    stimulus_data = self._current_data.get('stimulus_data')
                    if not stimulus_data:
                        raise ValueError("No stimulus data available")
                    
                    image_stream = BytesIO(stimulus_data)
                    image = pyglet.image.load('_', file=image_stream)
                    sprite = pyglet.sprite.Sprite(image)
                    sprite.x = (self._window.width - sprite.width) // 2
                    sprite.y = (self._window.height - sprite.height) // 2
                    sprite.draw()
                except Exception as e:
                    self.logger.warning(f"Error displaying stimulus: {str(e)} - continuing with experiment")
                    self.logger.debug(f"Stimulus data length: {len(stimulus_data) if stimulus_data else 'None'}")
                    self._draw_text("Error displaying stimulus", font_size=32)
            else:
                # Fallback text display
                if self._current_data:
                    index = self._current_data.get('index', 0)
                    total = self._current_data.get('total', 1)
                    stimulus_item = self._current_data.get('stimulus_item', '')
                    if stimulus_item:
                        self._draw_text(f"{stimulus_item}", font_size=48)
                    else:
                        self._draw_text(f"Stimulus {index + 1}/{total}", font_size=32)
                else:
                    self._draw_text("Presenting stimulus...", font_size=32)
                
        elif self._current_state == 'task_loaded':
            self._draw_text("Task loaded, ready to start...", font_size=24)
            
        elif self._current_state == 'playing_audio':
            # For auditory tasks, show playing audio with interactive feedback
            if self._current_data:
                text = self._current_data.get('text', 'Playing audio...\n\nPress 6 to respond')
                self._draw_text(text, font_size=28)
            else:
                self._draw_text("Playing audio...\n\nPress 6 to respond", font_size=32)
                 
        elif self._current_state == 'blank':
            # Show blank screen
            pass
            
        elif self._current_state == 'done':
            text = self._current_data.get('text', 'Task completed!') if self._current_data else 'Task completed!'
            self._draw_text(text, font_size=32)
            
        else:  # idle or unknown state
            self.logger.debug(f"Drawing unknown state: {self._current_state}")
            self._draw_text("Waiting...", font_size=24)

    def _draw_text(self, text: str, font_size: int = 36):
        """Draw text centered on the window"""
        if not self._window:
            return

        try:
            # Create a temporary label to measure text dimensions
            temp_label = pyglet.text.Label(
                text,
                font_name='Arial',
                font_size=font_size,
                color=(255, 255, 255, 255),
                width=self._window.width - 200,
                multiline=True,
                align='center'
            )
            
            # Calculate exact center position
            center_x = self._window.width // 2
            center_y = self._window.height // 2
            
            # Debug: log the positioning
            self.logger.debug(f"Window size: {self._window.width}x{self._window.height}, Center: ({center_x}, {center_y})")
            
            # Create the actual label with calculated position
            label = pyglet.text.Label(
                text,
                font_name='Arial',
                font_size=font_size,
                color=(255, 255, 255, 255),
                x=center_x,
                y=center_y,
                anchor_x='center',
                anchor_y='center',
                width=self._window.width - 200,
                multiline=True,
                align='center'
            )
            label.draw()
        except Exception as e:
            # Fallback to the original method if Label fails
            self.logger.warning(f"Label drawing failed, using fallback: {e}")
            document = pyglet.text.document.UnformattedDocument(text)
            document.set_style(0, len(text), {
                'font_name': 'Arial',
                'align': 'center',
                'font_size': 16,
                'color': (255, 255, 255, 255)
            })

            layout = pyglet.text.layout.TextLayout(
                document,
                width=self._window.width - 500,
                multiline=True,
                wrap_lines=True
            )

            layout.x = (self._window.width / 2) - 600
            layout.y = self._window.height / 2
            layout.draw()

    def on_key_press(self, symbol, modifiers=None):
        """Handle key presses in the persistent window"""
        print(f"*** KEY PRESSED: {symbol} ***")  # Direct print for debugging
        if symbol == key.Q:
            self.logger.info("Q key pressed in persistent window - initiating quit")
            # Send quit signal to main application
            if hasattr(self, '_status_conn') and self._status_conn:
                try:
                    self._status_conn.send({'status': 'quit_requested'})
                except Exception as e:
                    self.logger.error(f"Failed to send quit signal: {e}")
            # Also try to close the window
            if hasattr(self, '_window') and self._window:
                self._window.close()
        elif symbol == 54:  # Key code for number 6
            # Add debouncing to prevent multiple button signals
            current_time = time.time()
            if current_time - self._last_spacebar_time < self._spacebar_debounce_interval:
                print(f"*** BUTTON 6 IGNORED (debounced) - Current state: {getattr(self, '_current_state', 'unknown')} ***")  # Direct print for debugging
                return  # Ignore this button press
            
            self._last_spacebar_time = current_time
            
            # Simplified button 6 handling - just log and send
            print(f"*** BUTTON 6 PRESSED IN WINDOW PROCESS - Current state: {getattr(self, '_current_state', 'unknown')} ***")  # Direct print for debugging
            self.logger.info("NUMBER 6 key pressed in persistent window - sending button status")
            # Send button signal to main application (similar to quit_requested)
            if hasattr(self, '_status_conn') and self._status_conn:
                try:
                    self._status_conn.send({'status': 'spacebar_pressed'})  # Keep same status name for compatibility
                    self.logger.info("Button 6 signal sent successfully")
                    print("*** BUTTON 6 SIGNAL SENT SUCCESSFULLY ***")  # Direct print for debugging
                except Exception as e:
                    self.logger.error(f"Failed to send button 6 signal: {e}")
                    print(f"*** FAILED TO SEND BUTTON 6 SIGNAL: {e} ***")  # Direct print for debugging
            else:
                self.logger.error("No status connection available for button 6 signal")
                print("*** NO STATUS CONNECTION AVAILABLE ***")  # Direct print for debugging

    def _start_presentation_plan(self, presentation_plan: list):
        """Start executing a presentation plan"""
        try:
            self.logger.info(f"Starting presentation plan with {len(presentation_plan)} events")
            
            self._presentation_plan = presentation_plan
            self._current_plan_index = 0
            self._plan_start_time = time.time()
            self._executing_plan = True
            
            # Send status update
            self._status_conn.send({'status': 'running'})
            
            # Start with the first event
            if self._presentation_plan:
                self._execute_current_plan_event()
                
        except Exception as e:
            self.logger.error(f"Error starting presentation plan: {str(e)}")

    def _execute_presentation_plan_step(self):
        """Execute the current step of the presentation plan"""
        try:
            if not self._executing_plan or not self._presentation_plan:
                return
            
            if self._current_plan_index >= len(self._presentation_plan):
                # Plan completed
                self._executing_plan = False
                self._current_state = 'idle'
                self._current_data = None
                
                # Send completion status
                self._status_conn.send({'status': 'completed'})
                
                self.logger.info("Presentation plan completed")
                return
            
            # Defensive check to prevent index errors
            if self._current_plan_index >= len(self._presentation_plan):
                self.logger.warning(f"Plan index {self._current_plan_index} exceeds plan length {len(self._presentation_plan)} - continuing with next plan")
                # Don't stop the experiment, just move to next plan or continue
                return
            
            current_event = self._presentation_plan[self._current_plan_index]
            event_duration = current_event.get('duration', 1.5)
            
            elapsed_time = time.time() - self._plan_start_time
            expected_end_time = sum(event.get('duration', 1.0) for event in self._presentation_plan[:self._current_plan_index + 1])
            
            if elapsed_time >= expected_end_time:
                # Move to next event
                current_event_type = current_event.get('type', 'unknown')
                self.logger.info(f"Moving from {current_event_type} event (duration {event_duration}s) to next event after {elapsed_time:.2f}s")
                self._current_plan_index += 1
                if self._current_plan_index < len(self._presentation_plan):
                    self._execute_current_plan_event()
                    
        except Exception as e:
            self.logger.error(f"Error executing presentation plan step: {str(e)}")

    def _execute_current_plan_event(self):
        """Execute the current event in the presentation plan"""
        try:
            if not self._presentation_plan or self._current_plan_index >= len(self._presentation_plan):
                return
            
            # Additional defensive check
            if self._current_plan_index < 0 or self._current_plan_index >= len(self._presentation_plan):
                self.logger.warning(f"Invalid plan index {self._current_plan_index} for plan length {len(self._presentation_plan)} - skipping this event")
                return
            
            event = self._presentation_plan[self._current_plan_index]
            event_type = event.get('type', 'unknown')
            
            self.logger.debug(f"Executing plan event {self._current_plan_index + 1}/{len(self._presentation_plan)}: {event_type}")
            
            if event_type == 'instructions':
                self._current_state = 'instructions'
                self._current_data = {'text': event.get('text', 'No instructions')}
                
            elif event_type == 'rest':
                self._current_state = 'rest'
                self._current_data = {'instructions': event.get('instructions', 'Please rest')}
                
            elif event_type == 'burn_in':
                self._current_state = 'burn_in'
                self._current_data = {'text': event.get('text', 'Preparing experiment...')}
                
            elif event_type == 'blank':
                self._current_state = 'blank'
                self._current_data = None
                
            elif event_type == 'stimulus':
                self._current_state = 'stimulus'
                self._current_data = {
                    'stimulus_data': event.get('stimulus_data'),
                    'stimulus_item': event.get('stimulus_item', ''),
                    'index': event.get('index', 0),
                    'total': event.get('total', 1)
                }
                
            elif event_type == 'playing_audio':
                self._current_state = 'playing_audio'
                self._current_data = {
                    'text': event.get('text', 'Playing audio...'),
                    'word': event.get('word', ''),
                    'index': event.get('index', 0),
                    'total': event.get('total', 1)
                }
                # Debug logging
                duration = event.get('duration', 1.0)
                self.logger.info(f"Setting playing_audio state for word {event.get('index', 0)+1}/{event.get('total', 1)} with duration {duration}s")
                
            elif event_type == 'done':
                self._current_state = 'done'
                self._current_data = {'text': event.get('text', 'Task completed!')}
                
            else:
                self.logger.warning(f"Unknown plan event type: {event_type}")
                self._current_state = 'unknown'
                self._current_data = None
                
        except Exception as e:
            self.logger.error(f"Error executing current plan event: {str(e)}") 