"""
Refactored StimPresenter: Modularizes plan building, audio management, and feedback/event routing.

- Plan building is handled by PresentationPlanBuilder.
- Audio process management is encapsulated in AudioPlaybackManager.
- All feedback/event handling is routed through a unified interface.
- Visual and auditory logic is streamlined for easier future integration.
"""

import os
import time
import pyglet
from multiprocessing import Process, Pipe
from typing import Dict, Any, List, Optional, Callable
from presentation.feedback_handler import SimpleFeedbackHandler
from utils.error_handling import ErrorHandler
from io import BytesIO


class PresentationPlanBuilder:
    """
    Builds presentation plans for different task types.
    """

    def __init__(self, config):
        self.config = config

    def build(self, task: Dict[str, Any], instructions: str, timing: Dict[str, float]) -> List[Dict[str, Any]]:
        task_type = task.get('type', 'rest')
        if task_type == 'visual':
            return self._build_visual_plan(task, instructions, timing)
        elif task_type == 'auditory':
            return self._build_auditory_plan(task, instructions, timing)
        elif task_type == 'burn_in':
            return self._build_burn_in_plan(task, instructions, timing)
        else:
            return self._build_rest_plan(task, instructions, timing)

    def _build_visual_plan(self, task, instructions, timing):
        plan = []
        plan.append({'type': 'instructions', 'text': instructions, 'duration': timing['instruction_duration']})
        plan.append({'type': 'blank', 'duration': timing['pre_stimulus_buffer']})
        stimulus_files = task.get('stimulus_files', [])
        sequence = task.get('sequence', [])
        min_length = min(len(stimulus_files), len(sequence))
        for i in range(min_length):
            file_path = stimulus_files[i]
            stimulus_item = sequence[i]
            try:
                with open(file_path, 'rb') as f:
                    stimulus_data = f.read()
                plan.append({
                    'type': 'stimulus',
                    'stimulus_data': stimulus_data,
                    'stimulus_item': stimulus_item,
                    'index': i,
                    'total': min_length,
                    'duration': timing['stimulus_duration']
                })
            except Exception:
                plan.append({
                    'type': 'stimulus',
                    'stimulus_item': stimulus_item,
                    'index': i,
                    'total': min_length,
                    'duration': timing['stimulus_duration']
                })
            if i < min_length - 1:
                plan.append({'type': 'blank', 'duration': timing['isi_duration']})
        plan.append({'type': 'blank', 'duration': timing['post_stimulus_buffer']})
        plan.append({'type': 'done', 'text': 'Task completed!', 'duration': 1.0})
        return plan

    def _build_auditory_plan(self, task, instructions, timing):
        plan = []
        plan.append({'type': 'instructions', 'text': instructions, 'duration': timing['instruction_duration']})
        plan.append({'type': 'blank', 'duration': timing['pre_stimulus_buffer']})
        sequence = task.get('sequence', [])
        for i, word in enumerate(sequence):
            plan.append({'type': 'playing_audio', 'text': "", 'word': word, 'index': i, 'total': len(sequence), 'duration': timing['stimulus_duration']})
            if i < len(sequence) - 1:
                plan.append({'type': 'blank', 'duration': timing['isi_duration']})
        plan.append({'type': 'blank', 'duration': timing['post_stimulus_buffer']})
        plan.append({'type': 'done', 'text': 'Task completed!', 'duration': 1.0})
        return plan

    def _build_rest_plan(self, task, instructions, timing):
        duration = getattr(self.config, 'rest_duration', 30.0)
        return [{'type': 'rest', 'duration': duration, 'instructions': instructions}]

    def _build_burn_in_plan(self, task, instructions, timing):
        duration = getattr(self.config, 'burn_in_duration', 5.0)
        return [{'type': 'burn_in', 'duration': duration, 'text': instructions}]


class AudioPlaybackManager:
    """
    Handles launching and monitoring the audio playback process for auditory tasks.
    """
    def __init__(self, logger: Any):
        self.logger = logger
        self._audio_conn = None
        self._audio_process = None

    def start_audio(self, task: Dict[str, Any], timing: Dict[str, float]) -> bool:
        from multiprocessing import Pipe, Process
        parent_conn, child_conn = Pipe()
        self._audio_conn = parent_conn
        picklable_task_data = {
            k: task.get(k) for k in ['type', 'description', 'sequence', 'stimulus_files', 'task_id', 'variant_id']
        }
        picklable_task_data.update(timing)
        picklable_task_data['duration'] = task.get('duration', 90.0)
        self._audio_process = Process(
            target=run_audio_process_standalone,
            args=(child_conn, picklable_task_data)
        )
        self._audio_process.daemon = True
        self._audio_process.start()
        timeout = 10.0
        if self._audio_conn.poll(timeout=timeout):
            status = self._audio_conn.recv()
            if status.get('status') == 'started':
                self.logger.info("Audio playback process initialised successfully")
                return True
            else:
                self.logger.error(f"Audio playback failed to initialise: {status.get('error', 'Unknown error')}")
                return False
        else:
            self.logger.error("Audio playback process failed to initialise within timeout")
            return False

    def check_audio_status(self) -> str:
        if self._audio_conn and self._audio_conn.poll():
            status = self._audio_conn.recv()
            return status.get('status', 'unknown')
        if self._audio_process and not self._audio_process.is_alive():
            if self._audio_process.exitcode == 0:
                return 'completed'
            else:
                return 'failed'
        return 'running'

    def cleanup(self):
        if self._audio_process:
            try:
                if self._audio_process.is_alive():
                    self._audio_process.terminate()
                    self._audio_process.join(timeout=5.0)
                    if self._audio_process.is_alive():
                        self._audio_process.kill()
            except Exception as e:
                self.logger.error(f"Error terminating audio process: {str(e)}")
        if self._audio_conn:
            try:
                self._audio_conn.close()
            except Exception as e:
                self.logger.error(f"Error closing audio connection: {str(e)}")
        self._audio_conn = None
        self._audio_process = None

def run_audio_process_standalone(conn, task_data: Dict[str, Any]) -> None:
    """Standalone function to run audio playback in a separate process."""
    try:
        stimulus_files = task_data.get('stimulus_files', [])
        if not stimulus_files:
            conn.send({'status': 'failed', 'error': 'No stimulus files found in task'})
            return
        audio_bytes = []
        for file_path in stimulus_files:
            try:
                with open(file_path, 'rb') as f:
                    audio_bytes.append(f.read())
            except Exception as e:
                conn.send({'status': 'failed', 'error': f'Failed to load audio file: {e}'})
                return
        conn.send({'status': 'started'})
        _present_audio_only_standalone(task_data, audio_bytes)
        conn.send({'status': 'completed'})
    except Exception as e:
        conn.send({'status': 'failed', 'error': str(e)})
    finally:
        conn.close()

def _present_audio_only_standalone(task_data: Dict[str, Any], audio_bytes: List[bytes]) -> bool:
    try:
        import time
        from io import BytesIO
        from pyglet.window import key
        audio_method = 'pydub'
        instruction_duration = task_data.get('instruction_duration', 8.0)
        stimulus_duration = task_data.get('stimulus_duration', 1.5)
        isi_duration = task_data.get('isi_duration', 1.0)
        pre_stimulus_buffer = task_data.get('pre_stimulus_buffer', 3.0)
        post_stimulus_buffer = task_data.get('post_stimulus_buffer', 3.0)
        sequence = task_data.get('sequence', [])
        window = pyglet.window.Window(width=1, height=1, visible=False)
        task_start_time = time.time()
        task_duration = task_data.get('duration', 90.0)
        time.sleep(instruction_duration)
        time.sleep(pre_stimulus_buffer)
        for i, audio_data in enumerate(audio_bytes):
            if time.time() - task_start_time >= task_duration:
                break
            try:
                if audio_method == 'pydub':
                    from pydub import AudioSegment
                    from pydub.playback import play
                    audio_stream = BytesIO(audio_data)
                    audio_segment = AudioSegment.from_wav(audio_stream)
                    play(audio_segment)
                else:
                    audio_stream = BytesIO(audio_data)
                    sound = pyglet.media.load('_', file=audio_stream)
                    sound.play()
                start_time = time.time()
                while time.time() - start_time < stimulus_duration:
                    pyglet.clock.tick()
                    window.dispatch_events()
                    time.sleep(0.01)
                if audio_method not in ['pydub'] and i < len(audio_bytes) - 1:
                    time.sleep(isi_duration)
            except Exception as e:
                print(f"Error playing audio {i}: {str(e)}")
        time.sleep(post_stimulus_buffer)
        window.close()
        return True
    except Exception as e:
        print(f"Error in present_audio_only_standalone: {str(e)}")
        return False

class StimPresenter:
    """
    Modular StimPresenter: Orchestrates plan generation, feedback, and presentation logic.
    """

    def __init__(self, window_size=(800, 600), config=None, logger=None, experiment_manager=None, persistent_window_manager=None):
        self.window_size = window_size
        self.config = config
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("StimPresenter")
        elif logger is not None:
            self.logger = logger
        else:
            raise ValueError("StimPresenter requires a logger or experiment_manager.")
        self.error_handler = ErrorHandler(self.logger)
        self.pwm = persistent_window_manager
        self._feedback_handler = None

        # Extract default timings (can be overridden per-task)
        self.timing = self._extract_timing(config)
        self.plan_builder = PresentationPlanBuilder(config)
        self.audio_manager = AudioPlaybackManager(self.logger)

    def _extract_timing(self, config) -> Dict[str, float]:
        timing = dict(
            instruction_duration=8.0,
            stimulus_duration=1.5,
            isi_duration=1.0,
            pre_stimulus_buffer=3.0,
            post_stimulus_buffer=3.0,
        )
        if config and hasattr(config, 'stimulus_timing') and config.stimulus_timing:
            timing.update(config.stimulus_timing)
        return timing

    def present_task(self, task: Dict[str, Any]) -> bool:
        try:
            self.logger.info("Starting task presentation...")
            self.cleanup()
            task_type = task.get('type', 'rest')
            instructions = self._get_instructions(task_type, task)
            if task_type in ['visual', 'auditory']:
                self._feedback_handler = SimpleFeedbackHandler(
                    task_id=task.get('task_id', 'unknown'),
                    variant_id=task.get('variant_id', 'unknown')
                )
                self._feedback_handler.start_task()
            else:
                self._feedback_handler = None
            # Use per-task or config timings
            timing = self.timing.copy()
            # (Could allow per-task timing here)
            plan = self.plan_builder.build(task, instructions, timing)
            if task_type == "auditory":
                audio_success = self.audio_manager.start_audio(task, timing)
                if not audio_success:
                    return False
            return self.present_plan(plan)
        except Exception as e:
            self.logger.error(f"Error in present_task: {str(e)}")
            return False

    def _get_instructions(self, task_type: str, task: Dict[str, Any]) -> str:
        if task_type == 'rest':
            return "Please rest. Keep your eyes open and stay still."
        elif task_type == 'burn_in':
            return "Preparing experiment..."
        elif task_type == 'visual':
            return task.get('description', 'No instructions.')
        elif task_type == 'auditory':
            return task.get('description', 'No instructions.')
        return 'No instructions.'

    def present_plan(self, plan: list) -> bool:
        if not self.pwm:
            self.logger.error("Persistent window manager not available")
            return False
        self.logger.info(f"Presenting plan with {len(plan)} events")
        return self.pwm.send_presentation_plan(plan)

    def check_presentation_status(self) -> str:
        try:
            if self.pwm:
                window_status = self.pwm.get_presentation_status()
                if window_status in ['spacebar_pressed', 'quit_requested']:
                    return window_status
                if self.audio_manager and self.audio_manager._audio_process:
                    audio_status = self.audio_manager.check_audio_status()
                    if audio_status in ['completed', 'failed']:
                        return audio_status
                return window_status
            return 'idle'
        except Exception as e:
            self.logger.error(f"Error checking presentation status: {str(e)}")
            return 'failed'

    def cleanup(self):
        try:
            if self.audio_manager:
                self.audio_manager.cleanup()
            self._feedback_handler = None
        except Exception as e:
            self.logger.error(f"Error in cleanup: {str(e)}")