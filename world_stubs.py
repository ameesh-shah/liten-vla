"""
World Stubs for Plan Execution.

This module contains the world stub classes that provide different execution environments
"""

from PIL import Image
from typing import List
import vlm_hl.vlm_methods as vlmi
from utils.utils import bytestring_to_pil_image


class BaseWorldStub:
    """
    Abstract base class for all world execution environments.

    Provides common functionality for managing images, objects, and VLM/VLA interactions.
    Subclasses should implement the act and reset methods for their specific hardware.
    """

    def __init__(
        self,
        initial_image: Image = None,
        task_instruction: str = None
    ):
        self.subtask_frame_tuples = []
        self.eval_len = 0
        self.current_image = initial_image
        self.task_instruction = task_instruction
        self.refresh_objects(initial_image)

    def refresh_objects(self, update):
        """Update the list of manipulable objects from an image for usage during plan generation."""
        if update is not None:
            if self.task_instruction is None:
                task_instruction = "No task instruction provided."
            else:
                task_instruction = self.task_instruction
            self.manipulable_object_uids = vlmi.get_object_uids_from_scene(
                update, task_instruction, finetuning_tasks=self.finetuning_tasks
            )

    def ask_tf(self, question: str):
        """Ask a true/false question to the VLM."""
        answer = vlmi.evaluate_tf_question(question, self.current_image)
        if self.execution_trace is not None:
            self.execution_trace.record_reasoning(
                self.current_image, "ask_tf", question, answer
            )
        return answer

    def ask_mc(self, question: str, options: List[str]):
        """Ask a multiple choice question to the VLM and provide a list of options."""
        answer = vlmi.evaluate_mc_question(
            question, self.current_image, options_list=options
        )
        if self.execution_trace is not None:
            self.execution_trace.record_reasoning(
                self.current_image, "ask_mc", question, answer, options=options
            )
        return answer

    def ask_question(self, question: str, options: List[str] = None):
        if options is None:
            # If no options are provided, treat it as an open question
            return vlmi.evaluate_open_question(question, self.current_image)
        else:
            return vlmi.evaluate_mc_question(
                question, self.current_image, options_list=options
            )

    def act(self, command: str):
        """
        Use the VLA to execute a subtask command in the environment.
        This method should update the subtask_frame_tuples by adding a tuple of (command, image_frames).
        The image frames will correspond to the video of the VLA's execution of the command and should be a list of numpy.ndarray images.
        You should also update the current_image to be the final image (a PIL Image, not a numpy array) after executing the command.
        Upon action, you can optionally reset the arm's position
        """
        raise NotImplementedError(
            "act method not implemented in BaseWorldStub. Please implement in subclass."
        )

    def reset(self, new_task: str = None, keep_frames: bool = False):
        """
        Resets the world state captured in this class.
        This will reset the internal bookkeeping and invoke a method that resets the physical robot (which will need to be implemented in subclasses).
        This method will return the current image after physical reset.
        """
        if not keep_frames:
            self.subtask_frame_tuples = []
        if new_task is not None:
            self.task_instruction = new_task
        self.physical_reset()
        self.refresh_objects()
        return self.current_image

    def physical_reset(self):
        """
        Reset the arm's hardware position.
        This method should be implemented in subclasses to perform the actual hardware reset.
        This method should also update the current_image to reflect the reset state.
        """
        raise NotImplementedError(
            "physical_reset method not implemented in BaseWorldStub. Please implement in subclass."
        )
