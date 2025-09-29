import os
from PIL import Image
from enum import Enum
from pydantic import BaseModel
from openai import OpenAI
import base64
from io import BytesIO
import cv2
from ica.reasoning_ica import ReasoningICADir, TaskICADir

with open("utils/openaikey.txt", "r") as file:
    openaikey = file.readline()

# Initialize OpenAI client
oaiclient = OpenAI(
    api_key=openaikey,
)

openai_vision_model = "gpt-5-mini-2025-08-07"  # For image-related tasks
openai_text_model = "gpt-5-mini-2025-08-07"  # For text-only tasks
openai_reasoning_model = "gpt-5-2025-08-07"

ica_model = openai_reasoning_model
vision_model = openai_vision_model
text_model = openai_text_model

token_usage = 0


class LLMStats(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class TFAnswer(BaseModel):
    answer: bool


def format_obj_list(objects_list):
    """
    Given a list of objects, format them into a string that can be used in the prompt.
    """
    if objects_list is None:
        return ""
    formatted_obj_list = ""
    for obj in objects_list:
        formatted_obj_list += f"{obj}, "
    return formatted_obj_list[:-2]

def get_hardware_specific_instruction_space():
    """
    Load the instruction space details from a text file for your task and hardware setup.
    We've provided an example for the DROID setup here.
    You should modify this function for your own setup and hardware.
    """
    with open("vlm_hl/prompts/plan_reasoning/droid_specific_instruction_space.txt", "r") as f:
        sp_instruction_space = f.readlines()
    return format_obj_list(sp_instruction_space)

def vlm_call_with_image(
    image: Image.Image, prompt: str, model: str = vision_model, tf: bool = False
):
    """
    Calls the OpenAI API with an image and a prompt, returning the response.
    """
    image_b64 = encode_image_to_base64(image)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{image_b64}",
                },
            ],
        }
    ]
    if tf:
        response = oaiclient.responses.parse(
            model=model,
            input=messages,
            text_format=TFAnswer,
        )
        return response.output_parsed.answer
    else:
        response = oaiclient.responses.create(model=model, input=messages)
        vlm_response = response.output_text.strip()
        return vlm_response


def vlm_call_with_text(prompt: str, model: str = text_model, tf: bool = False):
    """
    Calls the OpenAI API with a text prompt, returning the response.
    """
    if tf:
        response = oaiclient.responses.parse(
            model=model,
            input=prompt,
            text_format=TFAnswer,
        )
        return response.output_parsed.answer
    else:
        response = oaiclient.responses.create(
            model=model, input=[{"role": "user", "content": prompt}]
        )
        vlm_response = response.output_text.strip()
        return vlm_response


def encode_image_to_base64(image: Image.Image):
    buffered = BytesIO()
    image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def evaluate_tf_question(question, image):
    print("Asking VLM the following question: ", question)
    with open("vlm_hl/prompts/plan_reasoning/evaluate_tf_question.txt", "r") as file:
        prompt = file.read().format(question=question)
    response = vlm_call_with_image(image, prompt, tf=True)
    print("VLM response: ", response)
    return response


def evaluate_mc_question(question, image, options_list):
    """
    Given a single multiple choice question, evaluate the question and return an option from the multiple choice list.
    """
    print("Asking VLM the following question: ", question)
    with open("vlm_hl/prompts/plan_reasoning/evaluate_mc_question.txt", "r") as file:
        prompt = file.read()
    prompt = prompt.format(question=question, options=format_obj_list(options_list))
    image_b64 = encode_image_to_base64(image)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{image_b64}",
                },
            ],
        }
    ]
    OptionsEnum = Enum("Options", options_list)

    class MCOptions(BaseModel):
        selection: OptionsEnum

    response = oaiclient.responses.parse(
        model=text_model,
        input=messages,
        text_format=MCOptions,
    )
    print("VLM response: ", response.output_parsed.selection.name)
    return response.output_parsed.selection.name


def evaluate_open_question(question, image):
    print("Asking VLM the following question: ", question)
    with open(
        "vlm_hl/prompts/plan_reasoning/evaluate_open_question.txt", "r"
    ) as file:
        prompt = file.read().format(question=question)
    response = vlm_call_with_image(image, prompt)
    print("VLM response: ", response)
    return response


class ObjectUids(BaseModel):
    object_uids: list[str]


def get_object_uids_from_scene(
    current_image: Image, task_instruction: str
):
    """
    Given an image, query a VLM to identify objects in the image and output a list of objects.
    """
    with open("vlm_hl/prompts/plan_reasoning/generate_uids.txt", "r") as file:
        prompt = file.read()
    prompt = prompt.format(
        instruction=task_instruction
    )
    # now, get the response from the VLM
    image_b64 = encode_image_to_base64(current_image)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{image_b64}",
                },
            ],
        }
    ]
    response = oaiclient.responses.parse(
        model=vision_model,
        input=messages,
        text_format=ObjectUids,
    )
    print("Identified objects from scene: ", response.output_parsed.object_uids)
    return response.output_parsed.object_uids

def extract_frames(video_path, frame_rate=10):
    """
    Extract frames from a video.
    Always includes the first and last frame, plus every `frame_rate`th frame.
    Returns a list of base64-encoded JPEG strings.
    """
    cap = cv2.VideoCapture(str(video_path))
    frames_b64 = []
    count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Save first, every `frame_rate`th, and last frame
        if count == 0 or count % frame_rate == 0 or count == total_frames - 1:
            _, buffer = cv2.imencode(".jpg", frame)
            frame_b64 = base64.b64encode(buffer).decode("utf-8")
            frames_b64.append(frame_b64)

        count += 1

    cap.release()
    return frames_b64


def extract_frames_from_list(frame_list, frame_rate=10):
    """
    Extract frames from a list of numpy array images.
    Always includes the first and last frame, plus every `frame_rate`th frame.
    Returns a list of base64-encoded JPEG strings.
    """
    frames_b64 = []
    total_frames = len(frame_list)
    for count, frame in enumerate(frame_list):
        if count == 0 or count % frame_rate == 0 or count == total_frames - 1:
            _, buffer = cv2.imencode(".jpg", frame)
            frame_b64 = base64.b64encode(buffer).decode("utf-8")
            frames_b64.append(frame_b64)
    return frames_b64


def generate_reflexion_feedback(
    overall_instruction, subtasks, attempt_video_frames, frame_rate=20
):
    """
    Using a video trajectory for an unsuccessful attempt, ask for reflexion-style feedback for use in future attempts.
    """
    frames_b64 = extract_frames_from_list(attempt_video_frames, frame_rate=frame_rate)
    with open(
        "vlm_hl/prompts/assessment/reflexion_feedback.txt", "r", encoding="utf-8"
    ) as f:
        prompt = f.read().format(
            overall_task=overall_instruction, subtask_instructions=subtasks
        )
    content = [{"type": "input_text", "text": prompt}]
    content.extend(
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"}
        for b64 in frames_b64
    )
    messages = [{"role": "user", "content": content}]
    response = oaiclient.responses.create(
        model=ica_model,
        input=messages,
    )
    return response.output_text.strip()


def build_reasoning_tuple_subdir(
    overall_task_idx: int, attempt_idx: int, icadir: ReasoningICADir
):
    """
    Build an OpenAI API message structure for a robot attempt directory using ReasoningICADir.
    """
    att_pre = f"VLA_ATTEMPT_{overall_task_idx}_{attempt_idx}"

    # Load images
    reasoning_tuple_dir = icadir.get_reasoning_tuple()
    initial_image = reasoning_tuple_dir["image0"]
    task = reasoning_tuple_dir["task"]
    success = reasoning_tuple_dir["success"]
    whathappened = reasoning_tuple_dir["whathappened"]
    reasoning = reasoning_tuple_dir["reasoning"]

    # Build message content
    content = [
        {"type": "input_text", "text": f"`[{att_pre}]`:"},
        {"type": "input_text", "text": f"`[{att_pre}_INITIAL_IMAGE]`:"},
        {
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{encode_image_to_base64(initial_image)}",
        },
        {
            "type": "input_text",
            "text": f"`[VLA_INSTRUCTION {overall_task_idx}_{attempt_idx}]`: {task}",
        },
        {
            "type": "input_text",
            "text": f"`[{att_pre}_SUCCESS]`: {success}",
        },
    ]
    if whathappened is not None:
        content.append(
            {
                "type": "input_text",
                "text": f"`[{att_pre}_WHAT_HAPPENED]`: {whathappened}",
            }
        )
    content.append(
        {"type": "input_text", "text": f"`[{att_pre}_REASONING]`: {reasoning}"}
    )

    user_msg = {"role": "user", "content": content}
    return user_msg


def build_top_level_reasoning_tuple(tlicadir: TaskICADir, overall_task_idx: int):
    exec_pre = f"EXECUTION_{overall_task_idx}"

    # Load images
    task_tuple_dict = tlicadir.get_task_tuple()
    initial_image = task_tuple_dict["image0"]
    final_image = task_tuple_dict["image1"]
    overall_task = task_tuple_dict["task"]
    success = task_tuple_dict["success"]
    assessment = task_tuple_dict["assessment"]
    subtask_ica_dirs = task_tuple_dict["subtasks"]

    # build subtask messages
    subtask_attempt_messages = build_multi_reasoning_tuples(
        subtask_ica_dirs, overall_task_idx
    )

    # Build message content
    content = [
        {"type": "input_text", "text": f"`[{exec_pre}]`:"},
        {"type": "input_text", "text": f"`[{exec_pre}_INITIAL_IMAGE]`:"},
        {
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{encode_image_to_base64(initial_image)}",
        },
        {
            "type": "input_text",
            "text": f"`[OVERALL TASK {overall_task_idx}]`: {overall_task}",
        },
        {"type": "input_text", "text": f"`[{exec_pre}_FINAL_IMAGE]`:"},
        {
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{encode_image_to_base64(final_image)}",
        },
        {
            "type": "input_text",
            "text": f"`[SUCCESS {overall_task_idx}]`: {success}",
        },
        {
            "type": "input_text",
            "text": f"`[ASSESSMENT {overall_task_idx}]`: {assessment}",
        },
    ]

    top_lvl_msg = {"role": "user", "content": content}
    user_msgs = [top_lvl_msg] + subtask_attempt_messages
    return user_msgs


def build_multi_reasoning_tuples(icadirs: list[ReasoningICADir], overall_task_idx: int):
    """
    Build a combined OpenAI API message structure for multiple robot attempts.

    Args:
        icadirs (list[ReasoningICADir]): List of ReasoningICADir instances.
    Returns:
        messages (list[dict]): A list suitable for OpenAI's Responses API.
    """
    messages = []
    for idx, icadir in enumerate(icadirs):
        messages.append(build_reasoning_tuple_subdir(overall_task_idx, idx, icadir))
    return messages


def build_multi_task_tuples(taskicadirs: list[TaskICADir]):
    """
    Build a combined OpenAI API message structure for multiple robot attempts.

    Args:
        icadirs (list[ReasoningICADir]): List of ReasoningICADir instances.
    Returns:
        messages (list[dict]): A list suitable for OpenAI's Responses API.
    """
    messages = []
    for idx, icadir in enumerate(taskicadirs):
        messages.extend(build_top_level_reasoning_tuple(icadir, idx))
    return messages


def build_positive_icl_examples(icl_tuples: list):
    """
    Build a combined OpenAI API message structure for positive ICL examples.

    Args:
        icl_tuples (list): List of ICL tuples.
    Returns:
        messages (list[dict]): A list suitable for OpenAI's Responses API.
    """
    messages = []
    for idx, (image, task) in enumerate(icl_tuples):
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"`[INSTRUCTION_{idx}_INITIAL_IMAGE]`:",
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{encode_image_to_base64(image)}",
                    },
                    {"type": "input_text", "text": f"`[INSTRUCTION_{idx}]`: {task}"},
                ],
            }
        )
    return messages


def build_ablation_examples(ablation_tuples: list):
    """
    Build a combined OpenAI API message structure for positive ICL examples.

    Args:
        icl_tuples (list): List of ICL tuples.
    Returns:
        messages (list[dict]): A list suitable for OpenAI's Responses API.
    """
    messages = []
    for idx, (image, task, success) in enumerate(ablation_tuples):
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"`[ATTEMPT_{idx}_INITIAL_IMAGE]`:",
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{encode_image_to_base64(image)}",
                    },
                    {"type": "input_text", "text": f"`[INSTRUCTION {idx}]`: {task}"},
                    {
                        "type": "input_text",
                        "text": f"`[ATTEMPT_{idx}_SUCCESS]`: {success}",
                    },
                ],
            }
        )
    return messages


def build_who_ablation_examples(ablation_tuples: list):
    """
    Build a combined OpenAI API message structure for positive ICL examples.

    Args:
        icl_tuples (list): List of ICL tuples.
    Returns:
        messages (list[dict]): A list suitable for OpenAI's Responses API.
    """
    messages = []
    for idx, (image, task, success, whathappened) in enumerate(ablation_tuples):
        if whathappened is None:
            whathappened = "N/A"
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"`[ATTEMPT_{idx}_INITIAL_IMAGE]`:",
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{encode_image_to_base64(image)}",
                    },
                    {"type": "input_text", "text": f"`[INSTRUCTION {idx}]`: {task}"},
                    {
                        "type": "input_text",
                        "text": f"`[ATTEMPT_{idx}_SUCCESS]`: {success}",
                    },
                    {
                        "type": "input_text",
                        "text": f"`[ATTEMPT_{idx}_WHAT_HAPPENED]`: {whathappened}",
                    },
                ],
            }
        )
    return messages


def build_reflexion_examples(reflexion_tuples: list):
    """
    Build a combined OpenAI API message structure for reflexion-style examples.

    Args:
        icl_tuples (list): List of ICL tuples.
    Returns:
        messages (list[dict]): A list suitable for OpenAI's Responses API.
    """
    messages = []
    for idx, (image, task, reflection) in enumerate(reflexion_tuples):
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"`[INSTRUCTION_{idx}_INITIAL_IMAGE]`:",
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{encode_image_to_base64(image)}",
                    },
                    {"type": "input_text", "text": f"`[INSTRUCTION_{idx}]`: {task}"},
                    {
                        "type": "input_text",
                        "text": f"`[REFLECTION_{idx}]`: {reflection}",
                    },
                ],
            }
        )
    return messages


def generate_program_with_reflexion_baseline(
    initial_image: Image,
    task_description: str,
    object_uids: list[str],
    reflexion_tuples: list = None,
    llm_stats: LLMStats = LLMStats(),
):
    reflexion_tuples = [] if reflexion_tuples is None else reflexion_tuples
    with open(
        "vlm_hl/prompts/plan_reasoning/pizerofive_droid_instruction_space.txt", "r", encoding="utf-8"
    ) as f:
        instruction_space = f.read()
    if len(reflexion_tuples) > 0:
        with open(
            "vlm_hl/prompts/plan_reasoning/reflexion_examples_card.txt",
            "r",
            encoding="utf-8",
        ) as f:
            icl_examples_card = f.read()
    else:
        icl_examples_card = ""
    with open(
        "vlm_hl/prompts/plan_reasoning/generate_program_with_context.txt",
        "r",
        encoding="utf-8",
    ) as f:
        unformatted_system_msg = f.read()
    formatted_system_msg = unformatted_system_msg.format(
        instruction_space=instruction_space, ica_examples_card=icl_examples_card
    )
    system_msg = {"role": "system", "content": formatted_system_msg}

    # DROID-specific instruction provision
    content = []
    with open(
        "vlm_hl/prompts/plan_reasoning/format_task.txt", "r", encoding="utf-8"
    ) as f:
        unformatted_task_prompt = f.read()
    sp_instruction_addendum = get_hardware_specific_instruction_space()
    formatted_prompt = unformatted_task_prompt.format(
        task_instruction=task_description,
        initial_manipulable_objects=format_obj_list(object_uids),
        sp_instruction_addendum=sp_instruction_addendum,
    )
    content.append({"type": "input_text", "text": formatted_prompt})

    enc_image = encode_image_to_base64(initial_image)
    content.append({"type": "input_text", "text": "`[INITIAL_ENVIRONMENT_IMAGE]`:"})
    content.append(
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{enc_image}"}
    )
    prev_attempt_messages = []
    if len(reflexion_tuples) > 0:
        prev_attempt_messages = build_reflexion_examples(reflexion_tuples)

    messages = [
        system_msg,
        *prev_attempt_messages,  # one user message per attempt
        {
            "role": "user",
            "content": content,
        },  # top-level prompt command + initial image
    ]

    response = oaiclient.responses.parse(
        model=ica_model,
        input=messages,
        text_format=VLAPlanProgram,
    )
    llm_stats.input_tokens += response.usage.input_tokens
    llm_stats.output_tokens += response.usage.output_tokens
    formatted_code = (
        response.output_parsed.python_code.strip("`").replace("python", "").strip()
    )
    return formatted_code, response.output_parsed.reasoning


def generate_program_with_icl_baseline(
    initial_image: Image,
    task_description: str,
    object_uids: list[str],
    icl_tuples: list = None,
    llm_stats: LLMStats = LLMStats(),
):
    icl_tuples = [] if icl_tuples is None else icl_tuples
    with open(
        "vlm_hl/prompts/plan_reasoning/pizerofive_droid_instruction_space.txt", "r", encoding="utf-8"
    ) as f:
        instruction_space = f.read()
    if len(icl_tuples) > 0:
        with open(
            "vlm_hl/prompts/plan_reasoning/icl_baseline_examples_card.txt",
            "r",
            encoding="utf-8",
        ) as f:
            icl_examples_card = f.read()
    else:
        icl_examples_card = ""
    with open(
        "vlm_hl/prompts/plan_reasoning/generate_program_with_context.txt",
        "r",
        encoding="utf-8",
    ) as f:
        unformatted_system_msg = f.read()
    formatted_system_msg = unformatted_system_msg.format(
        instruction_space=instruction_space, ica_examples_card=icl_examples_card
    )
    system_msg = {"role": "system", "content": formatted_system_msg}

    # Finetuning
    # Top-level user message
    content = []
    with open(
        "vlm_hl/prompts/plan_reasoning/format_task.txt", "r", encoding="utf-8"
    ) as f:
        unformatted_task_prompt = f.read()
    sp_instruction_addendum = get_hardware_specific_instruction_space()
    formatted_prompt = unformatted_task_prompt.format(
        task_instruction=task_description,
        initial_manipulable_objects=format_obj_list(object_uids),
        sp_instruction_addendum=sp_instruction_addendum,
    )
    content.append({"type": "input_text", "text": formatted_prompt})

    enc_image = encode_image_to_base64(initial_image)
    content.append({"type": "input_text", "text": "`[INITIAL_ENVIRONMENT_IMAGE]`:"})
    content.append(
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{enc_image}"}
    )
    prev_attempt_messages = []
    if len(icl_tuples) > 0:
        prev_attempt_messages = build_positive_icl_examples(icl_tuples)

    messages = [
        system_msg,
        *prev_attempt_messages,  # one user message per attempt
        {
            "role": "user",
            "content": content,
        },  # top-level prompt command + initial image
    ]

    response = oaiclient.responses.parse(
        model=ica_model,
        input=messages,
        text_format=VLAPlanProgram,
    )
    llm_stats.input_tokens += response.usage.input_tokens
    llm_stats.output_tokens += response.usage.output_tokens
    formatted_code = (
        response.output_parsed.python_code.strip("`").replace("python", "").strip()
    )
    return formatted_code, response.output_parsed.reasoning


def generate_program_with_nor_ablation(
    initial_image: Image,
    task_description: str,
    object_uids: list[str],
    subtask_tuples: list = None,
    llm_stats: LLMStats = LLMStats(),
):
    subtask_tuples = [] if subtask_tuples is None else subtask_tuples
    with open(
        "vlm_hl/prompts/plan_reasoning/pizerofive_droid_instruction_space.txt", "r", encoding="utf-8"
    ) as f:
        instruction_space = f.read()
    if len(subtask_tuples) > 0:
        with open(
            "vlm_hl/prompts/plan_reasoning/ablation_examples_card.txt",
            "r",
            encoding="utf-8",
        ) as f:
            icl_examples_card = f.read()
    else:
        icl_examples_card = ""
    with open(
        "vlm_hl/prompts/plan_reasoning/generate_program_with_context.txt",
        "r",
        encoding="utf-8",
    ) as f:
        unformatted_system_msg = f.read()
    formatted_system_msg = unformatted_system_msg.format(
        instruction_space=instruction_space, ica_examples_card=icl_examples_card
    )
    system_msg = {"role": "system", "content": formatted_system_msg}

    # Finetuning
    # Top-level user message
    content = []
    with open(
        "vlm_hl/prompts/plan_reasoning/format_task.txt", "r", encoding="utf-8"
    ) as f:
        unformatted_task_prompt = f.read()
    sp_instruction_addendum = get_hardware_specific_instruction_space()
    formatted_prompt = unformatted_task_prompt.format(
        task_instruction=task_description,
        initial_manipulable_objects=format_obj_list(object_uids),
        sp_instruction_addendum=sp_instruction_addendum,
    )
    content.append({"type": "input_text", "text": formatted_prompt})

    enc_image = encode_image_to_base64(initial_image)
    content.append({"type": "input_text", "text": "`[INITIAL_ENVIRONMENT_IMAGE]`:"})
    content.append(
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{enc_image}"}
    )
    prev_attempt_messages = []
    if len(subtask_tuples) > 0:
        prev_attempt_messages = build_ablation_examples(subtask_tuples)

    messages = [
        system_msg,
        *prev_attempt_messages,  # one user message per attempt
        {
            "role": "user",
            "content": content,
        },  # top-level prompt command + initial image
    ]

    response = oaiclient.responses.parse(
        model=ica_model,
        input=messages,
        text_format=VLAPlanProgram,
    )
    llm_stats.input_tokens += response.usage.input_tokens
    llm_stats.output_tokens += response.usage.output_tokens
    formatted_code = (
        response.output_parsed.python_code.strip("`").replace("python", "").strip()
    )
    return formatted_code, response.output_parsed.reasoning


def generate_program_with_who_ablation(
    initial_image: Image,
    task_description: str,
    object_uids: list[str],
    subtask_tuples: list = None,
    llm_stats: LLMStats = LLMStats(),
):
    subtask_tuples = [] if subtask_tuples is None else subtask_tuples
    with open(
        "vlm_hl/prompts/plan_reasoning/pizerofive_droid_instruction_space.txt", "r", encoding="utf-8"
    ) as f:
        instruction_space = f.read()
    if len(subtask_tuples) > 0:
        with open(
            "vlm_hl/prompts/plan_reasoning/who_ablation_examples_card.txt",
            "r",
            encoding="utf-8",
        ) as f:
            icl_examples_card = f.read()
    else:
        icl_examples_card = ""
    with open(
        "vlm_hl/prompts/plan_reasoning/generate_program_with_context.txt",
        "r",
        encoding="utf-8",
    ) as f:
        unformatted_system_msg = f.read()
    formatted_system_msg = unformatted_system_msg.format(
        instruction_space=instruction_space, ica_examples_card=icl_examples_card
    )
    system_msg = {"role": "system", "content": formatted_system_msg}

    # Finetuning
    # Top-level user message
    content = []
    with open(
        "vlm_hl/prompts/plan_reasoning/format_task.txt", "r", encoding="utf-8"
    ) as f:
        unformatted_task_prompt = f.read()
    sp_instruction_addendum = get_hardware_specific_instruction_space()
    formatted_prompt = unformatted_task_prompt.format(
        task_instruction=task_description,
        initial_manipulable_objects=format_obj_list(object_uids),
        sp_instruction_addendum=sp_instruction_addendum,
    )
    content.append({"type": "input_text", "text": formatted_prompt})

    enc_image = encode_image_to_base64(initial_image)
    content.append({"type": "input_text", "text": "`[INITIAL_ENVIRONMENT_IMAGE]`:"})
    content.append(
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{enc_image}"}
    )
    prev_attempt_messages = []
    if len(subtask_tuples) > 0:
        prev_attempt_messages = build_who_ablation_examples(subtask_tuples)

    messages = [
        system_msg,
        *prev_attempt_messages,  # one user message per attempt
        {
            "role": "user",
            "content": content,
        },  # top-level prompt command + initial image
    ]

    response = oaiclient.responses.parse(
        model=ica_model,
        input=messages,
        text_format=VLAPlanProgram,
    )
    llm_stats.input_tokens += response.usage.input_tokens
    llm_stats.output_tokens += response.usage.output_tokens
    formatted_code = (
        response.output_parsed.python_code.strip("`").replace("python", "").strip()
    )
    return formatted_code, response.output_parsed.reasoning


class VLAPlanProgram(BaseModel):
    python_code: str
    reasoning: str


def generate_program_with_liten(
    initial_image: Image,
    task_description: str,
    object_uids: list[str],
    tuple_icadirs: list = None,
    llm_stats: LLMStats = LLMStats(),
):
    with open(
        "vlm_hl/prompts/plan_reasoning/pizerofive_droid_instruction_space.txt", "r", encoding="utf-8"
    ) as f:
        instruction_space = f.read()
    if len(tuple_icadirs) > 0:
        with open(
            "vlm_hl/prompts/plan_reasoning/liten_examples_card.txt",
            "r",
            encoding="utf-8",
        ) as f:
            liten_examples_card = f.read()
    else:
        liten_examples_card = ""

    with open(
        "vlm_hl/prompts/plan_reasoning/generate_program_with_context.txt",
        "r",
        encoding="utf-8",
    ) as f:
        unformatted_system_msg = f.read()
    formatted_system_msg = unformatted_system_msg.format(
        instruction_space=instruction_space, ica_examples_card=liten_examples_card
    )
    system_msg = {"role": "system", "content": formatted_system_msg}

    # Finetuning
    # Top-level user message
    content = []
    with open(
        "vlm_hl/prompts/plan_reasoning/format_task.txt", "r", encoding="utf-8"
    ) as f:
        unformatted_task_prompt = f.read()
    sp_instruction_addendum = get_hardware_specific_instruction_space()
    formatted_prompt = unformatted_task_prompt.format(
        task_instruction=task_description,
        initial_manipulable_objects=format_obj_list(object_uids),
        sp_instruction_addendum=sp_instruction_addendum,
    )
    content.append({"type": "input_text", "text": formatted_prompt})

    enc_image = encode_image_to_base64(initial_image)
    content.append({"type": "input_text", "text": "`[INITIAL_ENVIRONMENT_IMAGE]`:"})
    content.append(
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{enc_image}"}
    )
    prev_attempt_messages = []
    if tuple_icadirs is not None:
        prev_attempt_messages = build_multi_task_tuples(tuple_icadirs)

    messages = [
        system_msg,
        *prev_attempt_messages,  # one user message per attempt
        {
            "role": "user",
            "content": content,
        },  # top-level prompt command + initial image
    ]

    response = oaiclient.responses.parse(
        model=ica_model,
        input=messages,
        text_format=VLAPlanProgram,
    )
    llm_stats.input_tokens += response.usage.input_tokens
    llm_stats.output_tokens += response.usage.output_tokens
    formatted_code = (
        response.output_parsed.python_code.strip("`").replace("python", "").strip()
    )
    return formatted_code, response.output_parsed.reasoning

def critique_vla_failure(
    initial_image: Image, final_image: Image, task_description: str
):
    with open(
        "vlm_hl/prompts/assessment/critique_failure_from_images.txt", "r"
    ) as file:
        unformatted_prompt = file.read()
    formatted_prompt = unformatted_prompt.format(task_instruction=task_description)
    messages = format_two_image_message(initial_image, final_image, formatted_prompt)
    response = oaiclient.responses.create(
        model=vision_model,
        input=messages,
    )
    return response.output_text.strip()


def critique_vla_video_failure(
    video_frames: list, task_description: str, frame_rate=20
):
    with open(
        "vlm_hl/prompts/assessment/critique_failure_from_video.txt", "r"
    ) as file:
        unformatted_prompt = file.read()
    frames_b64 = extract_frames_from_list(video_frames, frame_rate=frame_rate)
    formatted_prompt = unformatted_prompt.format(task_instruction=task_description)
    content = [{"type": "input_text", "text": formatted_prompt}]
    content.extend(
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"}
        for b64 in frames_b64
    )
    messages = [{"role": "user", "content": content}]
    response = oaiclient.responses.create(
        model=ica_model,
        input=messages,
    )
    return response.output_text.strip()


def format_reasoning_tuples(reasoning_tuples: list):
    formatted_tuples = ""
    for i, (subtask, success, what_happened, reasoning) in enumerate(reasoning_tuples):
        if what_happened is None:
            what_happened = "N/A"
        formatted_tuples += f"Subtask {i+1}:\n Subtask Instruction: {subtask}\n Success?: {success}\n What Happened (if failure): {what_happened}\n Reasoning: {reasoning}\n"
    return formatted_tuples


def assess_hl_success(
    initial_image: Image,
    final_image: Image,
    task_description: str,
    reasoning_tuples: list,
):
    with open(
        "vlm_hl/prompts/assessment/describe_hl_success_scene.txt", "r"
    ) as file:
        unformatted_prompt = file.read()
    with open("vlm_hl/prompts/assessment/pizerofive_droid_vla_model_card.txt", "r") as file:
        model_card = file.read()
    formatted_prompt = unformatted_prompt.format(
        model_card=model_card,
        task_instruction=task_description,
        subtask_reasoning_tuples=format_reasoning_tuples(reasoning_tuples),
    )
    messages = format_two_image_message(initial_image, final_image, formatted_prompt)
    response = oaiclient.responses.create(
        model=vision_model,
        input=messages,
    )
    return response.output_text.strip()


def assess_hl_failure(
    initial_image: Image,
    final_image: Image,
    task_description: str,
    reasoning_tuples: list,
):
    with open(
        "vlm_hl/prompts/assessment/critique_hl_failure_scene.txt", "r"
    ) as file:
        unformatted_prompt = file.read()
    with open("vlm_hl/prompts/assessment/pizerofive_droid_vla_model_card.txt", "r") as file:
        model_card = file.read()
    with open(
        "vlm_hl/prompts/plan_reasoning/pizerofive_droid_instruction_space.txt", "r", encoding="utf-8"
    ) as f:
        instruction_space = f.read()
    formatted_prompt = unformatted_prompt.format(
        model_card=model_card,
        task_instruction=task_description,
        subtask_reasoning_tuples=format_reasoning_tuples(reasoning_tuples),
        instruction_space=instruction_space,
    )
    messages = format_two_image_message(initial_image, final_image, formatted_prompt)
    response = oaiclient.responses.create(
        model=vision_model,
        input=messages,
    )
    return response.output_text.strip()


def describe_vla_success(initial_image: Image, task_description: str):
    with open(
        "vlm_hl/prompts/assessment/describe_success_scene.txt", "r"
    ) as file:
        unformatted_prompt = file.read()
    formatted_prompt = unformatted_prompt.format(task_instruction=task_description)
    response = vlm_call_with_image(initial_image, formatted_prompt, model=text_model)
    return response


def determine_vla_success(
    initial_image: Image, final_image: Image, task_description: str
):
    with open(
        "vlm_hl/prompts/assessment/determine_success_from_images.txt", "r"
    ) as file:
        unformatted_prompt = file.read()
    formatted_prompt = unformatted_prompt.format(task_instruction=task_description)
    messages = format_two_image_message(initial_image, final_image, formatted_prompt)
    response = oaiclient.responses.parse(
        model=vision_model,
        input=messages,
        text_format=TFAnswer,
    )
    return response.output_parsed.answer


def reason_about_vla_failure(
    initial_image: Image, task_description: str, what_happened: str
):
    with open("vlm_hl/prompts/assessment/reason_about_failure.txt", "r") as file:
        unformatted_prompt = file.read()

    with open("vlm_hl/prompts/assessment/pizerofive_droid_vla_model_card.txt", "r") as file:
        model_card = file.read()
    formatted_prompt = unformatted_prompt.format(
        model_card=model_card,
        task_instruction=task_description,
        what_happened=what_happened,
    )

    response = vlm_call_with_image(initial_image, formatted_prompt, model=text_model)
    return response


def format_two_image_message(
    initial_image: Image, final_image: Image, formatted_prompt: str
):
    initial_image_b64 = encode_image_to_base64(initial_image)
    final_image_b64 = encode_image_to_base64(final_image)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": formatted_prompt},
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{initial_image_b64}",
                },
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{final_image_b64}",
                },
            ],
        }
    ]
    return messages