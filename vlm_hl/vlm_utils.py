from pydantic import BaseModel


def format_action_sequence(action_sequence):
    """
    Given a list of actions, format them into a numbered sequence in a string that can be used in the prompt.
    """
    formatted_action_sequence = ""
    for i, action in enumerate(action_sequence):
        formatted_action_sequence += f"{i+1}. {action} "
    return formatted_action_sequence.strip() + "\n"


def format_question_list(question_list):
    """
    Given a list of questions, format them into a newline-separated string that can be used in the prompt.
    """
    formatted_question_list = ""
    for question in question_list:
        formatted_question_list += f"{question}\n"
    return formatted_question_list

class SceneObject(BaseModel):
    name: str
    color: str
