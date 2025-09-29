from io import BytesIO
import numpy as np
from PIL import Image
import base64

def bytestring_to_pil_image(byte_string):
    """
    Deserializes a byte string to a PIL image from a JSON object.

    Args:
        byte_string: A byte string representing the image.

    Returns:
        A PIL Image object.
    """
    img_bytes = base64.b64decode(byte_string)
    return Image.open(BytesIO(img_bytes))


def pil_image_to_bytestring(image):
    """
    Serializes a PIL image to bytestring.

    Args:
        image: A PIL Image object.

    Returns:
        A bytestring representing the image.
    """
    buffered = BytesIO()
    image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


def dot_product(a: np.ndarray, b: np.ndarray):
    return a @ b.T
