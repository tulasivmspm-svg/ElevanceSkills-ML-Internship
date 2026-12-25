
import cv2
import numpy as np
from PIL import Image


def get_color_name(rgb):
    """Convert an RGB colour into a basic colour name."""

    r, g, b = [int(value) for value in rgb]

    colors = {
        "Black": (0, 0, 0),
        "White": (255, 255, 255),
        "Gray": (128, 128, 128),
        "Red": (220, 20, 60),
        "Green": (34, 139, 34),
        "Blue": (30, 100, 200),
        "Yellow": (255, 215, 0),
        "Orange": (255, 140, 0),
        "Pink": (255, 105, 180),
        "Purple": (128, 0, 128),
        "Brown": (139, 69, 19),
        "Beige": (210, 180, 140),
    }

    def distance(color):
        return sum((a - b) ** 2 for a, b in zip(rgb, color))

    return min(colors, key=lambda name: distance(colors[name]))


def predict_dress_color(image, face_box):
    """
    Estimate dominant dress colour from the region below the face.

    image: PIL RGB image or NumPy RGB image
    face_box: (x, y, width, height)
    """

    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
    else:
        image = np.asarray(image)

    height, width = image.shape[:2]

    x, y, face_w, face_h = face_box

    # Estimate clothing region below the face.
    start_y = min(height - 1, y + face_h)
    end_y = min(height, start_y + int(face_h * 2.5))

    center_x = x + face_w // 2
    half_width = int(face_w * 1.5)

    start_x = max(0, center_x - half_width)
    end_x = min(width, center_x + half_width)

    clothing = image[start_y:end_y, start_x:end_x]

    if clothing.size == 0:
        return {
            "dress_color": "Unable to detect",
            "confidence": 0.0
        }

    # Convert image region to RGB pixels.
    pixels = clothing.reshape(-1, 3)

    # Remove very dark and very bright pixels to reduce background effects.
    brightness = np.mean(pixels, axis=1)
    valid_pixels = pixels[(brightness > 15) & (brightness < 245)]

    if len(valid_pixels) < 10:
        valid_pixels = pixels

    # Find the dominant colour.
    dominant_rgb = np.median(valid_pixels, axis=0).astype(int)

    color_name = get_color_name(dominant_rgb)

    return {
        "dress_color": color_name,
        "rgb": tuple(int(v) for v in dominant_rgb),
        "confidence": None
    }
