
import cv2
import numpy as np
from PIL import Image

from src.emotion_model import predict_emotion


FACE_CASCADE_PATH = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)

if face_detector.empty():
    raise RuntimeError("Could not load face detector.")


def detect_faces_and_emotions(image):

    # Convert uploaded image to RGB array
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        image_array = np.array(image)
    else:
        image_array = np.asarray(image)

    # Convert RGB image to grayscale for face detection
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    results = []

    for (x, y, w, h) in faces:

        # Crop the detected face from the original RGB image
        face_crop = image_array[y:y+h, x:x+w]

        emotion_result = predict_emotion(face_crop)

        results.append({
            "box": (int(x), int(y), int(w), int(h)),
            "emotion": emotion_result["emotion"],
            "confidence": emotion_result["confidence"]
        })

    return results
