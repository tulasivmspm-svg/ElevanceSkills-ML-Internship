
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "emotion_cnn_augmented.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EmotionCNN(nn.Module):

    def __init__(self, num_classes=7):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_emotion_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Emotion model not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    emotions = checkpoint["emotions"]

    model = EmotionCNN(
        num_classes=len(emotions)
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, emotions


model, EMOTIONS = load_emotion_model()


def predict_emotion(face_image):

    if isinstance(face_image, np.ndarray):
        image = Image.fromarray(face_image)
    else:
        image = face_image

    image = image.convert("L")
    image = image.resize((48, 48))

    image_array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    image_tensor = torch.tensor(
        image_array,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    return {
        "emotion": EMOTIONS[predicted_class.item()],
        "confidence": round(confidence.item() * 100, 2)
    }
