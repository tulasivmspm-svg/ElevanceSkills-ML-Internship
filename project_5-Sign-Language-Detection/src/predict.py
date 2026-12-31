
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp

from pathlib import Path
from PIL import Image


# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "isl_lstm_v5_best.pth"

SEQUENCE_LENGTH = 30
INPUT_SIZE = 126
HIDDEN_SIZE = 64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# MODEL ARCHITECTURE
# Must match the V5 training architecture
# ============================================================

class ISL_LSTM(nn.Module):

    def __init__(
        self,
        input_size=126,
        hidden_size=64,
        num_classes=15,
        dropout=0.35
    ):
        super(ISL_LSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.relu = nn.ReLU()

        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):

        lstm_out, _ = self.lstm(x)

        # Use the last time-step output, matching V5 training
        x = lstm_out[:, -1, :]

        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)

        return x


# ============================================================
# LOAD V5 MODEL
# ============================================================

def load_checkpoint():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"V5 model file not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "Invalid V5 checkpoint: model_state_dict not found."
        )

    classes = checkpoint["classes"]

    loaded_model = ISL_LSTM(
        input_size=checkpoint.get("input_size", INPUT_SIZE),
        hidden_size=checkpoint.get("hidden_size", HIDDEN_SIZE),
        num_classes=checkpoint.get("num_classes", len(classes))
    )

    loaded_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    loaded_model.to(DEVICE)
    loaded_model.eval()

    return loaded_model, classes


model, classes = load_checkpoint()

print("V5 model loaded successfully!")
print("Device:", DEVICE)
print("Number of classes:", len(classes))
print("Classes:", classes)


# ============================================================
# MEDIAPIPE HAND DETECTOR
# ============================================================

mp_hands = mp.solutions.hands


def create_hand_detector(static_image_mode=True):

    hands_detector = mp_hands.Hands(
        static_image_mode=static_image_mode,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    return hands_detector


# ============================================================
# EXTRACT LANDMARKS FROM ONE FRAME
# ============================================================

def get_frame_landmarks(frame, hands_detector):

    if frame is None:
        return np.zeros(INPUT_SIZE, dtype=np.float32)

    # OpenCV frames are normally BGR
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands_detector.process(rgb_frame)

    frame_features = np.zeros(
        INPUT_SIZE,
        dtype=np.float32
    )

    if not results.multi_hand_landmarks:
        return frame_features

    detected_hands = []

    for hand_landmarks in results.multi_hand_landmarks:

        landmarks = np.array(
            [
                [point.x, point.y, point.z]
                for point in hand_landmarks.landmark
            ],
            dtype=np.float32
        )

        # Wrist x-coordinate is used to order hands
        wrist_x = landmarks[0][0]

        detected_hands.append(
            (wrist_x, landmarks)
        )

    # Consistent left-to-right ordering
    detected_hands.sort(
        key=lambda item: item[0]
    )

    feature_list = []

    for _, landmarks in detected_hands[:2]:
        feature_list.extend(
            landmarks.flatten().tolist()
        )

    feature_list = np.array(
        feature_list,
        dtype=np.float32
    )

    frame_features[:len(feature_list)] = feature_list

    return frame_features


# ============================================================
# EXTRACT 30-FRAME SEQUENCE FROM VIDEO
# ============================================================

def extract_video_sequence(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(
            f"Could not open video: {video_path}"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        raise ValueError("Video contains no readable frames.")

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        SEQUENCE_LENGTH,
        dtype=int
    )

    sequence = []

    hands_detector = create_hand_detector(
        static_image_mode=True
    )

    current_index = 0
    target_position = 0

    while target_position < SEQUENCE_LENGTH:

        ret, frame = cap.read()

        if not ret:
            break

        if current_index == frame_indices[target_position]:

            landmarks = get_frame_landmarks(
                frame,
                hands_detector
            )

            sequence.append(landmarks)

            target_position += 1

        current_index += 1

    cap.release()
    hands_detector.close()

    if len(sequence) == 0:
        raise ValueError("No frames could be processed.")

    # Pad if fewer than 30 frames were obtained
    while len(sequence) < SEQUENCE_LENGTH:
        sequence.append(sequence[-1].copy())

    return np.array(
        sequence[:SEQUENCE_LENGTH],
        dtype=np.float32
    )


# ============================================================
# EXTRACT SEQUENCE FROM IMAGE
# ============================================================

def extract_image_sequence(image):

    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

    hands_detector = create_hand_detector(
        static_image_mode=True
    )

    landmarks = get_frame_landmarks(
        image,
        hands_detector
    )

    hands_detector.close()

    sequence = np.tile(
        landmarks,
        (SEQUENCE_LENGTH, 1)
    )

    return sequence.astype(np.float32)


# ============================================================
# PREDICT ONE 30-FRAME SEQUENCE
# ============================================================

def predict_sequence(sequence):

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    if sequence.shape != (
        SEQUENCE_LENGTH,
        INPUT_SIZE
    ):
        raise ValueError(
            f"Expected sequence shape "
            f"({SEQUENCE_LENGTH}, {INPUT_SIZE}), "
            f"but received {sequence.shape}"
        )

    input_tensor = torch.tensor(
        sequence,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_index = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = classes[
        predicted_index.item()
    ]

    confidence_value = confidence.item()

    probability_values = (
        probabilities.squeeze(0)
        .cpu()
        .numpy()
    )

    return (
        predicted_class,
        confidence_value,
        probability_values
    )


# ============================================================
# PREDICT VIDEO
# ============================================================

def predict_video(video_path):

    sequence = extract_video_sequence(
        video_path
    )

    return predict_sequence(sequence)


# ============================================================
# PREDICT IMAGE
# ============================================================

def predict_image(image):

    sequence = extract_image_sequence(
        image
    )

    return predict_sequence(sequence)
