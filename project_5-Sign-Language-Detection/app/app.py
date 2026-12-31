
import sys
import cv2
import av
import threading
import numpy as np
import streamlit as st

from pathlib import Path
from datetime import datetime, time as datetime_time
from zoneinfo import ZoneInfo
from collections import deque, Counter

# ============================================================
# PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ============================================================
# V5 MODEL IMPORT
# ============================================================

from src.predict import (
    predict_sequence,
    get_frame_landmarks,
    create_hand_detector,
    classes
)

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ISL Sign Language Detection",
    page_icon="🤟",
    layout="wide"
)


# ============================================================
# OPERATING HOURS: 6 PM - 10 PM IST
# ============================================================

# False = enforce operating hours
# True = allow testing at any time

TESTING_MODE = False

IST = ZoneInfo("Asia/Kolkata")


def get_india_time():
    return datetime.now(IST)


def check_operating_hours():

    current_time = get_india_time().time()

    start_time = datetime_time(18, 0)
    end_time = datetime_time(22, 0)

    return start_time <= current_time < end_time


# ============================================================
# PAGE HEADER
# ============================================================

st.title("Indian Sign Language Detection")

st.write(
    "Real-time recognition of 15 selected Indian Sign "
    "Language signs using a Bidirectional LSTM."
)

st.caption("Operating hours: 6:00 PM – 10:00 PM IST")

india_time = get_india_time()

st.write(
    "**Current IST:**",
    india_time.strftime("%d-%m-%Y %I:%M:%S %p")
)


# ============================================================
# OPERATING-HOUR CHECK
# ============================================================

if not TESTING_MODE and not check_operating_hours():

    st.warning(
        "The application is currently unavailable. "
        "Please return between 6:00 PM and 10:00 PM IST."
    )

    st.stop()

st.success("Application is currently operational.")


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("About the Project")

st.sidebar.write(
    """
    **Model:** Bidirectional LSTM (V5)

    **Landmark extraction:** MediaPipe Hands

    **Language:** Indian Sign Language

    **Input:** Live webcam

    **Recognized signs:** 15

    **Operating time:** 6 PM – 10 PM IST
    """
)

st.sidebar.subheader("Recognized Signs")

for index, label in enumerate(classes, start=1):
    st.sidebar.write(f"{index}. {label}")

st.sidebar.info(
    "The model is trained on a limited dataset. "
    "Predictions may not always be correct."
)


# ============================================================
# LIVE WEBCAM PROCESSOR
# ============================================================

class ISLVideoProcessor:

    def __init__(self):

        # Tracking mode is used for continuous webcam input.
        self.detector = create_hand_detector(
            static_image_mode=False
        )

        # Store the most recent 30 frames.
        self.sequence = deque(maxlen=30)

        # Store the most recent 5 predictions.
        self.prediction_history = deque(maxlen=5)

        self.prediction = "Show your hands..."
        self.score = 0.0

        self.frame_count = 0

        self.lock = threading.Lock()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        try:

            # ------------------------------------------------
            # EXTRACT HAND LANDMARKS
            # ------------------------------------------------

            features = get_frame_landmarks(
                image,
                self.detector
            )

            hand_detected = np.any(features != 0)

            if not hand_detected:

                self.sequence.clear()
                self.prediction_history.clear()
                self.frame_count = 0

                with self.lock:
                    self.prediction = "Show your hands..."
                    self.score = 0.0

            else:

                self.sequence.append(features)
                self.frame_count += 1

                # ------------------------------------------------
                # PREDICT AFTER 30 FRAMES
                # UPDATE EVERY 5 FRAMES
                # ------------------------------------------------

                if (
                    len(self.sequence) == 30
                    and self.frame_count % 5 == 0
                ):

                    sequence_array = np.asarray(
                        self.sequence,
                        dtype=np.float32
                    )

                    # predict_sequence returns:
                    # predicted label, confidence, probabilities

                    predicted_label, confidence, probabilities = (
                        predict_sequence(sequence_array)
                    )

                    self.prediction_history.append(
                        (predicted_label, confidence)
                    )

                    # ------------------------------------------------
                    # MAJORITY-VOTE SMOOTHING
                    # ------------------------------------------------

                    labels = [
                        item[0]
                        for item in self.prediction_history
                    ]

                    counts = Counter(labels)

                    most_common_label, votes = (
                        counts.most_common(1)[0]
                    )

                    matching_confidences = [
                        score
                        for label, score in self.prediction_history
                        if label == most_common_label
                    ]

                    average_confidence = float(
                        np.mean(matching_confidences)
                    )

                    with self.lock:

                        if (
                            votes >= 3
                            and average_confidence >= 0.50
                        ):

                            self.prediction = most_common_label
                            self.score = average_confidence

                        elif votes >= 3:

                            self.prediction = "Uncertain sign"
                            self.score = average_confidence

                        else:

                            self.prediction = "Hold sign steady..."
                            self.score = average_confidence

        except Exception as error:

            print(
                "Webcam processing error:",
                repr(error)
            )

            with self.lock:
                self.prediction = "Processing error"
                self.score = 0.0

        # ====================================================
        # DISPLAY PREDICTION ON VIDEO
        # ====================================================

        with self.lock:
            current_prediction = self.prediction
            current_score = self.score

        cv2.putText(
            image,
            current_prediction,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        if len(self.sequence) == 30:

            confidence_text = (
                f"Confidence: {current_score * 100:.1f}%"
            )

        else:

            confidence_text = (
                f"Collecting frames: "
                f"{len(self.sequence)}/30"
            )

        cv2.putText(
            image,
            confidence_text,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

    def __del__(self):

        try:
            self.detector.close()
        except Exception:
            pass


# ============================================================
# WEBCAM INTERFACE
# ============================================================

st.divider()

st.subheader("Real-Time Sign Language Detection")

st.write(
    "Click Start to activate your webcam. "
    "Show one sign clearly and hold it steady for recognition."
)

st.info(
    "The system collects 30 frames before the first prediction. "
    "Predictions are updated every 5 frames and smoothed "
    "using recent predictions."
)

webrtc_streamer(
    key="isl-v5-live-recognition",

    mode=WebRtcMode.SENDRECV,

    video_processor_factory=ISLVideoProcessor,

    media_stream_constraints={
        "video": True,
        "audio": False
    },

    async_processing=True
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Indian Sign Language Detection | "
    "Machine Learning Internship Project 5"
)
