
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch
import torch.nn as nn
import mediapipe as mp

from PIL import Image
from torchvision import transforms
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

EYE_MODEL_PATH = PROJECT_DIR / "models" / "eye_state_cnn.pth"
AGE_MODEL_PATH = PROJECT_DIR / "models" / "age_estimation_cnn.pth"
FACE_MODEL_PATH = PROJECT_DIR / "models" / "face_landmarker.task"

OUTPUT_DIR = PROJECT_DIR / "outputs"
DEBUG_EYE_DIR = OUTPUT_DIR / "debug_eye_crops"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_EYE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

UPSCALE_FACTOR = 2.0
MAX_FACES = 10

EAR_CLOSED_THRESHOLD = 0.20
EAR_OPEN_THRESHOLD = 0.24


# --------------------------------------------------
# 2. EYE STATE CNN
# --------------------------------------------------

class EyeStateCNN(nn.Module):

    def __init__(self):
        super(EyeStateCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Dropout(0.25)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# --------------------------------------------------
# 3. AGE ESTIMATION CNN
# --------------------------------------------------

class AgeEstimationCNN(nn.Module):

    def __init__(self):
        super(AgeEstimationCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.features(x)
        return self.regressor(x)


# --------------------------------------------------
# 4. LOAD TRAINED MODELS
# --------------------------------------------------

def load_model_checkpoint(path, model):

    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    return model


eye_model = EyeStateCNN().to(DEVICE)
eye_model = load_model_checkpoint(EYE_MODEL_PATH, eye_model)

age_model = AgeEstimationCNN().to(DEVICE)
age_model = load_model_checkpoint(AGE_MODEL_PATH, age_model)

print("Eye model loaded successfully.")
print("Age model loaded successfully.")
print("Running on:", DEVICE)


# --------------------------------------------------
# 5. IMAGE TRANSFORMATIONS
# --------------------------------------------------

eye_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

age_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# --------------------------------------------------
# 6. MEDIAPIPE FACE LANDMARKER
# --------------------------------------------------

if not FACE_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Face landmarker model not found: {FACE_MODEL_PATH}"
    )

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(FACE_MODEL_PATH)
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=MAX_FACES,
    min_face_detection_confidence=0.3,
    min_face_presence_confidence=0.3
)

landmarker = vision.FaceLandmarker.create_from_options(options)


RIGHT_EYE_CONTOUR = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246
]

LEFT_EYE_CONTOUR = [
    263, 249, 390, 373, 374, 380, 381, 382,
    362, 398, 384, 385, 386, 387, 388, 466
]

RIGHT_EAR_POINTS = [33, 160, 158, 133, 153, 144]
LEFT_EAR_POINTS = [362, 385, 387, 263, 373, 380]


# --------------------------------------------------
# 7. CREATE OVERLAPPING DETECTION REGIONS
# --------------------------------------------------

def create_detection_regions(image):

    height, width = image.shape[:2]

    regions = [(0, 0, width, height)]

    tile_width = min(width, max(1, int(width * 0.62)))
    tile_height = min(height, max(1, int(height * 0.75)))

    x_positions = sorted(set([
        0,
        (width - tile_width) // 2,
        width - tile_width
    ]))

    y_positions = sorted(set([
        0,
        (height - tile_height) // 2,
        height - tile_height
    ]))

    for y in y_positions:
        for x in x_positions:

            region = (x, y, tile_width, tile_height)

            if region not in regions:
                regions.append(region)

    return regions


# --------------------------------------------------
# 8. CONVERT LANDMARKS TO IMAGE COORDINATES
# --------------------------------------------------

def landmark_to_pixel(landmark, width, height):

    x = int(landmark.x * width)
    y = int(landmark.y * height)

    return x, y


# --------------------------------------------------
# 9. CALCULATE EYE ASPECT RATIO
# --------------------------------------------------

def calculate_ear(landmarks, indices, width, height):

    points = [
        landmark_to_pixel(landmarks[index], width, height)
        for index in indices
    ]

    p1, p2, p3, p4, p5, p6 = points

    vertical_distance_1 = cv2.norm(
        (float(p2[0]), float(p2[1])),
        (float(p6[0]), float(p6[1]))
    )

    vertical_distance_2 = cv2.norm(
        (float(p3[0]), float(p3[1])),
        (float(p5[0]), float(p5[1]))
    )

    horizontal_distance = cv2.norm(
        (float(p1[0]), float(p1[1])),
        (float(p4[0]), float(p4[1]))
    )

    if horizontal_distance == 0:
        return None

    ear = (
        vertical_distance_1 + vertical_distance_2
    ) / (2.0 * horizontal_distance)

    return float(ear)


# --------------------------------------------------
# 10. CROP EYE REGIONS
# --------------------------------------------------

def crop_eye(image, landmarks, indices):

    height, width = image.shape[:2]

    points = [
        landmark_to_pixel(landmarks[index], width, height)
        for index in indices
    ]

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]

    eye_width = max(xs) - min(xs)
    eye_height = max(ys) - min(ys)

    padding_x = max(8, int(eye_width * 0.35))
    padding_y = max(8, int(eye_height * 0.65))

    x1 = max(0, min(xs) - padding_x)
    y1 = max(0, min(ys) - padding_y)

    x2 = min(width, max(xs) + padding_x)
    y2 = min(height, max(ys) + padding_y)

    if x2 <= x1 or y2 <= y1:
        return None

    eye_crop = image[y1:y2, x1:x2]

    if eye_crop.size == 0:
        return None

    return eye_crop


# --------------------------------------------------
# 11. CNN EYE STATE PREDICTION
# --------------------------------------------------

def predict_eye_state(eye_crop):

    if eye_crop is None or eye_crop.size == 0:
        return "Unknown", 0.0

    gray = cv2.cvtColor(
        eye_crop,
        cv2.COLOR_BGR2GRAY
    )

    pil_image = Image.fromarray(gray)

    tensor = eye_transform(pil_image)
    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = eye_model(tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    if prediction.item() == 0:
        state = "Closed"
    else:
        state = "Open"

    return state, confidence.item()


# --------------------------------------------------
# 12. COMBINE CNN AND EAR PREDICTIONS
# --------------------------------------------------

def combine_eye_predictions(cnn_state, ear):

    if ear is None:
        return cnn_state, "CNN only"

    if ear <= EAR_CLOSED_THRESHOLD:
        return "Closed", "EAR"

    if ear >= EAR_OPEN_THRESHOLD:
        return "Open", "EAR"

    if cnn_state != "Unknown":
        return cnn_state, "CNN"

    return "Unknown", "Insufficient evidence"


# --------------------------------------------------
# 13. AGE PREDICTION
# --------------------------------------------------

def predict_age(face_crop):

    if face_crop is None or face_crop.size == 0:
        return None

    rgb = cv2.cvtColor(
        face_crop,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(rgb)

    tensor = age_transform(pil_image)
    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prediction = age_model(tensor)

    age = float(prediction.item())

    return round(max(1, min(116, age)))


# --------------------------------------------------
# 14. FACE BOX UTILITIES
# --------------------------------------------------

def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)

    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)

    intersection_width = max(
        0, intersection_x2 - intersection_x1
    )

    intersection_height = max(
        0, intersection_y2 - intersection_y1
    )

    intersection_area = (
        intersection_width * intersection_height
    )

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union_area = area_a + area_b - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def is_duplicate_face(face_a, face_b):

    box_a = face_a["box"]
    box_b = face_b["box"]

    if calculate_iou(box_a, box_b) >= 0.35:
        return True

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    center_ax = (ax1 + ax2) / 2
    center_ay = (ay1 + ay2) / 2

    center_bx = (bx1 + bx2) / 2
    center_by = (by1 + by2) / 2

    distance = (
        (center_ax - center_bx) ** 2
        + (center_ay - center_by) ** 2
    ) ** 0.5

    diagonal_a = (
        (ax2 - ax1) ** 2 + (ay2 - ay1) ** 2
    ) ** 0.5

    diagonal_b = (
        (bx2 - bx1) ** 2 + (by2 - by1) ** 2
    ) ** 0.5

    minimum_diagonal = min(diagonal_a, diagonal_b)

    return distance < 0.18 * minimum_diagonal


def remove_duplicate_faces(raw_faces):

    sorted_faces = sorted(
        raw_faces,
        key=lambda item: (
            (item["box"][2] - item["box"][0])
            * (item["box"][3] - item["box"][1])
        ),
        reverse=True
    )

    unique_faces = []

    for candidate in sorted_faces:

        duplicate = False

        for existing in unique_faces:

            if is_duplicate_face(candidate, existing):
                duplicate = True
                break

        if not duplicate:
            unique_faces.append(candidate)

    return unique_faces


# --------------------------------------------------
# 15. DETECT FACES IN ALL REGIONS
# --------------------------------------------------

def detect_faces_in_regions(image):

    height, width = image.shape[:2]

    regions = create_detection_regions(image)

    raw_faces = []

    for region_number, (rx, ry, rw, rh) in enumerate(
        regions,
        start=1
    ):

        region_image = image[
            ry:ry + rh,
            rx:rx + rw
        ]

        if region_image.size == 0:
            continue

        rgb_image = cv2.cvtColor(
            region_image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        result = landmarker.detect(mp_image)

        if not result.face_landmarks:
            continue

        for landmarks in result.face_landmarks:

            global_landmarks = []

            for point in landmarks:

                global_x = (rx + point.x * rw) / width
                global_y = (ry + point.y * rh) / height

                global_landmarks.append(
                    SimpleNamespace(
                        x=global_x,
                        y=global_y
                    )
                )

            all_x = [
                int(point.x * width)
                for point in global_landmarks
            ]

            all_y = [
                int(point.y * height)
                for point in global_landmarks
            ]

            x1 = max(0, min(all_x))
            y1 = max(0, min(all_y))

            x2 = min(width, max(all_x))
            y2 = min(height, max(all_y))

            if x2 <= x1 or y2 <= y1:
                continue

            raw_faces.append({
                "box": (x1, y1, x2, y2),
                "landmarks": global_landmarks,
                "region": region_number
            })

    unique_faces = remove_duplicate_faces(raw_faces)

    print("Regions processed:", len(regions))
    print("Raw face detections:", len(raw_faces))
    print("Unique faces detected:", len(unique_faces))

    return unique_faces


# --------------------------------------------------
# 16. PROCESS IMAGE AND CLASSIFY PEOPLE
# --------------------------------------------------

def detect_faces_and_classify(image_bgr):

    original_height, original_width = image_bgr.shape[:2]

    working_image = cv2.resize(
        image_bgr,
        None,
        fx=UPSCALE_FACTOR,
        fy=UPSCALE_FACTOR,
        interpolation=cv2.INTER_CUBIC
    )

    height, width = working_image.shape[:2]

    annotated_image = working_image.copy()

    detected_faces = detect_faces_in_regions(
        working_image
    )

    face_results = []

    for old_file in DEBUG_EYE_DIR.glob("*.jpg"):
        old_file.unlink()

    for face_number, face_data in enumerate(
        detected_faces,
        start=1
    ):

        x1, y1, x2, y2 = face_data["box"]
        landmarks = face_data["landmarks"]

        face_width = x2 - x1
        face_height = y2 - y1

        pad_x = int(face_width * 0.15)
        pad_y = int(face_height * 0.15)

        fx1 = max(0, x1 - pad_x)
        fy1 = max(0, y1 - pad_y)

        fx2 = min(width, x2 + pad_x)
        fy2 = min(height, y2 + pad_y)

        face_crop = working_image[fy1:fy2, fx1:fx2]

        right_eye = crop_eye(
            working_image,
            landmarks,
            RIGHT_EYE_CONTOUR
        )

        left_eye = crop_eye(
            working_image,
            landmarks,
            LEFT_EYE_CONTOUR
        )

        right_ear = calculate_ear(
            landmarks,
            RIGHT_EAR_POINTS,
            width,
            height
        )

        left_ear = calculate_ear(
            landmarks,
            LEFT_EAR_POINTS,
            width,
            height
        )

        if right_eye is not None:
            cv2.imwrite(
                str(DEBUG_EYE_DIR / f"person_{face_number:02d}_right.jpg"),
                right_eye
            )

        if left_eye is not None:
            cv2.imwrite(
                str(DEBUG_EYE_DIR / f"person_{face_number:02d}_left.jpg"),
                left_eye
            )

        right_cnn_state, right_confidence = predict_eye_state(
            right_eye
        )

        left_cnn_state, left_confidence = predict_eye_state(
            left_eye
        )

        right_state, right_source = combine_eye_predictions(
            right_cnn_state,
            right_ear
        )

        left_state, left_source = combine_eye_predictions(
            left_cnn_state,
            left_ear
        )

        closed_eyes = sum([
            right_state == "Closed",
            left_state == "Closed"
        ])

        if closed_eyes == 2:

            eye_status = "Both Eyes Closed"
            color = (0, 0, 255)
            age = predict_age(face_crop)

        elif closed_eyes == 1:

            eye_status = "One Eye Closed"
            color = (0, 165, 255)
            age = None

        elif right_state == "Unknown" or left_state == "Unknown":

            eye_status = "Uncertain"
            color = (0, 255, 255)
            age = None

        else:

            eye_status = "Eyes Open"
            color = (0, 255, 0)
            age = None

        result = {
            "person": face_number,
            "box": (x1, y1, x2, y2),
            "estimated_age": age,
            "right_eye": right_state,
            "left_eye": left_state,
            "right_eye_CNN": right_cnn_state,
            "left_eye_CNN": left_cnn_state,
            "right_eye_EAR": (
                round(right_ear, 4)
                if right_ear is not None else None
            ),
            "left_eye_EAR": (
                round(left_ear, 4)
                if left_ear is not None else None
            ),
            "right_eye_source": right_source,
            "left_eye_source": left_source,
            "eye_status": eye_status
        }

        face_results.append(result)

        
        # ------------------------------------------
        # THICK FACE BOX
        # ------------------------------------------

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            color,
            7
        )

        # ------------------------------------------
        # LARGE, CLEAR STATUS LABEL
        # ------------------------------------------

        label = f"PERSON {face_number}: {eye_status}"

        font = cv2.FONT_HERSHEY_SIMPLEX

        # Larger because the image is resized back to half.
        font_scale = 2.0
        thickness = 6
        padding = 14

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        label_height = text_height + baseline + padding * 2
        label_width = text_width + padding * 2

        # Prefer above the face; if there isn't enough room,
        # place the label inside the top of the face box.
        if y1 >= label_height:

            label_top = y1 - label_height

        else:

            label_top = y1

        label_bottom = label_top + label_height

        label_right = min(
            width - 1,
            x1 + label_width
        )

        # Dark background for readability.
        cv2.rectangle(
            annotated_image,
            (x1, label_top),
            (label_right, label_bottom),
            (25, 25, 25),
            -1
        )

        # Colored border around the label.
        cv2.rectangle(
            annotated_image,
            (x1, label_top),
            (label_right, label_bottom),
            color,
            4
        )

        cv2.putText(
            annotated_image,
            label,
            (
                x1 + padding,
                label_bottom - baseline - padding
            ),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

        # ------------------------------------------
        # LARGE AGE LABEL
        # ------------------------------------------

        if age is not None:

            age_label = f"APPROX AGE: {age} YEARS"

            age_scale = 1.7
            age_thickness = 5
            age_padding = 12

            (age_width, age_height), age_baseline = cv2.getTextSize(
                age_label,
                font,
                age_scale,
                age_thickness
            )

            age_top = min(
                height - age_height - age_baseline - age_padding * 2,
                y2 + 8
            )

            age_bottom = (
                age_top + age_height + age_baseline + age_padding * 2
            )

            age_right = min(
                width - 1,
                x1 + age_width + age_padding * 2
            )

            cv2.rectangle(
                annotated_image,
                (x1, age_top),
                (age_right, age_bottom),
                (25, 25, 25),
                -1
            )

            cv2.rectangle(
                annotated_image,
                (x1, age_top),
                (age_right, age_bottom),
                color,
                4
            )

            cv2.putText(
                annotated_image,
                age_label,
                (
                    x1 + age_padding,
                    age_bottom - age_baseline - age_padding
                ),
                font,
                age_scale,
                (255, 255, 255),
                age_thickness,
                cv2.LINE_AA
            )


    annotated_image = cv2.resize(
        annotated_image,
        (original_width, original_height),
        interpolation=cv2.INTER_AREA
    )

    return annotated_image, face_results


# --------------------------------------------------
# 17. MAIN IMAGE TEST
# --------------------------------------------------

def main():

    if len(sys.argv) < 2:

        print(
            'Usage: python src/face_eye_detection.py "image_path"'
        )

        return

    image_path = Path(sys.argv[1])

    if not image_path.exists():

        print("Image not found:", image_path)
        return

    image = cv2.imread(str(image_path))

    if image is None:

        print("Unable to read image.")
        return

    annotated_image, results = detect_faces_and_classify(
        image
    )

    output_path = OUTPUT_DIR / "face_eye_test.jpg"

    cv2.imwrite(
        str(output_path),
        annotated_image
    )

    print("\nDETECTION RESULTS")
    print("-" * 50)

    print("Total people detected:", len(results))

    for person in results:
        print(person)

    sleeping_count = sum(
        person["eye_status"] == "Both Eyes Closed"
        for person in results
    )

    print("\nPeople with both eyes closed:", sleeping_count)

    print("\nOutput saved:", output_path)
    print("Eye crops saved:", DEBUG_EYE_DIR)


if __name__ == "__main__":
    main()
