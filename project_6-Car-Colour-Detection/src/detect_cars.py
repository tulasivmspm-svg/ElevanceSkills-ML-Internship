
from pathlib import Path

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO


# -------------------- PATHS AND SETTINGS --------------------

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "car_color_resnet18_finetuned_best.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------- LOAD COLOUR CLASSIFIER --------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

classes = checkpoint["classes"]
image_size = checkpoint["image_size"]

classifier = models.resnet18(weights=None)
classifier.fc = nn.Linear(
    classifier.fc.in_features,
    len(classes)
)

classifier.load_state_dict(checkpoint["model_state_dict"])
classifier.to(DEVICE)
classifier.eval()

transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------- LOAD YOLO --------------------

detector = YOLO(str(ROOT / "yolov8n.pt"))


# -------------------- COLOUR PREDICTION --------------------

def predict_colour(car_crop):

    if car_crop.size == 0:
        return "Unknown", 0.0

    rgb = cv2.cvtColor(car_crop, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)

    tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = classifier(tensor)
        probabilities = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    return classes[predicted.item()], confidence.item()


# -------------------- SMART LABEL PLACEMENT --------------------

def draw_label(image, text, x1, y1, x2, y2, colour, occupied):

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    padding = 5

    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness
    )

    label_width = text_width + padding * 2
    label_height = text_height + baseline + padding * 2

    image_height, image_width = image.shape[:2]

    # Try positions above and below the detection box.
    candidates = []

    for offset in range(0, image_height, label_height + 4):
        candidates.append((x1, y1 - label_height - offset))
        candidates.append((x1, y2 + offset))

    # Find a position that does not overlap another label.
    selected = None

    for label_x, label_y in candidates:

        label_x = max(0, min(label_x, image_width - label_width))
        label_y = max(0, min(label_y, image_height - label_height))

        new_rect = (
            label_x,
            label_y,
            label_x + label_width,
            label_y + label_height
        )

        overlaps = False

        for old_rect in occupied:
            if (
                new_rect[0] < old_rect[2]
                and new_rect[2] > old_rect[0]
                and new_rect[1] < old_rect[3]
                and new_rect[3] > old_rect[1]
            ):
                overlaps = True
                break

        if not overlaps:
            selected = new_rect
            break

    # If every position is occupied, use a clipped position.
    if selected is None:
        label_x = max(0, min(x1, image_width - label_width))
        label_y = max(0, min(y1, image_height - label_height))

        selected = (
            label_x,
            label_y,
            label_x + label_width,
            label_y + label_height
        )

    lx1, ly1, lx2, ly2 = selected

    cv2.rectangle(
        image,
        (lx1, ly1),
        (lx2, ly2),
        colour,
        -1
    )

    cv2.putText(
        image,
        text,
        (lx1 + padding, ly1 + text_height + padding),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    occupied.append(selected)


# -------------------- DETECTION FUNCTION --------------------

def detect_cars_and_people(image):

    result = detector(
        image,
        conf=0.45,
        iou=0.5,
        classes=[0, 2],
        verbose=False
    )[0]

    car_count = 0
    people_count = 0

    colour_counts = {
        colour: 0 for colour in classes
    }

    occupied_labels = []

    # Collect detections first.
    detections = []

    for box in result.boxes:

        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())

        if confidence < 0.45:
            continue

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append(
            (class_id, confidence, x1, y1, x2, y2)
        )

    # Draw larger detections first.
    detections.sort(
        key=lambda item: (
            (item[4] - item[2]) * (item[5] - item[3])
        ),
        reverse=True
    )

    for class_id, confidence, x1, y1, x2, y2 in detections:

        if class_id == 2:  # CAR

            crop = image[y1:y2, x1:x2]

            colour, colour_confidence = predict_colour(crop)

            car_count += 1

            if colour in colour_counts:
                colour_counts[colour] += 1

            # Blue car = RED rectangle.
            # Other cars = BLUE rectangle.
            if colour == "Blue":
                rectangle_colour = (0, 0, 255)
            else:
                rectangle_colour = (255, 0, 0)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                rectangle_colour,
                2
            )

            label = (
                f"{colour} Car "
                f"({colour_confidence:.2f})"
            )

            draw_label(
                image,
                label,
                x1, y1, x2, y2,
                rectangle_colour,
                occupied_labels
            )

        elif class_id == 0:  # PERSON

            people_count += 1

            rectangle_colour = (0, 255, 255)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                rectangle_colour,
                2
            )

            draw_label(
                image,
                "Person",
                x1, y1, x2, y2,
                (0, 180, 180),
                occupied_labels
            )

    return (
        image,
        car_count,
        people_count,
        colour_counts
    )


# -------------------- MAIN TEST --------------------

if __name__ == "__main__":

    print("Loading models...")
    print("Device:", DEVICE)
    print("Colour classes:", classes)

    image_path = input(
        "Enter test image path: "
    ).strip().strip('"')

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    annotated, cars, people, colour_counts = (
        detect_cars_and_people(image)
    )

    print("\nDETECTION RESULTS")
    print("-------------------------")
    print("Total cars:", cars)
    print("Total people:", people)

    print("\nCar colour counts:")

    for colour, count in colour_counts.items():
        if count > 0:
            print(f"{colour}: {count}")

    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "car_detection_result.jpg"

    cv2.imwrite(str(output_path), annotated)

    print("\nAnnotated image saved:", output_path)

    cv2.imshow(
        "Car Colour and People Detection",
        annotated
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()
