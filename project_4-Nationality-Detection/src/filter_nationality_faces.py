
import csv
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "dataset" / "nationality_images"
OUTPUT_DIR = ROOT / "dataset" / "nationality_faces"

REPORT = ROOT / "dataset" / "face_detection_report.csv"
FAILED_REPORT = ROOT / "dataset" / "face_detection_failures.csv"

MIN_FACE_SIZE = (50, 50)

# OpenCV's built-in face detectors
cascade_default = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cascade_alt = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
)

if cascade_default.empty() or cascade_alt.empty():
    raise RuntimeError("Could not load OpenCV face detection models.")


def detect_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = cascade_default.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=MIN_FACE_SIZE
    )

    if len(faces) == 0:
        faces = cascade_alt.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=MIN_FACE_SIZE
        )

    if len(faces) == 0:
        return None

    # Select the largest detected face.
    return max(faces, key=lambda box: box[2] * box[3])


def crop_face(image, face):
    x, y, w, h = face
    height, width = image.shape[:2]

    # Add some space around the face.
    left = max(0, x - int(0.35 * w))
    right = min(width, x + w + int(0.35 * w))

    top = max(0, y - int(0.55 * h))
    bottom = min(height, y + h + int(0.75 * h))

    cropped = image[top:bottom, left:right]

    if cropped.size == 0:
        return None

    return cropped


def main():
    if not INPUT_DIR.exists():
        print("ERROR: Original image folder not found.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_faces = 0
    total_failed = 0

    with open(REPORT, "w", newline="", encoding="utf-8") as report_file, \
         open(FAILED_REPORT, "w", newline="", encoding="utf-8") as failed_file:

        writer = csv.DictWriter(
            report_file,
            fieldnames=[
                "nationality",
                "source_image",
                "face_image",
                "face_x",
                "face_y",
                "face_width",
                "face_height"
            ]
        )

        failed_writer = csv.DictWriter(
            failed_file,
            fieldnames=["nationality", "image", "reason"]
        )

        writer.writeheader()
        failed_writer.writeheader()

        countries = sorted(
            folder for folder in INPUT_DIR.iterdir()
            if folder.is_dir()
        )

        for country_number, country_folder in enumerate(countries, 1):
            country = country_folder.name

            output_folder = OUTPUT_DIR / country
            output_folder.mkdir(parents=True, exist_ok=True)

            images = list(country_folder.glob("*.jpg"))

            country_faces = 0
            country_failed = 0

            print(
                f"\n[{country_number}/{len(countries)}] "
                f"{country}: checking {len(images)} images"
            )

            for image_path in images:
                total_images += 1

                image = cv2.imread(str(image_path))

                if image is None:
                    reason = "Could not read image"
                    country_failed += 1
                    total_failed += 1

                    failed_writer.writerow({
                        "nationality": country,
                        "image": str(image_path),
                        "reason": reason
                    })
                    continue

                face = detect_face(image)

                if face is None:
                    reason = "No face detected"
                    country_failed += 1
                    total_failed += 1

                    failed_writer.writerow({
                        "nationality": country,
                        "image": str(image_path),
                        "reason": reason
                    })
                    continue

                face_crop = crop_face(image, face)

                if face_crop is None:
                    reason = "Face crop failed"
                    country_failed += 1
                    total_failed += 1

                    failed_writer.writerow({
                        "nationality": country,
                        "image": str(image_path),
                        "reason": reason
                    })
                    continue

                face_output = output_folder / image_path.name

                if not cv2.imwrite(str(face_output), face_crop):
                    reason = "Could not save face crop"
                    country_failed += 1
                    total_failed += 1

                    failed_writer.writerow({
                        "nationality": country,
                        "image": str(image_path),
                        "reason": reason
                    })
                    continue

                x, y, w, h = face

                writer.writerow({
                    "nationality": country,
                    "source_image": str(image_path.relative_to(ROOT)),
                    "face_image": str(face_output.relative_to(ROOT)),
                    "face_x": x,
                    "face_y": y,
                    "face_width": w,
                    "face_height": h
                })

                country_faces += 1
                total_faces += 1

            print(
                f"  Faces detected: {country_faces}/{len(images)}"
                f" | Rejected: {country_failed}"
            )

    print("\nFACE DETECTION COMPLETED")
    print("Images checked:", total_images)
    print("Faces detected:", total_faces)
    print("Images rejected:", total_failed)
    print("Face folders:", OUTPUT_DIR)
    print("Detection report:", REPORT)
    print("Failure report:", FAILED_REPORT)


if __name__ == "__main__":
    main()
