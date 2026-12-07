
import sys
import cv2
import json
import io
import numpy as np
import imageio_ffmpeg

from pathlib import Path
from contextlib import redirect_stdout

import face_eye_detection as model


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SLEEPING_THRESHOLD = 1.5
DROWSY_THRESHOLD = 0.5

PROCESSING_FPS = 6

MAX_TRACK_GAP = 2.0
CLOSED_CONTINUITY_GAP = 0.75


# --------------------------------------------------
# 2. BOX UTILITIES
# --------------------------------------------------

def get_box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def get_box_size(box):
    x1, y1, x2, y2 = box
    return (max(1, x2 - x1), max(1, y2 - y1))


def get_box_diagonal(box):
    width, height = get_box_size(box)
    return (width ** 2 + height ** 2) ** 0.5


def predict_box_center(track, time_gap):
    center_x, center_y = get_box_center(track["box"])
    velocity_x, velocity_y = track["velocity"]

    return (
        center_x + velocity_x * time_gap,
        center_y + velocity_y * time_gap
    )


# --------------------------------------------------
# 3. CLASSIFY FACES IN ONE VIDEO FRAME
# --------------------------------------------------

def classify_frame_faces(frame):

    working_image = cv2.resize(
        frame,
        None,
        fx=model.UPSCALE_FACTOR,
        fy=model.UPSCALE_FACTOR,
        interpolation=cv2.INTER_CUBIC
    )

    height, width = working_image.shape[:2]

    with redirect_stdout(io.StringIO()):
        detected_faces = model.detect_faces_in_regions(
            working_image
        )

    results = []

    for face in detected_faces:

        x1, y1, x2, y2 = face["box"]
        landmarks = face["landmarks"]

        face_width = x2 - x1
        face_height = y2 - y1

        pad_x = int(face_width * 0.15)
        pad_y = int(face_height * 0.15)

        fx1 = max(0, x1 - pad_x)
        fy1 = max(0, y1 - pad_y)
        fx2 = min(width, x2 + pad_x)
        fy2 = min(height, y2 + pad_y)

        face_crop = working_image[fy1:fy2, fx1:fx2]

        right_eye = model.crop_eye(
            working_image,
            landmarks,
            model.RIGHT_EYE_CONTOUR
        )

        left_eye = model.crop_eye(
            working_image,
            landmarks,
            model.LEFT_EYE_CONTOUR
        )

        right_ear = model.calculate_ear(
            landmarks,
            model.RIGHT_EAR_POINTS,
            width,
            height
        )

        left_ear = model.calculate_ear(
            landmarks,
            model.LEFT_EAR_POINTS,
            width,
            height
        )

        right_cnn, _ = model.predict_eye_state(right_eye)
        left_cnn, _ = model.predict_eye_state(left_eye)

        right_state, _ = model.combine_eye_predictions(
            right_cnn,
            right_ear
        )

        left_state, _ = model.combine_eye_predictions(
            left_cnn,
            left_ear
        )

        both_closed = (
            right_state == "Closed"
            and left_state == "Closed"
        )

        results.append({
            "box": (x1, y1, x2, y2),
            "both_closed": both_closed,
            "face_crop": face_crop.copy()
        })

    return working_image, results


# --------------------------------------------------
# 4. IMPROVED PERSON TRACKING
# --------------------------------------------------

def match_track(detection, tracks, timestamp, used_tracks):

    detection_box = detection["box"]
    detection_center = get_box_center(detection_box)
    detection_diagonal = get_box_diagonal(detection_box)

    best_track_id = None
    best_score = -1

    for track_id, track in tracks.items():

        if track_id in used_tracks:
            continue

        time_gap = timestamp - track["last_seen"]

        if time_gap < 0 or time_gap > MAX_TRACK_GAP:
            continue

        old_box = track["box"]

        predicted_x, predicted_y = predict_box_center(
            track,
            time_gap
        )

        dx = detection_center[0] - predicted_x
        dy = detection_center[1] - predicted_y

        center_distance = (dx ** 2 + dy ** 2) ** 0.5

        old_diagonal = get_box_diagonal(old_box)

        reference_size = max(
            detection_diagonal,
            old_diagonal,
            30
        )

        normalized_distance = center_distance / reference_size

        old_width, old_height = get_box_size(old_box)
        new_width, new_height = get_box_size(detection_box)

        width_ratio = max(
            old_width / new_width,
            new_width / old_width
        )

        height_ratio = max(
            old_height / new_height,
            new_height / old_height
        )

        size_ratio = max(width_ratio, height_ratio)

        iou = model.calculate_iou(
            detection_box,
            old_box
        )

        if normalized_distance > 2.5:
            continue

        if size_ratio > 2.5:
            continue

        distance_score = max(
            0,
            1 - normalized_distance / 2.5
        )

        score = (
            0.60 * distance_score
            + 0.40 * iou
        )

        if score > best_score:
            best_score = score
            best_track_id = track_id

    if best_score >= 0.25:
        return best_track_id

    return None


# --------------------------------------------------
# 5. CREATE A NEW TRACK
# --------------------------------------------------

def create_track(detection, timestamp):

    return {
        "box": detection["box"],
        "last_seen": timestamp,
        "velocity": (0.0, 0.0),
        "last_eye_closed": False,
        "closed_duration": 0,
        "status": "Awake",
        "age": None
    }


# --------------------------------------------------
# 6. UPDATE TRACK AND TEMPORAL EYE STATUS
# --------------------------------------------------

def update_track(
    track,
    detection,
    timestamp,
    sample_interval
):

    both_closed = detection["both_closed"]

    previous_box = track["box"]
    previous_timestamp = track["last_seen"]

    elapsed_time = timestamp - previous_timestamp

    if elapsed_time > 0:

        old_center = get_box_center(previous_box)
        new_center = get_box_center(detection["box"])

        new_velocity_x = (
            new_center[0] - old_center[0]
        ) / elapsed_time

        new_velocity_y = (
            new_center[1] - old_center[1]
        ) / elapsed_time

        old_velocity_x, old_velocity_y = track["velocity"]

        velocity_x = (
            0.6 * old_velocity_x
            + 0.4 * new_velocity_x
        )

        velocity_y = (
            0.6 * old_velocity_y
            + 0.4 * new_velocity_y
        )

        track["velocity"] = (
            velocity_x,
            velocity_y
        )

    if both_closed:

        if (
            track["last_eye_closed"]
            and elapsed_time <= CLOSED_CONTINUITY_GAP
        ):
            track["closed_duration"] += elapsed_time

        else:
            track["closed_duration"] = sample_interval

    else:
        track["closed_duration"] = 0

    track["last_eye_closed"] = both_closed
    track["last_seen"] = timestamp
    track["box"] = detection["box"]

    if track["closed_duration"] >= SLEEPING_THRESHOLD:

        track["status"] = "Sleeping"

        if track["age"] is None:
            track["age"] = model.predict_age(
                detection["face_crop"]
            )

    elif track["closed_duration"] >= DROWSY_THRESHOLD:
        track["status"] = "Drowsy"

    else:
        track["status"] = "Awake"


# --------------------------------------------------
# 7. DRAW RESULTS
# --------------------------------------------------

def draw_results(frame, tracks, current_ids):

    annotated = frame.copy()
    scale = model.UPSCALE_FACTOR

    colors = {
        "Awake": (0, 200, 0),
        "Drowsy": (0, 165, 255),
        "Sleeping": (0, 0, 255)
    }

    for track_id in current_ids:

        track = tracks[track_id]

        x1, y1, x2, y2 = track["box"]

        x1 = int(x1 / scale)
        y1 = int(y1 / scale)
        x2 = int(x2 / scale)
        y2 = int(y2 / scale)

        color = colors[track["status"]]

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            4
        )

        label = f"Person {track_id}: {track['status']}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.95
        thickness = 3
        padding = 8

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        label_top = max(
            0,
            y1 - text_height - baseline - padding * 2
        )

        label_bottom = (
            label_top + text_height + baseline + padding * 2
        )

        label_right = min(
            annotated.shape[1] - 1,
            x1 + text_width + padding * 2
        )

        cv2.rectangle(
            annotated,
            (x1, label_top),
            (label_right, label_bottom),
            color,
            -1
        )

        cv2.putText(
            annotated,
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

        if (
            track["status"] == "Sleeping"
            and track["age"] is not None
        ):

            age_label = (
                f"Approx age: {track['age']} years"
            )

            age_scale = 0.85
            age_thickness = 3

            (age_width, age_height), age_baseline = cv2.getTextSize(
                age_label,
                font,
                age_scale,
                age_thickness
            )

            age_top = min(
                annotated.shape[0] - age_height - age_baseline - 10,
                y2 + 5
            )

            age_bottom = (
                age_top + age_height + age_baseline + 10
            )

            cv2.rectangle(
                annotated,
                (x1, age_top),
                (
                    min(
                        annotated.shape[1] - 1,
                        x1 + age_width + 16
                    ),
                    age_bottom
                ),
                color,
                -1
            )

            cv2.putText(
                annotated,
                age_label,
                (x1 + 8, age_bottom - age_baseline - 5),
                font,
                age_scale,
                (255, 255, 255),
                age_thickness,
                cv2.LINE_AA
            )

    awake = sum(
        tracks[i]["status"] == "Awake"
        for i in current_ids
    )

    drowsy = sum(
        tracks[i]["status"] == "Drowsy"
        for i in current_ids
    )

    sleeping = sum(
        tracks[i]["status"] == "Sleeping"
        for i in current_ids
    )

    summary = (
        f"People: {len(current_ids)}  "
        f"Awake: {awake}  "
        f"Drowsy: {drowsy}  "
        f"Sleeping: {sleeping}"
    )

    cv2.rectangle(
        annotated,
        (0, 0),
        (annotated.shape[1], 60),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        annotated,
        summary,
        (12, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return annotated, sleeping


# --------------------------------------------------
# 8. PROCESS VIDEO
# --------------------------------------------------

def process_video(video_path):

    video_path = Path(video_path)

    if not video_path.exists():
        print("Video not found:", video_path)
        return

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Unable to open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    skip_frames = max(
        1,
        round(fps / PROCESSING_FPS)
    )

    sample_interval = skip_frames / fps
    actual_processing_fps = fps / skip_frames

    print("\nVIDEO INFORMATION")
    print("-" * 40)
    print("Resolution:", width, "x", height)
    print("Original FPS:", round(fps, 2))
    print("Frames:", frame_count)
    print("Analysis FPS:", round(actual_processing_fps, 2))

    output_path = OUTPUT_DIR / (
        video_path.stem + "_processed.mp4"
    )

    summary_path = OUTPUT_DIR / (
        video_path.stem + "_summary.json"
    )

    # H.264 encoding for browser-compatible MP4 playback.
    writer = imageio_ffmpeg.write_frames(
        str(output_path),
        (width, height),
        fps=fps,
        codec="libx264",
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="warning",
        output_params=[
            "-movflags",
            "+faststart",
            "-vf",
            "crop=trunc(iw/2)*2:trunc(ih/2)*2"
        ]
    )

    try:
        writer.send(None)

    except Exception:
        cap.release()
        writer.close()
        raise

    tracks = {}
    next_track_id = 1
    sleeping_history = {}

    frame_number = 0
    processed_frames = 0
    peak_sleeping_count = 0
    last_annotated = None

    print("\nProcessing video...")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_number / fps

            if frame_number % skip_frames == 0:

                _, detections = classify_frame_faces(frame)

                used_tracks = set()
                current_ids = []

                for detection in detections:

                    track_id = match_track(
                        detection,
                        tracks,
                        timestamp,
                        used_tracks
                    )

                    if track_id is None:

                        track_id = next_track_id
                        next_track_id += 1

                        tracks[track_id] = create_track(
                            detection,
                            timestamp
                        )

                    update_track(
                        tracks[track_id],
                        detection,
                        timestamp,
                        sample_interval
                    )

                    used_tracks.add(track_id)
                    current_ids.append(track_id)

                    if tracks[track_id]["status"] == "Sleeping":

                        sleeping_history[track_id] = {
                            "person": track_id,
                            "estimated_age": tracks[track_id]["age"]
                        }

                last_annotated, sleeping_count = draw_results(
                    frame,
                    tracks,
                    current_ids
                )

                peak_sleeping_count = max(
                    peak_sleeping_count,
                    sleeping_count
                )

                processed_frames += 1

                if processed_frames % 10 == 0:

                    print(
                        "Processed frames:",
                        processed_frames,
                        "| Current people:",
                        len(current_ids),
                        "| Unique IDs:",
                        next_track_id - 1
                    )

            # Write every frame to maintain the original duration.
            frame_to_write = (
                last_annotated
                if last_annotated is not None
                else frame
            )

            # imageio-ffmpeg expects a contiguous BGR frame here.
            frame_to_write = np.ascontiguousarray(
                frame_to_write,
                dtype=np.uint8
            )

            writer.send(frame_to_write)

            frame_number += 1

    finally:
        cap.release()
        writer.close()

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    summary = {
        "video": video_path.name,
        "total_unique_people_detected": next_track_id - 1,
        "peak_sleeping_count": peak_sleeping_count,
        "people_who_reached_sleeping_status": list(
            sleeping_history.values()
        ),
        "processed_frames": processed_frames,
        "analysis_fps": round(
            actual_processing_fps,
            2
        ),
        "sleeping_threshold_seconds": SLEEPING_THRESHOLD
    }

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nVIDEO PROCESSING COMPLETED")
    print("-" * 40)
    print("Unique people detected:", next_track_id - 1)
    print("Peak sleeping count:", peak_sleeping_count)
    print("Processed frames:", processed_frames)
    print("Output video:", output_path)
    print("Summary:", summary_path)

    print("\nSleeping person estimates:")

    for person in sleeping_history.values():
        print(person)


# --------------------------------------------------
# 9. MAIN
# --------------------------------------------------

def main():

    if len(sys.argv) < 2:

        print(
            'Usage: python src/video_drowsiness_detection.py "video_path"'
        )

        return

    process_video(sys.argv[1])


if __name__ == "__main__":
    main()
