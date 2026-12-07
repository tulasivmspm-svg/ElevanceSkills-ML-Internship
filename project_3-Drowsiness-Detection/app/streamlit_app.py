
import sys
import json
import uuid
from pathlib import Path

import cv2
import numpy as np
import streamlit as st


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
SRC_DIR = PROJECT_DIR / "src"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import face_eye_detection as image_model
import video_drowsiness_detection as video_model


# --------------------------------------------------
# 2. STREAMLIT PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="AI Drowsiness Detection System",
    page_icon="😴",
    layout="wide"
)


# --------------------------------------------------
# 3. SUMMARY POPUPS
# --------------------------------------------------

@st.dialog("Image Detection Summary")
def show_image_summary(results):

    total_people = len(results)

    closed_people = [
        person for person in results
        if person["eye_status"] == "Both Eyes Closed"
    ]

    st.metric("Total people detected", total_people)
    st.metric("People with both eyes closed", len(closed_people))

    st.warning(
        "An image only shows eye status at one moment. "
        "It cannot confirm whether someone is actually sleeping."
    )

    if closed_people:

        st.subheader("Approximate age estimates")

        for person in closed_people:

            age = person.get("estimated_age")

            if age is not None:
                st.write(
                    f"Person {person['person']}: approximately {age} years"
                )
            else:
                st.write(
                    f"Person {person['person']}: age unavailable"
                )

    else:
        st.success("No person with both eyes closed was detected.")


@st.dialog("Video Detection Summary")
def show_video_summary(summary):

    total_people = summary.get(
        "total_unique_people_detected", 0
    )

    peak_sleeping = summary.get(
        "peak_sleeping_count", 0
    )

    sleeping_people = summary.get(
        "people_who_reached_sleeping_status", []
    )

    col1, col2 = st.columns(2)

    col1.metric("Total unique people", total_people)
    col2.metric("Peak sleeping count", peak_sleeping)

    st.subheader("People identified as sleeping")

    if sleeping_people:

        for person in sleeping_people:

            age = person.get("estimated_age")
            person_id = person.get("person", "Unknown")

            if age is not None:
                st.write(
                    f"Person {person_id}: approximately {age} years"
                )
            else:
                st.write(
                    f"Person {person_id}: age unavailable"
                )

    else:
        st.info("No person reached the sleeping threshold.")

    st.caption(
        "Sleeping status is estimated from sustained eye closure "
        "during video processing. It is not a medical diagnosis."
    )


# --------------------------------------------------
# 4. APPLICATION HEADER
# --------------------------------------------------

st.title("😴 AI-Based Drowsiness Detection System")

st.write(
    "Detect people, analyze eye status, and identify sustained "
    "eye closure in images and videos."
)

st.divider()

st.subheader("Choose Input Type")

input_type = st.radio(
    "Select what you want to process:",
    ["Image", "Video"],
    horizontal=True
)


# --------------------------------------------------
# 5. IMAGE PROCESSING
# --------------------------------------------------

if input_type == "Image":

    st.subheader("Image Drowsiness Detection")

    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_upload"
    )

    if uploaded_image is not None:

        image_bytes = uploaded_image.getvalue()

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        original_image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if original_image is None:

            st.error("Unable to read the uploaded image.")

        else:

            st.subheader("Input Image")

            st.image(
                cv2.cvtColor(
                    original_image,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Uploaded image",
                use_container_width=True
            )

            if st.button(
                "Process Image",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Detecting people and analyzing their eyes..."
                    ):

                        annotated_image, results = (
                            image_model.detect_faces_and_classify(
                                original_image.copy()
                            )
                        )

                    st.success("Image processing completed!")

                    st.subheader("Detection Output")

                    st.image(
                        cv2.cvtColor(
                            annotated_image,
                            cv2.COLOR_BGR2RGB
                        ),
                        caption="Annotated detection result",
                        use_container_width=True
                    )

                    total_people = len(results)

                    closed_people = sum(
                        person["eye_status"] == "Both Eyes Closed"
                        for person in results
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Total people detected",
                        total_people
                    )

                    col2.metric(
                        "Both eyes closed",
                        closed_people
                    )

                    success, encoded_image = cv2.imencode(
                        ".jpg",
                        annotated_image
                    )

                    if success:

                        st.download_button(
                            "Download Processed Image",
                            data=encoded_image.tobytes(),
                            file_name="drowsiness_detection_result.jpg",
                            mime="image/jpeg",
                            use_container_width=True
                        )

                    show_image_summary(results)

                except Exception as error:

                    st.error(
                        f"Image processing failed: {error}"
                    )


# --------------------------------------------------
# 6. VIDEO PROCESSING
# --------------------------------------------------

elif input_type == "Video":

    st.subheader("Video Drowsiness Detection")

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    if uploaded_video is not None:

        video_bytes = uploaded_video.getvalue()

        st.subheader("Input Video")

        st.video(
            video_bytes,
            format="video/mp4"
        )

        if st.button(
            "Process Video",
            type="primary",
            use_container_width=True
        ):

            video_suffix = Path(
                uploaded_video.name
            ).suffix.lower()

            unique_name = (
                f"streamlit_upload_{uuid.uuid4().hex}"
            )

            input_video_path = (
                OUTPUT_DIR / f"{unique_name}{video_suffix}"
            )

            output_video_path = (
                OUTPUT_DIR / f"{unique_name}_processed.mp4"
            )

            summary_path = (
                OUTPUT_DIR / f"{unique_name}_summary.json"
            )

            try:

                with open(input_video_path, "wb") as file:
                    file.write(video_bytes)

                with st.spinner(
                    "Processing video. This may take some time..."
                ):

                    video_model.process_video(
                        str(input_video_path)
                    )

                if not output_video_path.exists():

                    st.error(
                        "Processed video was not created. "
                        "Check the terminal for errors."
                    )

                elif not summary_path.exists():

                    st.error(
                        "Video summary file was not created."
                    )

                else:

                    with open(
                        summary_path,
                        "r",
                        encoding="utf-8"
                    ) as file:

                        summary = json.load(file)

                    # Read the H.264 MP4 into memory.
                    processed_video_bytes = (
                        output_video_path.read_bytes()
                    )

                    st.success("Video processing completed!")

                    st.subheader("Processed Video")

                    # Display directly in the Streamlit page.
                    st.video(
                        processed_video_bytes,
                        format="video/mp4"
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Total unique people",
                        summary.get(
                            "total_unique_people_detected", 0
                        )
                    )

                    col2.metric(
                        "Peak sleeping count",
                        summary.get(
                            "peak_sleeping_count", 0
                        )
                    )

                    st.download_button(
                        "Download Processed Video",
                        data=processed_video_bytes,
                        file_name="drowsiness_detection_processed.mp4",
                        mime="video/mp4",
                        use_container_width=True
                    )

                    show_video_summary(summary)

            except Exception as error:

                st.error(
                    f"Video processing failed: {error}"
                )

            finally:

                if input_video_path.exists():
                    input_video_path.unlink()


# --------------------------------------------------
# 7. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Based Drowsiness Detection System | "
    "Eye State CNN + EAR + Age Estimation CNN + MediaPipe"
)
