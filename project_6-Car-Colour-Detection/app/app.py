
import sys
from pathlib import Path

import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detect_cars import detect_cars_and_people


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="AI Car Colour Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 AI Car Colour Detection System")

st.write(
    "Upload a traffic image to detect cars, classify their colours, "
    "and count people."
)

st.info(
    "🔴 Blue cars are marked with red rectangles. "
    "🔵 Other cars are marked with blue rectangles. "
    "🟡 People are marked with yellow rectangles."
)


# ---------------- IMAGE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload a traffic image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

        st.subheader("Input Image")

        st.image(
            image_array,
            caption="Original traffic image",
            use_container_width=True
        )

        if st.button("Detect Cars and People", type="primary"):

            with st.spinner("Detecting cars and people..."):

                image_bgr = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_RGB2BGR
                )

                annotated, car_count, people_count, colour_counts = (
                    detect_cars_and_people(image_bgr)
                )

                annotated_rgb = cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                )

            st.success("Detection completed successfully!")

            # ---------------- RESULTS ----------------

            st.subheader("Detection Summary")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Total Cars", car_count)

            with col2:
                st.metric("Total People", people_count)

            st.subheader("Car Colour Counts")

            active_colours = {
                colour: count
                for colour, count in colour_counts.items()
                if count > 0
            }

            if active_colours:

                cols = st.columns(3)

                for index, (colour, count) in enumerate(
                    active_colours.items()
                ):
                    with cols[index % 3]:
                        st.metric(colour, count)

            else:
                st.info("No cars detected in the uploaded image.")

            # ---------------- ANNOTATED IMAGE ----------------

            st.subheader("Detection Output")

            st.image(
                annotated_rgb,
                caption="Detected cars and people",
                use_container_width=True
            )

            # ---------------- DOWNLOAD ----------------

            success, encoded_image = cv2.imencode(
                ".jpg",
                annotated
            )

            if success:
                st.download_button(
                    label="Download Annotated Image",
                    data=encoded_image.tobytes(),
                    file_name="car_detection_result.jpg",
                    mime="image/jpeg"
                )

    except Exception as error:
        st.error(f"Unable to process the image: {error}")

else:
    st.warning("Please upload a traffic image to begin.")
