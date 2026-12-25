
import sys
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image, ImageDraw

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.face_emotion import detect_faces_and_emotions
from src.age_model import predict_age
from src.dress_color import predict_dress_color


# --------------------------------------------------
# STREAMLIT PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="AI Nationality Detection",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 AI-Based Nationality and Emotion Detection")

st.write(
    "Upload a person's image to estimate nationality, "
    "emotion, and the additional attributes required by the project."
)

st.info(
    "This is an experimental image-classification system. "
    "Nationality cannot be reliably determined from facial appearance."
)


# --------------------------------------------------
# DEVICE AND COUNTRY GROUPS
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AFRICAN_COUNTRIES = {
    "algeria",
    "cameroon",
    "egypt",
    "ghana",
    "kenya",
    "morocco",
    "nigeria",
    "senegal",
    "south_africa",
    "tunisia"
}


def format_country(country):
    return country.replace("_", " ").title()


# --------------------------------------------------
# LOAD NATIONALITY MODEL
# --------------------------------------------------

@st.cache_resource
def load_nationality_model():

    model_path = ROOT / "models" / "nationality_resnet18_balanced.pth"

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=False
    )

    class_names = checkpoint["class_names"]

    model = models.resnet18(weights=None)

    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, len(class_names))
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    image_transform = transforms.Compose([
        transforms.Resize(180),
        transforms.CenterCrop(160),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return model, class_names, image_transform


# --------------------------------------------------
# NATIONALITY PREDICTION - TOP 5
# --------------------------------------------------

def predict_nationality(face_image, model, class_names, image_transform):

    image_tensor = image_transform(face_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    top_values, top_indices = torch.topk(
        probabilities,
        k=min(5, len(class_names))
    )

    predictions = []

    for value, index in zip(top_values, top_indices):
        predictions.append({
            "country": class_names[index.item()],
            "confidence": value.item() * 100
        })

    return predictions


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("📷 Upload Image")

uploaded_file = st.file_uploader(
    "Choose a person's image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns(2)

    with left:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with right:
        st.subheader("Analysis")
        st.write("Click below to analyze the uploaded image.")

        analyze = st.button(
            "Analyze Image",
            type="primary",
            use_container_width=True
        )

    if analyze:

        with st.spinner("Analyzing image. Please wait..."):

            try:
                # Load nationality model
                model, class_names, image_transform = load_nationality_model()

                # Detect faces and emotions
                face_results = detect_faces_and_emotions(image)

                if not face_results:

                    st.error(
                        "No face detected. Please upload a clear image "
                        "with a visible face."
                    )

                else:

                    # Select the largest detected face
                    selected_face = max(
                        face_results,
                        key=lambda face: face["box"][2] * face["box"][3]
                    )

                    x, y, w, h = selected_face["box"]

                    # Crop face
                    face_crop = image.crop((
                        max(0, x),
                        max(0, y),
                        min(image.width, x + w),
                        min(image.height, y + h)
                    ))

                    # Predict top 5 nationalities
                    top_predictions = predict_nationality(
                        face_crop,
                        model,
                        class_names,
                        image_transform
                    )

                    # Highest-scoring prediction
                    country = top_predictions[0]["country"]
                    nationality_confidence = top_predictions[0]["confidence"]

                    country_key = country.lower().replace(" ", "_")

                    # Predict emotion
                    emotion = selected_face["emotion"]
                    emotion_confidence = selected_face["confidence"]

                    # Draw face rectangle
                    preview = image.copy()
                    draw = ImageDraw.Draw(preview)

                    draw.rectangle(
                        (x, y, x + w, y + h),
                        outline="lime",
                        width=4
                    )

                    # --------------------------------------------------
                    # DISPLAY RESULTS
                    # --------------------------------------------------

                    st.divider()
                    st.subheader("📊 Prediction Results")

                    result_left, result_right = st.columns(2)

                    with result_left:

                        st.image(
                            preview,
                            caption="Detected face",
                            use_container_width=True
                        )

                    with result_right:

                        # Nationality display
                        if country_key in AFRICAN_COUNTRIES:

                            st.success("Nationality: African")

                            st.write(
                                f"**Predicted country:** "
                                f"{format_country(country)}"
                            )

                        else:

                            st.success(
                                f"**Predicted nationality:** "
                                f"{format_country(country)}"
                            )

                        st.metric(
                            "Model confidence",
                            f"{nationality_confidence:.2f}%"
                        )

                        # Show top five predictions
                        with st.expander("View top 5 nationality predictions"):

                            for prediction in top_predictions:

                                st.write(
                                    f"**{format_country(prediction['country'])}:** "
                                    f"{prediction['confidence']:.2f}%"
                                )

                        # Emotion
                        st.write(f"**Emotion:** {emotion.title()}")

                        st.write(
                            f"**Emotion confidence:** "
                            f"{emotion_confidence:.2f}%"
                        )

                        # --------------------------------------------------
                        # INDIA: AGE + DRESS COLOUR + EMOTION
                        # --------------------------------------------------

                        if country_key == "india":

                            st.divider()
                            st.subheader("Additional Predictions")

                            age = predict_age(face_crop)

                            dress = predict_dress_color(
                                image,
                                selected_face["box"]
                            )

                            st.write(
                                f"**Estimated age:** {age:.1f} years"
                            )

                            st.write(
                                f"**Estimated dress colour:** "
                                f"{dress['dress_color']}"
                            )

                        # --------------------------------------------------
                        # UNITED STATES: AGE + EMOTION
                        # --------------------------------------------------

                        elif country_key == "united_states_of_america":

                            st.divider()
                            st.subheader("Additional Prediction")

                            age = predict_age(face_crop)

                            st.write(
                                f"**Estimated age:** {age:.1f} years"
                            )

                        # --------------------------------------------------
                        # AFRICAN COUNTRIES: DRESS COLOUR + EMOTION
                        # --------------------------------------------------

                        elif country_key in AFRICAN_COUNTRIES:

                            st.divider()
                            st.subheader("Additional Prediction")

                            dress = predict_dress_color(
                                image,
                                selected_face["box"]
                            )

                            st.write(
                                f"**Estimated dress colour:** "
                                f"{dress['dress_color']}"
                            )

                        # --------------------------------------------------
                        # OTHER COUNTRIES: NATIONALITY + EMOTION
                        # --------------------------------------------------

                        else:

                            st.caption(
                                "No additional attributes are required "
                                "for this nationality."
                            )

                    # --------------------------------------------------
                    # CONFIDENCE WARNING
                    # --------------------------------------------------

                    if nationality_confidence < 35:

                        st.warning(
                            "The nationality model has low confidence "
                            "for this prediction. Please treat the result "
                            "as uncertain."
                        )

                    st.caption(
                        "Age and dress colour are estimates. "
                        "Model confidence is not proof of actual nationality."
                    )

            except Exception as error:

                st.error(f"An error occurred during analysis: {error}")

else:

    st.info("Upload an image to begin.")
