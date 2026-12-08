# AI-Based Drowsiness Detection System

An AI-powered drowsiness detection system that analyzes images and videos to identify people, classify their eye states, estimate the age of sleeping people, and display detection summaries.

## 🚀 Live Demo

Try the deployed application here:

[AI-Based Drowsiness Detection System](https://drowsy-detect.streamlit.app/)

## Features

- Detect multiple faces in an image or video.
- Classify eye states as open or closed.
- Identify Awake, Drowsy, and Sleeping states using video-based tracking.
- Highlight sleeping people with red bounding boxes.
- Estimate the age of people classified as sleeping.
- Display total people detected and sleeping-person counts.
- Show image and video previews.
- Display detection summaries through Streamlit popups.
- Play processed videos directly in the application.

## Technologies Used

- Python
- PyTorch and Torchvision
- OpenCV
- MediaPipe Face Landmarker
- Streamlit
- NumPy, Pandas and Scikit-learn
- ImageIO-FFmpeg

## Machine Learning Models

### 1. Eye State Classification

- Dataset: MRL Eye Dataset
- Classes: Open and Closed
- Input image size: 64 × 64 grayscale
- A CNN model was trained to classify eye states.
- Dataset was divided into training, validation and testing sets using subject-wise splitting.

### 2. Age Estimation

- Dataset: UTKFace
- Input image size: 128 × 128 RGB
- A CNN regression model was trained to estimate age.
- Dataset was divided into training, validation and testing sets.

## Evaluation Results

| Model | Evaluation metric | Result |
|---|---|---:|
| Eye State CNN | Best validation accuracy | 97.30% |
| Age Estimation CNN | Test MAE | 6.22 years |
| Age Estimation CNN | Test RMSE | 8.93 years |
| Age Estimation CNN | Test R² | 0.8283 |

Age predictions are approximate estimates and should not be treated as exact ages.

## Project Structure

```text
project_3-Drowsiness-Detection/
├── app/
│   └── streamlit_app.py
├── dataset/
├── docs/
├── models/
│   ├── eye_state_cnn.pth
│   ├── age_estimation_cnn.pth
│   └── face_landmarker.task
├── outputs/
├── src/
│   ├── check_datasets.py
│   ├── prepare_mrl_dataset.py
│   ├── train_eye_model.py
│   ├── evaluate_eye_model.py
│   ├── prepare_age_dataset.py
│   ├── train_age_model.py
│   ├── evaluate_age_model.py
│   ├── face_eye_detection.py
│   └── video_drowsiness_detection.py
├── test_inputs/
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/tulasivmspm-svg/ElevanceSkills-ML-Internship.git
```

2. Open the Project 3 folder:

```bash
cd ElevanceSkills-ML-Internship/project_3-Drowsiness-Detection
```

3. Create and activate a virtual environment:

```bash
python -m venv drowsiness_env
```

Windows:

```bash
drowsiness_env\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Make sure the trained model files and MediaPipe Face Landmarker asset are available in the `models/` folder.

## Run the Application

From the Project 3 folder, execute:

```bash
streamlit run app/streamlit_app.py
```

Upload an image or video through the application to start detection.

## Important Notes

- Eye closure is used as an indicator of possible drowsiness; it does not independently prove that a person is asleep.
- Age predictions are approximate.
- The system is an educational machine learning project and is not a certified vehicle safety or medical system.
- The raw datasets are not included in this GitHub repository. Users must obtain them separately and follow their respective dataset licenses and terms of use.
- Verify the UTKFace dataset's usage and redistribution terms before using it commercially or redistributing it.

## Project Purpose

Developed as part of the ElevanceSkills Machine Learning Internship to apply dataset preprocessing, CNN model training, evaluation, computer vision, video processing and Streamlit application development.