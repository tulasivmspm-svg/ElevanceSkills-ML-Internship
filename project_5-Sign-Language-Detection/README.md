# Indian Sign Language Detection

A real-time Indian Sign Language (ISL) recognition application that uses computer vision and deep learning to recognize selected sign language words through a webcam.

## Live Demo

**Streamlit App:** https://basic-sign-language.streamlit.app/

## Project Overview

This project recognizes 15 selected Indian Sign Language words using hand landmark detection and a deep learning-based LSTM model.

The application captures webcam frames, extracts hand landmarks using MediaPipe, and predicts the corresponding sign.

## Features

- Real-time webcam-based sign recognition.
- Recognition of 15 selected ISL words.
- Hand landmark extraction using MediaPipe.
- Bidirectional LSTM-based classification model.
- Prediction confidence display.
- Prediction smoothing to reduce unstable predictions.
- Operating hours: 6:00 PM – 10:00 PM IST.

## Supported Signs

1. Hello
2. Good Morning
3. Thank you
4. Father
5. Brother
6. Boy
7. Girl
8. Help
9. Mother
10. No
11. Please
12. Sister
13. Sorry
14. Water
15. Yes

## Technologies Used

- Python
- PyTorch
- OpenCV
- MediaPipe
- NumPy
- Streamlit
- Streamlit WebRTC
- LSTM (Long Short-Term Memory)

## Model Details

- Model architecture: Bidirectional LSTM
- Input: Hand landmark sequences
- Number of classes: 15
- Landmark extraction: MediaPipe Hands
- Sequence length: 30 frames
- Input features: 126 hand landmark features per frame.

## Project Structure

```text
project_5-Sign-Language-Detection/
│
├── app/
│   ├── app.py
│   └── requirements.txt
│
├── models/
│   └── isl_lstm_v5_best.pth
│
├── src/
│   └── predict.py
│
├── .python-version
└── README.md
```

## Installation and Usage

1. Clone the repository:

```bash
git clone https://github.com/tulasivmspm-svg/ElevanceSkills-ML-Internship.git
```

2. Navigate to the project folder:

```bash
cd ElevanceSkills-ML-Internship/project_5-Sign-Language-Detection
```

3. Install dependencies:

```bash
pip install -r app/requirements.txt
```

4. Run the application:

```bash
streamlit run app/app.py
```

Allow webcam access when prompted by your browser.

## Dataset

The project uses selected samples from the INCLUDE Indian Sign Language dataset, along with additional webcam recordings.

The dataset and training artifacts are not included in the deployment commit.

## Limitations

- The model recognizes only the 15 selected words.
- Prediction accuracy can vary with lighting, hand positioning, movement, and individual signing styles.
- This is an educational project and is not intended to replace professional sign language interpretation.

## Author

Developed as part of the ElevanceSkills Machine Learning Internship.

## Live Application

https://basic-sign-language.streamlit.app/