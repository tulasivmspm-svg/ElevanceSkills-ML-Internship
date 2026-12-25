# Project 4 – Nationality Detection Model

## Live Demo
[Open Nationality Detection Web App](https://nationality-detection.streamlit.app/)

## Project Overview
This project is an AI-based image analysis application developed using Python, PyTorch and Streamlit. It accepts a person's image, displays a preview and provides predictions for nationality category, facial emotion, age and dress colour according to the project requirements.

**Note:** Nationality cannot be reliably determined from facial appearance. The nationality classifier is experimental and may produce inaccurate or biased predictions. Its output should not be treated as a person's actual nationality.

## Features

- Upload a person's image.
- Preview the uploaded image.
- Predict a country/category using a trained deep learning model.
- Detect facial emotions.
- Estimate age where required.
- Estimate dress colour where required.
- Display results through a Streamlit web interface.

## Output Conditions

| Predicted category | Outputs |
|---|---|
| India | Nationality, age, dress colour and emotion |
| United States | Nationality, age and emotion |
| African countries | African category, predicted country, dress colour and emotion |
| Other countries | Nationality and emotion |

## Technologies Used

- Python
- PyTorch
- Torchvision
- Streamlit
- OpenCV
- NumPy
- Pillow
- ResNet18
- Convolutional Neural Networks (CNN)

## Models Used

- **Nationality Detection:** Fine-tuned ResNet18 model.
- **Emotion Detection:** CNN model trained using FER2013.
- **Age Estimation:** CNN model trained using UTKFace.
- **Dress Colour:** Image-processing-based colour estimation.

## Dataset

The project uses:
- Nationality image dataset containing 32 country categories.
- FER2013 for facial emotion recognition.
- UTKFace for age estimation.

## Project Structure

```text
project_4-Nationality-Detection/
│
├── app/
│   ├── app.py
│   └── requirements.txt
│
├── models/
│   ├── nationality_resnet18_balanced.pth
│   └── emotion_cnn_augmented.pth
│
├── src/
│   ├── age_model.py
│   ├── dress_color.py
│   ├── emotion_model.py
│   ├── face_emotion.py
│   └── train_nationality_model.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run Locally

1. Clone the repository.
2. Open the Project 4 folder.
3. Install the required packages:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app/app.py
```

## Limitations

- Nationality predictions are experimental and have limited accuracy.
- Age and dress colour are estimates.
- Emotion predictions may not always reflect a person's actual emotional state.
- Results depend on image quality, lighting and face visibility.

## Developer

Developed as part of the ElevanceSkills Machine Learning Internship.

## Live Application

https://nationality-detection.streamlit.app/