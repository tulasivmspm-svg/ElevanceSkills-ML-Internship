# AI Car Colour Detection and People Counting
## Live Demo

Try the deployed Car Colour Detection application:

[🚗 Car Colour Detection – Live App](https://car-colour-detection.streamlit.app/)


## Project Overview

This project uses deep learning and computer vision to detect cars in traffic images, classify their colours, count the detected cars, and identify the number of people present.

It combines YOLOv8 for object detection with a fine-tuned ResNet18 model for car colour classification.

## Features

- Detects cars and people in uploaded traffic images.
- Classifies cars into nine colour categories.
- Counts the total number of detected cars.
- Counts the total number of detected people.
- Displays individual car colour counts.
- Draws red rectangles around blue cars.
- Draws blue rectangles around cars of other colours.
- Draws yellow rectangles around people.
- Provides a Streamlit graphical user interface.
- Allows users to preview input images and download annotated results.

## Technologies Used

- Python
- PyTorch and Torchvision
- YOLOv8
- ResNet18
- OpenCV
- Streamlit
- NumPy
- Pillow

## Model Architecture

### Object Detection

YOLOv8n pretrained on the COCO dataset detects cars and people in the input image.

### Car Colour Classification

A ResNet18 convolutional neural network is fine-tuned to classify detected car regions into nine categories:

Black, Blue, Green, Grey, Orange, Red, Silver, White, and Yellow.

## Model Performance

The fine-tuned ResNet18 model achieved the following results on the held-out test dataset:

| Metric | Result |
|---|---:|
| Test Accuracy | 83.57% |
| Macro F1-score | 0.8320 |
| Weighted F1-score | 0.8328 |
| Best Validation Accuracy | 87.34% |

Performance is measured on the car-colour test dataset. Results on real traffic-camera images may differ.

## Project Structure

```text
project_6-Car-Colour-Detection/
│
├── app/
│   └── app.py
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── car_color_resnet18_best.pth
│   ├── car_color_resnet18_finetuned_best.pth
│   ├── training_metrics.json
│   └── finetuning_metrics.json
│
├── outputs/
│
├── src/
│   ├── debug_colour_crops.py
│   ├── detect_cars.py
│   ├── evaluate_color_model.py
│   ├── finetune_color_model.py
│   ├── inspect_dataset.py
│   └── train_color_model.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and navigate to the project folder.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The trained ResNet18 checkpoint and YOLOv8n weights must be present in their expected locations.

## Run the Application

From the Project 6 folder, execute:

```bash
streamlit run app/app.py
```

Upload a traffic image through the interface and select **Detect Cars and People**.

The application displays the original image, annotated detection result, total car count, total people count, and car colour distribution.

## Dataset

The car-colour classification dataset was obtained from Roboflow:

[Car Colors Dataset](https://universe.roboflow.com/shivas-workspace-1eww0/car-colors-1smyc-re454)

Dataset licence: CC BY 4.0.

## Limitations

- Detection and classification performance can vary with image quality, lighting, occlusion, and camera angle.
- Car colour predictions may be less reliable for small or partially visible vehicles.
- The reported classification metrics describe the held-out dataset, not guaranteed real-world traffic performance.
- People counting is based on visible person detections and may miss heavily occluded people.

## Author

Tulsi

AI and Data Science | Machine Learning Internship