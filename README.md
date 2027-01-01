# ElevanceSkills – Machine Learning Internship

A portfolio of **six real-world Machine Learning and Deep Learning projects** developed as part of the ElevanceSkills Machine Learning Internship.

This repository demonstrates practical experience in Python programming, data preprocessing, model training, computer vision, deep learning, model evaluation, and interactive web application development using Streamlit.

---

## Internship Projects

### Project 1 – AI-Based Student Attendance Management System

**Technologies:** Python, PyTorch, CNN, InsightFace, OpenCV, SQLite, Streamlit

An AI-powered attendance management system that combines facial recognition and facial emotion classification.

**Key Features**
- Face detection and student recognition.
- Facial emotion classification using a CNN trained on FER2013.
- Automated attendance recording with date and time.
- Admin and student dashboards.
- Attendance reports with CSV and Excel downloads.
- Configurable attendance window.

**Live Demo:** [Open Attendance System](https://attendance-demo.streamlit.app/)

**Note:** The public demo uses sample accounts and simulated attendance. Face recognition is disabled in the demo.

[View Project 1 Source Code](project_1-Attendence-system/) · [Project README](project_1-Attendence-system/README.md)

---

### Project 2 – AI-Based Animal Detection System

**Technologies:** Python, YOLOv8, Google SpeciesNet, PyTorch, OpenCV, Streamlit

An animal detection and species classification application designed to identify animals in images and videos.

**Key Features**
- Detects multiple animals in images and videos.
- Uses YOLOv8 for object detection.
- Uses Google SpeciesNet for species-level classification.
- Identifies carnivores and herbivores.
- Displays detection counts and classification results.
- Uses different bounding-box colours for animal categories.

**Model Evaluation**
- Precision: 80.68%
- Recall: 79.54%
- mAP@50: 84.94%
- mAP@50–95: 69.12%

**Live Demo:** [Open Animal Detection](https://animal-detection-y4xnkqynxffyww5zrhedwh.streamlit.app/)

[View Project 2 Source Code](project_2-Animal-Detection/) · [Project README](project_2-Animal-Detection/README.md)

---

### Project 3 – AI-Based Drowsiness Detection System

**Technologies:** Python, PyTorch, Torchvision, CNN, MediaPipe, OpenCV, Streamlit

A computer vision application that analyses images and videos to identify possible drowsiness using eye-state classification.

**Key Features**
- Detects multiple faces.
- Classifies eyes as open or closed.
- Identifies Awake, Drowsy and Sleeping states.
- Uses video-based tracking.
- Estimates the age of people classified as sleeping.
- Displays detection summaries and processed videos.

**Model Evaluation**
- Eye-state CNN validation accuracy: 97.30%
- Age-estimation CNN test MAE: 6.22 years
- Age-estimation CNN test RMSE: 8.93 years

**Live Demo:** [Open Drowsiness Detection](https://drowsy-detect.streamlit.app/)

[View Project 3 Source Code](project_3-Drowsiness-Detection/) · [Project README](project_3-Drowsiness-Detection/README.md)

---

### Project 4 – Nationality Detection Model

**Technologies:** Python, PyTorch, ResNet18, CNN, OpenCV, Streamlit

An experimental image analysis application that predicts a nationality category and provides additional visual attribute predictions according to the project requirements.

**Key Features**
- Upload and preview a person's image.
- Predict a country or nationality category.
- Facial emotion classification.
- Age estimation where required.
- Dress-colour estimation where required.
- Interactive Streamlit interface.

**Live Demo:** [Open Nationality Detection](https://nationality-detection.streamlit.app/)

**Important:** Nationality cannot be reliably determined from facial appearance. The classifier is experimental and its predictions should not be treated as a person's actual nationality.

[View Project 4 Source Code](project_4-Nationality-Detection/) · [Project README](project_4-Nationality-Detection/README.md)

---

### Project 5 – Indian Sign Language Detection

**Technologies:** Python, PyTorch, LSTM, MediaPipe, OpenCV, Streamlit, Streamlit WebRTC

A real-time Indian Sign Language recognition application that uses hand landmarks and a Bidirectional LSTM model to recognise selected signs.

**Key Features**
- Real-time webcam-based sign recognition.
- Recognises 15 selected ISL words.
- Extracts hand landmarks using MediaPipe.
- Uses sequential hand-landmark data for classification.
- Displays prediction confidence.
- Applies prediction smoothing for more stable results.
- Operating hours: 6:00 PM – 10:00 PM IST.

**Supported Signs**

Hello, Good Morning, Thank you, Father, Brother, Boy, Girl, Help, Mother, No, Please, Sister, Sorry, Water and Yes.

**Live Demo:** [Open Sign Language Detection](https://basic-sign-language.streamlit.app/)

[View Project 5 Source Code](project_5-Sign-Language-Detection/) · [Project README](project_5-Sign-Language-Detection/README.md)

---

### Project 6 – AI Car Colour Detection and People Counting

**Technologies:** Python, YOLOv8, ResNet18, PyTorch, OpenCV, Streamlit

A computer vision application that detects cars in traffic images, classifies their colours, counts vehicles and identifies people.

**Key Features**
- Detects cars and people using YOLOv8.
- Classifies cars into nine colour categories.
- Counts total detected cars and people.
- Displays colour-wise car counts.
- Draws red rectangles around blue cars.
- Draws blue rectangles around cars of other colours.
- Draws yellow rectangles around people.
- Provides image preview and annotated-image download.

**Model Evaluation – Fine-tuned ResNet18**
- Test accuracy: 83.57%
- Macro F1-score: 0.8320
- Weighted F1-score: 0.8328
- Best validation accuracy: 87.34%

**Live Demo:** [Open Car Colour Detection](https://car-colour-detection.streamlit.app/)

[View Project 6 Source Code](project_6-Car-Colour-Detection/) · [Project README](project_6-Car-Colour-Detection/README.md)

---

## Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Machine Learning | Scikit-learn |
| Computer Vision | OpenCV, MediaPipe |
| Object Detection | YOLOv8 |
| Neural Networks | CNN, ResNet18, LSTM |
| Face Recognition | InsightFace |
| Species Classification | Google SpeciesNet |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Database | SQLite |
| Web Applications | Streamlit, Streamlit WebRTC |
| Development Tools | Git, GitHub, VS Code, Anaconda |

---

## Repository Structure

```text
ElevanceSkills-ML-Internship/
│
├── project_1-Attendence-system/
│
├── project_2-Animal-Detection/
│
├── project_3-Drowsiness-Detection/
│
├── project_4-Nationality-Detection/
│
├── project_5-Sign-Language-Detection/
│
├── project_6-Car-Colour-Detection/
│
├── .devcontainer/
├── .gitignore
├── README.md
└── packages.txt
```

Each project folder contains its own source code, model files where applicable, dependencies and project-specific README.

---

## How to Run the Projects

1. Clone this repository:

```bash
git clone https://github.com/tulasivmspm-svg/ElevanceSkills-ML-Internship.git
```

2. Navigate to the project folder you want to run. For example:

```bash
cd ElevanceSkills-ML-Internship/project_6-Car-Colour-Detection
```

3. Create and activate a suitable Python environment.

4. Install the dependencies using the requirements file provided inside that project.

5. Follow the individual project's README for model files, dataset setup and application launch instructions.

Each project has its own dependencies and execution commands. Refer to its README before running it.

---

## Important Notes

- Dataset files are not necessarily included in this repository because of size and licensing restrictions.
- Some projects require trained model checkpoints and additional assets to be available locally.
- Follow the original dataset licences and terms of use.
- Live applications may have operating-hour restrictions or deployment resource limitations.
- These projects are developed for educational and demonstration purposes. Their predictions should not automatically be treated as professional, medical, biometric or safety-critical decisions.

---

## Author

**Tulasi**  
B.Tech – Artificial Intelligence and Data Science  
Machine Learning Internship – ElevanceSkills

**GitHub:** [tulasivmspm-svg](https://github.com/tulasivmspm-svg)

---

*This repository represents the practical implementation of six machine learning and deep learning projects, covering the complete workflow from dataset preparation and model development to evaluation and web application deployment.*# ElevanceSkills-ML-Internship
Machine Learning Internship – Six real-world ML projects with Python and web applications.
