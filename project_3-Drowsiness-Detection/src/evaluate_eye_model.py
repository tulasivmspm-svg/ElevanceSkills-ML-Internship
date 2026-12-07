
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "dataset" / "splits"
MODEL_PATH = PROJECT_DIR / "models" / "eye_state_cnn.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 64
BATCH_SIZE = 64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)


# --------------------------------------------------
# 2. IMAGE TRANSFORMATION
# --------------------------------------------------

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# --------------------------------------------------
# 3. TEST DATASET
# --------------------------------------------------

class EyeDataset(Dataset):

    def __init__(self, csv_path, transform=None):
        self.data = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = PROJECT_DIR / row["image_path"]
        label = int(row["label"])

        image = Image.open(image_path).convert("L")

        if self.transform:
            image = self.transform(image)

        return image, label


test_dataset = EyeDataset(
    DATA_DIR / "test.csv",
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(test_dataset))


# --------------------------------------------------
# 4. CNN ARCHITECTURE
# --------------------------------------------------

class EyeStateCNN(nn.Module):

    def __init__(self):
        super(EyeStateCNN, self).__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Dropout(0.25)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# --------------------------------------------------
# 5. LOAD BEST TRAINED MODEL
# --------------------------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = EyeStateCNN().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best trained model loaded successfully!")


# --------------------------------------------------
# 6. MAKE TEST PREDICTIONS
# --------------------------------------------------

actual_labels = []
predicted_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu().numpy()

        actual_labels.extend(labels.numpy())
        predicted_labels.extend(predictions)


# --------------------------------------------------
# 7. CALCULATE EVALUATION METRICS
# --------------------------------------------------

accuracy = accuracy_score(actual_labels, predicted_labels)

precision = precision_score(
    actual_labels, predicted_labels,
    average="weighted", zero_division=0
)

recall = recall_score(
    actual_labels, predicted_labels,
    average="weighted", zero_division=0
)

f1 = f1_score(
    actual_labels, predicted_labels,
    average="weighted", zero_division=0
)

print("\n" + "=" * 50)
print("EYE STATE MODEL - TEST RESULTS")
print("=" * 50)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")

print("\nClassification Report:")

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=[0, 1],
    target_names=["Closed Eye", "Open Eye"],
    zero_division=0
)

print(report)


# --------------------------------------------------
# 8. SAVE EVALUATION RESULTS
# --------------------------------------------------

results = {
    "test_images": len(test_dataset),
    "accuracy": accuracy,
    "precision_weighted": precision,
    "recall_weighted": recall,
    "f1_weighted": f1,
    "classification_report": classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=["Closed Eye", "Open Eye"],
        output_dict=True,
        zero_division=0
    )
}

with open(OUTPUT_DIR / "eye_test_results.json", "w") as file:
    json.dump(results, file, indent=4)


# --------------------------------------------------
# 9. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Closed Eye", "Open Eye"],
    yticklabels=["Closed Eye", "Open Eye"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Eye State CNN - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "eye_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nConfusion matrix saved!")
print("Evaluation results saved!")
print("\nTesting completed successfully!")
