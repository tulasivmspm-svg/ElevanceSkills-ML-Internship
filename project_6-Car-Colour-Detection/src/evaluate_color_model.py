
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

# Paths
DATA_DIR = Path("dataset/processed")
MODEL_PATH = Path("models/car_color_resnet18_finetuned_best.pth")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Test dataset
test_data = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=transform
)

test_loader = DataLoader(
    test_data,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

classes = test_data.classes

# Load fine-tuned model
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

# Predictions
actual = []
predicted = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        actual.extend(labels.tolist())
        predicted.extend(predictions.cpu().tolist())

# Classification report
print("\n" + "=" * 60)
print("FINE-TUNED CAR COLOUR CLASSIFICATION REPORT")
print("=" * 60)

print(classification_report(
    actual,
    predicted,
    target_names=classes,
    digits=4,
    zero_division=0
))

# Confusion matrix
matrix = confusion_matrix(
    actual,
    predicted,
    labels=list(range(len(classes)))
)

print("\nCONFUSION MATRIX")
print(pd.DataFrame(
    matrix,
    index=classes,
    columns=classes
).to_string())

# Accuracy
accuracy = sum(
    a == p for a, p in zip(actual, predicted)
) / len(actual)

print("\nFINAL TEST ACCURACY:", round(accuracy * 100, 2), "%")

# Save evaluation results
report = classification_report(
    actual,
    predicted,
    target_names=classes,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "finetuned_classification_report.csv"
)

pd.DataFrame(
    matrix,
    index=classes,
    columns=classes
).to_csv(
    OUTPUT_DIR / "finetuned_confusion_matrix.csv"
)

print("\nEvaluation files saved in outputs/")
