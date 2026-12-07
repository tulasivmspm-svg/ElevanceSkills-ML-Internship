
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "dataset" / "age_splits"
MODEL_PATH = PROJECT_DIR / "models" / "age_estimation_cnn.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 128
BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


# --------------------------------------------------
# 2. IMAGE TRANSFORMATION
# --------------------------------------------------

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# --------------------------------------------------
# 3. TEST DATASET
# --------------------------------------------------

class AgeDataset(Dataset):

    def __init__(self, csv_path, transform=None):

        self.data = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = PROJECT_DIR / row["image_path"]

        age = float(row["age"])

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return (
            image,
            torch.tensor([age], dtype=torch.float32)
        )


test_dataset = AgeDataset(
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

class AgeEstimationCNN(nn.Module):

    def __init__(self):

        super(AgeEstimationCNN, self).__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.regressor = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),

            nn.Linear(128, 1)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.regressor(x)

        return x


# --------------------------------------------------
# 5. LOAD BEST TRAINED MODEL
# --------------------------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = AgeEstimationCNN().to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Best age model loaded successfully!")


# --------------------------------------------------
# 6. MAKE TEST PREDICTIONS
# --------------------------------------------------

actual_ages = []
predicted_ages = []

with torch.no_grad():

    for images, ages in test_loader:

        images = images.to(DEVICE)

        predictions = model(images)

        actual_ages.extend(
            ages.numpy().flatten()
        )

        predicted_ages.extend(
            predictions.cpu().numpy().flatten()
        )


actual_ages = np.array(actual_ages)
predicted_ages = np.array(predicted_ages)


# --------------------------------------------------
# 7. CALCULATE EVALUATION METRICS
# --------------------------------------------------

mae = mean_absolute_error(
    actual_ages,
    predicted_ages
)

rmse = np.sqrt(
    mean_squared_error(
        actual_ages,
        predicted_ages
    )
)

r2 = r2_score(
    actual_ages,
    predicted_ages
)

print("\n" + "=" * 50)
print("AGE ESTIMATION - TEST RESULTS")
print("=" * 50)

print(f"MAE:  {mae:.2f} years")
print(f"RMSE: {rmse:.2f} years")
print(f"R2 Score: {r2:.4f}")

print("\nTest images:", len(actual_ages))


# --------------------------------------------------
# 8. SAVE PREDICTIONS
# --------------------------------------------------

prediction_df = pd.DataFrame({
    "actual_age": actual_ages,
    "predicted_age": predicted_ages,
    "absolute_error": np.abs(
        actual_ages - predicted_ages
    )
})

prediction_df.to_csv(
    OUTPUT_DIR / "age_test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 9. SAVE METRICS
# --------------------------------------------------

results = {
    "test_images": len(actual_ages),
    "mae_years": float(mae),
    "rmse_years": float(rmse),
    "r2_score": float(r2)
}

import json

with open(
    OUTPUT_DIR / "age_test_results.json",
    "w"
) as file:

    json.dump(results, file, indent=4)


# --------------------------------------------------
# 10. ACTUAL VS PREDICTED AGE GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 7))

plt.scatter(
    actual_ages,
    predicted_ages,
    alpha=0.25,
    s=12
)

plt.plot(
    [0, 120],
    [0, 120],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual Age")
plt.ylabel("Predicted Age")
plt.title("Actual vs Predicted Age")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "age_prediction_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 11. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 50)
print("AGE MODEL TESTING COMPLETED")
print("=" * 50)

print("Results:", OUTPUT_DIR / "age_test_results.json")
print("Predictions:", OUTPUT_DIR / "age_test_predictions.csv")
print("Graph:", OUTPUT_DIR / "age_prediction_comparison.png")
