
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "dataset" / "age_splits"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

print("=" * 55)
print("UTKFACE AGE ESTIMATION - CNN TRAINING")
print("=" * 55)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# 2. IMAGE TRANSFORMATIONS
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

validation_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# --------------------------------------------------
# 3. CUSTOM AGE DATASET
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


# --------------------------------------------------
# 4. LOAD TRAINING AND VALIDATION DATA
# --------------------------------------------------

train_dataset = AgeDataset(
    DATA_DIR / "train.csv",
    transform=train_transform
)

validation_dataset = AgeDataset(
    DATA_DIR / "validation.csv",
    transform=validation_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(validation_dataset))


# --------------------------------------------------
# 5. CNN ARCHITECTURE
# --------------------------------------------------

class AgeEstimationCNN(nn.Module):

    def __init__(self):

        super(AgeEstimationCNN, self).__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4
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


model = AgeEstimationCNN().to(DEVICE)


# --------------------------------------------------
# 6. LOSS FUNCTION AND OPTIMIZER
# --------------------------------------------------

criterion = nn.SmoothL1Loss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# --------------------------------------------------
# 7. TRAINING FUNCTION
# --------------------------------------------------

def train_one_epoch():

    model.train()

    total_loss = 0
    total_absolute_error = 0
    total_samples = 0

    for images, ages in train_loader:

        images = images.to(DEVICE)
        ages = ages.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(images)

        loss = criterion(predictions, ages)

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size

        total_absolute_error += (
            torch.abs(predictions.detach() - ages)
            .sum().item()
        )

        total_samples += batch_size

    average_loss = total_loss / total_samples
    mae = total_absolute_error / total_samples

    return average_loss, mae


# --------------------------------------------------
# 8. VALIDATION FUNCTION
# --------------------------------------------------

def validate():

    model.eval()

    total_loss = 0
    total_absolute_error = 0
    total_samples = 0

    with torch.no_grad():

        for images, ages in validation_loader:

            images = images.to(DEVICE)
            ages = ages.to(DEVICE)

            predictions = model(images)

            loss = criterion(predictions, ages)

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size

            total_absolute_error += (
                torch.abs(predictions - ages).sum().item()
            )

            total_samples += batch_size

    average_loss = total_loss / total_samples
    mae = total_absolute_error / total_samples

    return average_loss, mae


# --------------------------------------------------
# 9. TRAINING LOOP
# --------------------------------------------------

history = {
    "train_loss": [],
    "validation_loss": [],
    "train_mae": [],
    "validation_mae": []
}

best_validation_mae = float("inf")

best_model_path = MODEL_DIR / "age_estimation_cnn.pth"

print("\nStarting age estimation training...\n")

for epoch in range(EPOCHS):

    train_loss, train_mae = train_one_epoch()

    val_loss, val_mae = validate()

    scheduler.step(val_mae)

    history["train_loss"].append(train_loss)
    history["validation_loss"].append(val_loss)
    history["train_mae"].append(train_mae)
    history["validation_mae"].append(val_mae)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Train MAE: {train_mae:.2f} years | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val MAE: {val_mae:.2f} years"
    )

    if val_mae < best_validation_mae:

        best_validation_mae = val_mae

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "image_size": IMAGE_SIZE,
                "best_validation_mae": best_validation_mae,
                "age_range": [1, 116]
            },
            best_model_path
        )

        print("Best age model saved!")


# --------------------------------------------------
# 10. SAVE TRAINING HISTORY
# --------------------------------------------------

with open(
    OUTPUT_DIR / "age_training_history.json",
    "w"
) as file:

    json.dump(history, file, indent=4)


# --------------------------------------------------
# 11. SAVE TRAINING GRAPHS
# --------------------------------------------------

epochs_range = range(1, len(history["train_mae"]) + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    epochs_range,
    history["train_mae"],
    label="Training MAE"
)

plt.plot(
    epochs_range,
    history["validation_mae"],
    label="Validation MAE"
)

plt.xlabel("Epoch")
plt.ylabel("Mean Absolute Error (years)")
plt.title("Age Estimation - MAE")
plt.legend()
plt.grid(True)


plt.subplot(1, 2, 2)

plt.plot(
    epochs_range,
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    epochs_range,
    history["validation_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Age Estimation - Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "age_training_graph.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("AGE MODEL TRAINING COMPLETED")
print("=" * 55)

print(
    f"Best validation MAE: "
    f"{best_validation_mae:.2f} years"
)

print("Best model:", best_model_path)

print(
    "Training history:",
    OUTPUT_DIR / "age_training_history.json"
)

print(
    "Training graph:",
    OUTPUT_DIR / "age_training_graph.png"
)
