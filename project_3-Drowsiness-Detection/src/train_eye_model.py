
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
DATA_DIR = PROJECT_DIR / "dataset" / "splits"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

print("=" * 55)
print("MRL EYE STATE CNN TRAINING")
print("=" * 55)
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# 2. IMAGE TRANSFORMATIONS
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(8),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

validation_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# --------------------------------------------------
# 3. CUSTOM DATASET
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

        return image, torch.tensor(label, dtype=torch.long)


# --------------------------------------------------
# 4. LOAD TRAINING AND VALIDATION DATA
# --------------------------------------------------

train_dataset = EyeDataset(
    DATA_DIR / "train.csv",
    transform=train_transform
)

validation_dataset = EyeDataset(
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
# 5. CNN MODEL ARCHITECTURE
# --------------------------------------------------

class EyeStateCNN(nn.Module):

    def __init__(self):
        super(EyeStateCNN, self).__init__()

        self.features = nn.Sequential(

            # Convolution block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution block 3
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


model = EyeStateCNN().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 6. TRAINING AND VALIDATION FUNCTIONS
# --------------------------------------------------

def train_one_epoch():

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def validate():

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# --------------------------------------------------
# 7. TRAINING LOOP
# --------------------------------------------------

history = {
    "train_loss": [],
    "validation_loss": [],
    "train_accuracy": [],
    "validation_accuracy": []
}

best_validation_accuracy = 0.0
best_model_path = MODEL_DIR / "eye_state_cnn.pth"

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate()

    history["train_loss"].append(train_loss)
    history["validation_loss"].append(val_loss)
    history["train_accuracy"].append(train_accuracy)
    history["validation_accuracy"].append(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy * 100:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy * 100:.2f}%"
    )

    if val_accuracy > best_validation_accuracy:

        best_validation_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "image_size": IMAGE_SIZE,
            "classes": {
                "0": "closed",
                "1": "open"
            },
            "validation_accuracy": best_validation_accuracy
        }, best_model_path)

        print("Best model saved!")


# --------------------------------------------------
# 8. SAVE TRAINING HISTORY
# --------------------------------------------------

history_path = OUTPUT_DIR / "eye_training_history.json"

with open(history_path, "w") as file:
    json.dump(history, file, indent=4)


# --------------------------------------------------
# 9. PLOT TRAINING RESULTS
# --------------------------------------------------

epochs_range = range(1, len(history["train_loss"]) + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, history["train_accuracy"], label="Training")
plt.plot(epochs_range, history["validation_accuracy"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Eye CNN Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, history["train_loss"], label="Training")
plt.plot(epochs_range, history["validation_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Eye CNN Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

graph_path = OUTPUT_DIR / "eye_training_graph.png"
plt.savefig(graph_path, dpi=300)
plt.close()


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("TRAINING COMPLETED")
print("=" * 55)

print(f"Best validation accuracy: {best_validation_accuracy * 100:.2f}%")
print("Best model:", best_model_path)
print("Training history:", history_path)
print("Training graph:", graph_path)

print("\nClass labels:")
print("0 = Closed eye")
print("1 = Open eye")
