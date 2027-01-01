from pathlib import Path
import copy
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# Configuration
DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.0003

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image transformations
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(12),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Load datasets
train_data = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

valid_data = datasets.ImageFolder(
    DATA_DIR / "valid",
    transform=eval_transform
)

test_data = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=eval_transform
)

classes = train_data.classes

assert train_data.class_to_idx == valid_data.class_to_idx
assert train_data.class_to_idx == test_data.class_to_idx

print("Classes:", classes)
print("Train:", len(train_data))
print("Validation:", len(valid_data))
print("Test:", len(test_data))
print("Device:", DEVICE)

# Data loaders
train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

valid_loader = DataLoader(
    valid_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# Load pretrained ResNet18
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Freeze feature extraction layers
for parameter in model.parameters():
    parameter.requires_grad = False

# Replace classification layer
model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.fc.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

# Training
best_accuracy = 0.0
best_state = None

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0
    train_correct = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()

    train_loss /= len(train_data)
    train_accuracy = train_correct / len(train_data)

    # Validation
    model.eval()
    valid_loss = 0.0
    valid_correct = 0

    with torch.no_grad():
        for images, labels in valid_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            valid_loss += loss.item() * images.size(0)
            valid_correct += (outputs.argmax(1) == labels).sum().item()

    valid_loss /= len(valid_data)
    valid_accuracy = valid_correct / len(valid_data)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.4f} "
        f"Val Loss: {valid_loss:.4f} "
        f"Val Acc: {valid_accuracy:.4f}"
    )

    if valid_accuracy > best_accuracy:
        best_accuracy = valid_accuracy
        best_state = copy.deepcopy(model.state_dict())

        torch.save(
            {
                "model_state_dict": best_state,
                "classes": classes,
                "image_size": IMAGE_SIZE
            },
            MODEL_DIR / "car_color_resnet18_best.pth"
        )

# Test evaluation
model.load_state_dict(best_state)
model.eval()

test_correct = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(1)

        test_correct += (predictions == labels).sum().item()

test_accuracy = test_correct / len(test_data)

print("\nFINAL TEST ACCURACY:", round(test_accuracy * 100, 2), "%")
print("BEST VALIDATION ACCURACY:", round(best_accuracy * 100, 2), "%")

with open(MODEL_DIR / "training_metrics.json", "w") as file:
    json.dump({
        "classes": classes,
        "best_validation_accuracy": best_accuracy,
        "test_accuracy": test_accuracy
    }, file, indent=4)

print("Model saved successfully!")