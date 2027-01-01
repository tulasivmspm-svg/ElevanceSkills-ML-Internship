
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

BASE_MODEL = MODEL_DIR / "car_color_resnet18_best.pth"
OUTPUT_MODEL = MODEL_DIR / "car_color_resnet18_finetuned_best.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.00003

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transforms
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(
        brightness=0.08,
        contrast=0.08,
        saturation=0.08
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

classes = train_data.classes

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

# Load original model checkpoint
checkpoint = torch.load(
    BASE_MODEL,
    map_location=DEVICE,
    weights_only=False
)

# Rebuild ResNet18
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])

# Freeze everything first
for parameter in model.parameters():
    parameter.requires_grad = False

# Fine-tune final feature block and classifier
for parameter in model.layer4.parameters():
    parameter.requires_grad = True

for parameter in model.fc.parameters():
    parameter.requires_grad = True

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

print("Device:", DEVICE)
print("Fine-tuning classes:", classes)
print("Training images:", len(train_data))
print("Validation images:", len(valid_data))

# Fine-tuning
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
            OUTPUT_MODEL
        )

# Save fine-tuning metrics
metrics = {
    "model": "ResNet18 fine-tuned",
    "classes": classes,
    "best_validation_accuracy": best_accuracy,
    "epochs": EPOCHS
}

with open(MODEL_DIR / "finetuning_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nFine-tuning completed.")
print("Best validation accuracy:", round(best_accuracy * 100, 2), "%")
print("Saved model:", OUTPUT_MODEL)
