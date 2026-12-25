
from pathlib import Path
import random
import copy

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms

from sklearn.metrics import classification_report, confusion_matrix


# -------------------- SETTINGS --------------------

ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "dataset" / "nationality_splits"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "nationality_resnet18_balanced.pth"

IMAGE_SIZE = 160
BATCH_SIZE = 32
PHASE1_EPOCHS = 4
PHASE2_EPOCHS = 15
PATIENCE = 5

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# -------------------- TRANSFORMS --------------------

train_transform = transforms.Compose([
    transforms.Resize((180, 180)),
    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.75, 1.0)
    ),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(12),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((180, 180)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------- DATASET --------------------

class NationalityDataset(Dataset):

    def __init__(self, dataframe, class_to_index, transform):
        self.data = dataframe.reset_index(drop=True)
        self.class_to_index = class_to_index
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = ROOT / row["image_path"]
        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        label = self.class_to_index[row["nationality"]]

        return image, label


# -------------------- LOAD CSV FILES --------------------

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "validation.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

class_names = sorted(train_df["nationality"].unique())
class_to_index = {
    name: index for index, name in enumerate(class_names)
}

if len(class_names) != 32:
    raise ValueError(
        f"Expected 32 nationality classes, found {len(class_names)}"
    )

for name, dataframe in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    unknown = set(dataframe["nationality"]) - set(class_names)

    if unknown:
        raise ValueError(f"Unknown classes in {name}: {unknown}")

    missing = set(class_names) - set(dataframe["nationality"])

    if missing:
        raise ValueError(f"Missing classes in {name}: {missing}")

print("\nDataset sizes:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))
print("Nationality classes:", len(class_names))


# -------------------- CREATE DATASETS --------------------

train_dataset = NationalityDataset(
    train_df, class_to_index, train_transform
)

val_dataset = NationalityDataset(
    val_df, class_to_index, eval_transform
)

test_dataset = NationalityDataset(
    test_df, class_to_index, eval_transform
)


# -------------------- BALANCED SAMPLING --------------------

class_counts = train_df["nationality"].value_counts()

sample_weights = train_df["nationality"].map(
    lambda nationality: 1.0 / class_counts[nationality]
).to_numpy()

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(sample_weights, dtype=torch.double),
    num_samples=len(train_dataset),
    replacement=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# -------------------- MODEL --------------------

print("\nLoading pretrained ResNet18...")

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, len(class_names))
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

history = []
best_val_accuracy = 0.0
best_val_loss = float("inf")
best_state = None
epochs_without_improvement = 0


# -------------------- TRAINING FUNCTION --------------------

def run_epoch(loader, optimizer=None):

    training = optimizer is not None
    model.train(training)

    # Keep BatchNorm statistics fixed for more stable fine-tuning.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return average_loss, accuracy


# -------------------- PHASE 1 --------------------

print("\nPHASE 1: TRAINING CLASSIFIER")

for parameter in model.parameters():
    parameter.requires_grad = False

for parameter in model.fc.parameters():
    parameter.requires_grad = True

optimizer = torch.optim.AdamW(
    model.fc.parameters(),
    lr=0.001,
    weight_decay=0.01
)

for epoch in range(PHASE1_EPOCHS):

    train_loss, train_acc = run_epoch(
        train_loader, optimizer
    )

    val_loss, val_acc = run_epoch(val_loader)

    print(
        f"Epoch [{epoch + 1}/{PHASE1_EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_acc:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_acc:.2f}%"
    )

    history.append({
        "phase": 1,
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc
    })

    if val_acc > best_val_accuracy:
        best_val_accuracy = val_acc
        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        print("  Best model saved.")


# -------------------- PHASE 2 --------------------

print("\nPHASE 2: FINE-TUNING RESNET18")

for parameter in model.layer4.parameters():
    parameter.requires_grad = True

for parameter in model.fc.parameters():
    parameter.requires_grad = True

optimizer = torch.optim.AdamW(
    [
        {"params": model.layer4.parameters(), "lr": 0.0001},
        {"params": model.fc.parameters(), "lr": 0.0003}
    ],
    weight_decay=0.01
)

for epoch in range(PHASE2_EPOCHS):

    train_loss, train_acc = run_epoch(
        train_loader, optimizer
    )

    val_loss, val_acc = run_epoch(val_loader)

    print(
        f"Epoch [{epoch + 1}/{PHASE2_EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_acc:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_acc:.2f}%"
    )

    history.append({
        "phase": 2,
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc
    })

    if val_acc > best_val_accuracy:
        best_val_accuracy = val_acc
        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
        print("  Best model saved.")

    else:
        epochs_without_improvement += 1
        print(
            f"  No validation improvement: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping activated.")
        break


# -------------------- SAVE BEST MODEL --------------------

if best_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_state)

torch.save({
    "model_state_dict": model.state_dict(),
    "class_names": class_names,
    "image_size": IMAGE_SIZE,
    "architecture": "resnet18"
}, MODEL_PATH)

print("\nBest model saved:", MODEL_PATH)
print("Best validation accuracy:", round(best_val_accuracy, 2), "%")


# -------------------- TEST EVALUATION --------------------

print("\nFINAL TEST EVALUATION")

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu().numpy()

        all_predictions.extend(predictions)
        all_labels.extend(labels.numpy())

test_accuracy = (
    np.array(all_predictions) == np.array(all_labels)
).mean() * 100

print(f"Test Accuracy: {test_accuracy:.2f}%")

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    OUTPUT_DIR / "nationality_balanced_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)
    file.write(f"\nTest Accuracy: {test_accuracy:.2f}%")

matrix = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

pd.DataFrame(
    matrix,
    index=class_names,
    columns=class_names
).to_csv(
    OUTPUT_DIR / "nationality_balanced_confusion_matrix.csv"
)

pd.DataFrame(history).to_csv(
    OUTPUT_DIR / "nationality_balanced_history.csv",
    index=False
)

print("\nTRAINING COMPLETED")
print("Model:", MODEL_PATH)
print("Test accuracy:", round(test_accuracy, 2), "%")
print("Results saved in outputs folder.")
