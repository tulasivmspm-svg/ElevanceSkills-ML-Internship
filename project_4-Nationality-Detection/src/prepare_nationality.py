
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = (
    PROJECT_DIR.parent
    / "project_3-Drowsiness-Detection"
    / "dataset"
    / "UTKFace"
)

OUTPUT_DIR = PROJECT_DIR / "dataset" / "nationality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# UTKFace visual category labels
LABEL_NAMES = {
    0: "White",
    1: "Black",
    2: "Asian",
    3: "Indian",
    4: "Other"
}

records = []
unrecognized = 0

for image_path in SOURCE_DIR.rglob("*.jpg"):
    try:
        parts = image_path.name.split("_")
        age = int(parts[0])
        label = int(parts[2])

        if label not in LABEL_NAMES:
            unrecognized += 1
            continue

        records.append({
            "image_path": str(image_path.resolve()),
            "label": label,
            "category": LABEL_NAMES[label],
            "age": age
        })

    except (ValueError, IndexError):
        unrecognized += 1

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No valid UTKFace images found.")

csv_path = OUTPUT_DIR / "visual_category_dataset.csv"
df.to_csv(csv_path, index=False)

print("\nDATASET PREPARATION COMPLETED")
print("--------------------------------")
print("Total valid images:", len(df))
print("Unrecognized files:", unrecognized)
print("\nCategory counts:")
print(df["category"].value_counts())
print("\nCSV saved to:", csv_path)
