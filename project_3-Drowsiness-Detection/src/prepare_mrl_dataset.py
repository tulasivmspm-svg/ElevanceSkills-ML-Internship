
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_DIR / "dataset" / "MRL_Eye_Dataset"

SPLIT_DIR = PROJECT_DIR / "dataset" / "splits"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# --------------------------------------------------
# STEP 1: READ IMAGE FILENAMES AND LABELS
# --------------------------------------------------

print("\nLoading MRL Eye Dataset...")

records = []

for image_path in DATASET_DIR.rglob("*"):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    parts = image_path.stem.split("_")

    if len(parts) != 8:
        continue

    try:
        subject_id = parts[0]
        eye_state = int(parts[4])

        if eye_state not in (0, 1):
            continue

        records.append({
            "image_path": image_path.relative_to(
                PROJECT_DIR
            ).as_posix(),

            "subject_id": subject_id,

            "label": eye_state,

            "label_name": (
                "closed" if eye_state == 0 else "open"
            )
        })

    except (ValueError, IndexError):
        continue

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError(
        "No valid MRL images found. Check the dataset folder."
    )

print("Total valid images:", len(df))
print("Unique subjects:", df["subject_id"].nunique())

print("\nOverall class distribution:")
print(df["label_name"].value_counts())

# --------------------------------------------------
# STEP 2: SPLIT BY SUBJECT
# --------------------------------------------------

print("\nCreating subject-wise dataset splits...")

# First separate 15% for testing.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_indices, test_indices = next(
    splitter.split(df, groups=df["subject_id"])
)

train_val_df = df.iloc[train_val_indices].reset_index(drop=True)

test_df = df.iloc[test_indices].reset_index(drop=True)

# Separate 15% of the original dataset for validation.
# This equals approximately 17.65% of train_val data.

validation_fraction = 0.15 / 0.85

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=validation_fraction,
    random_state=42
)

train_indices, val_indices = next(
    splitter.split(
        train_val_df,
        groups=train_val_df["subject_id"]
    )
)

train_df = train_val_df.iloc[train_indices].copy()

val_df = train_val_df.iloc[val_indices].copy()

# --------------------------------------------------
# STEP 3: VERIFY SUBJECT SEPARATION
# --------------------------------------------------

train_subjects = set(train_df["subject_id"])
val_subjects = set(val_df["subject_id"])
test_subjects = set(test_df["subject_id"])

assert train_subjects.isdisjoint(val_subjects)
assert train_subjects.isdisjoint(test_subjects)
assert val_subjects.isdisjoint(test_subjects)

# --------------------------------------------------
# STEP 4: SAVE CSV FILES
# --------------------------------------------------

train_df.to_csv(SPLIT_DIR / "train.csv", index=False)

val_df.to_csv(SPLIT_DIR / "validation.csv", index=False)

test_df.to_csv(SPLIT_DIR / "test.csv", index=False)

df.to_csv(SPLIT_DIR / "all_images.csv", index=False)

# --------------------------------------------------
# STEP 5: DISPLAY RESULTS
# --------------------------------------------------

def show_split(name, data):

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Total images:", len(data))

    print("Subjects:", data["subject_id"].nunique())

    counts = data["label_name"].value_counts()

    print("Closed eyes:", counts.get("closed", 0))

    print("Open eyes:", counts.get("open", 0))

    print(
        "Percentage:",
        round(len(data) / len(df) * 100, 2),
        "%"
    )


show_split("TRAINING DATA", train_df)

show_split("VALIDATION DATA", val_df)

show_split("TESTING DATA", test_df)

print("\nSubject-wise separation verified!")

print("\nCSV files saved in:", SPLIT_DIR)

print("\nMRL preprocessing completed successfully!")
