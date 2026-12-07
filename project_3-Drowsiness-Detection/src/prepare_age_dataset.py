
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset" / "UTKFace"
OUTPUT_DIR = PROJECT_DIR / "dataset" / "age_splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


# --------------------------------------------------
# 2. READ UTKFACE FILENAMES
# --------------------------------------------------

records = []

print("Scanning UTKFace dataset...")

for image_path in DATASET_DIR.rglob("*.jpg"):

    try:
        filename_parts = image_path.name.split("_")

        age = int(filename_parts[0])

        if 0 <= age <= 116:

            records.append({
                "image_path": image_path.relative_to(
                    PROJECT_DIR
                ).as_posix(),
                "age": age
            })

    except (ValueError, IndexError):
        continue


df = pd.DataFrame(records)

if len(df) < 100:
    raise RuntimeError(
        "Too few valid images found. Check the UTKFace folder path."
    )


# --------------------------------------------------
# 3. CHECK DATASET
# --------------------------------------------------

print("\nDataset information")
print("-" * 45)

print("Total valid images:", len(df))
print("Minimum age:", df["age"].min())
print("Maximum age:", df["age"].max())
print("Average age:", round(df["age"].mean(), 2))


# --------------------------------------------------
# 4. CREATE AGE GROUPS FOR STRATIFIED SPLITTING
# --------------------------------------------------

# Group ages into decades so the splits have
# a similar age distribution.

age_bins = list(range(0, 121, 10))

df["age_group"] = pd.cut(
    df["age"],
    bins=age_bins,
    labels=False,
    include_lowest=True
)

# Remove groups that have too few samples for
# reliable stratified splitting.
group_counts = df["age_group"].value_counts()

valid_groups = group_counts[group_counts >= 3].index

df = df[df["age_group"].isin(valid_groups)].copy()


# --------------------------------------------------
# 5. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

train_df, temporary_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=df["age_group"]
)

validation_df, test_df = train_test_split(
    temporary_df,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temporary_df["age_group"]
)


# --------------------------------------------------
# 6. SAVE CSV FILES
# --------------------------------------------------

columns = ["image_path", "age"]

train_df[columns].to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

validation_df[columns].to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test_df[columns].to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

df[columns].to_csv(
    OUTPUT_DIR / "all_images.csv",
    index=False
)


# --------------------------------------------------
# 7. PRINT SPLIT DETAILS
# --------------------------------------------------

print("\nDataset split completed!")
print("-" * 45)

for name, split in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:

    print(f"\n{name} images: {len(split)}")
    print("Average age:", round(split["age"].mean(), 2))
    print("Minimum age:", split["age"].min())
    print("Maximum age:", split["age"].max())


# --------------------------------------------------
# 8. VERIFY SPLIT SIZES
# --------------------------------------------------

print("\nSplit percentages:")

for name, split in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:

    percentage = len(split) / len(df) * 100

    print(f"{name}: {percentage:.2f}%")


print("\nCSV files saved in:", OUTPUT_DIR)
print("Age dataset preparation completed!")
