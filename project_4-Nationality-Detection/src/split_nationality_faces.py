from pathlib import Path
import random
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
FACES_DIR = ROOT / "dataset" / "nationality_faces"
OUTPUT_DIR = ROOT / "dataset" / "nationality_splits"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
RANDOM_STATE = 42


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = []
    val_rows = []
    test_rows = []

    country_folders = sorted(
        folder for folder in FACES_DIR.iterdir() if folder.is_dir()
    )

    if len(country_folders) != 32:
        raise ValueError(
            f"Expected 32 country folders, found {len(country_folders)}."
        )

    total_images = 0

    for folder in country_folders:
        images = sorted(
            path for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if len(images) < 3:
            raise ValueError(
                f"Not enough images in {folder.name}: {len(images)}"
            )

        train_images, remaining_images = train_test_split(
            images,
            test_size=0.30,
            random_state=RANDOM_STATE
        )

        val_images, test_images = train_test_split(
            remaining_images,
            test_size=0.50,
            random_state=RANDOM_STATE
        )

        def make_rows(paths):
            return [
                {
                    "image_path": path.relative_to(ROOT).as_posix(),
                    "nationality": folder.name
                }
                for path in paths
            ]

        train_rows.extend(make_rows(train_images))
        val_rows.extend(make_rows(val_images))
        test_rows.extend(make_rows(test_images))

        total_images += len(images)

        print(
            f"{folder.name}: {len(images)} total | "
            f"{len(train_images)} train | "
            f"{len(val_images)} validation | "
            f"{len(test_images)} test"
        )

    # Shuffle each split reproducibly.
    rng = random.Random(RANDOM_STATE)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    # Verify that every image appears exactly once.
    train_paths = {row["image_path"] for row in train_rows}
    val_paths = {row["image_path"] for row in val_rows}
    test_paths = {row["image_path"] for row in test_rows}

    if train_paths & val_paths or train_paths & test_paths or val_paths & test_paths:
        raise ValueError("Image leakage detected between splits.")

    if len(train_paths | val_paths | test_paths) != total_images:
        raise ValueError("Some images are missing or duplicated in the splits.")

    splits = {
        "train.csv": train_rows,
        "validation.csv": val_rows,
        "test.csv": test_rows
    }

    # Back up the previous split files before replacing them.
    for filename in splits:
        output_file = OUTPUT_DIR / filename
        backup_file = OUTPUT_DIR / f"{filename}.backup_before_all_images.csv"

        if output_file.exists() and not backup_file.exists():
            shutil.copy2(output_file, backup_file)
            print(f"Backup created: {backup_file.name}")

    # Save the new splits.
    for filename, rows in splits.items():
        output_file = OUTPUT_DIR / filename
        pd.DataFrame(rows).to_csv(output_file, index=False)
        print(f"Saved: {output_file.name} ({len(rows)} images)")

    print("\nSPLIT COMPLETED")
    print(f"Total images used: {total_images}")
    print(f"Training: {len(train_rows)}")
    print(f"Validation: {len(val_rows)}")
    print(f"Testing: {len(test_rows)}")
    print(f"Total countries: {len(country_folders)}")


if __name__ == "__main__":
    main()