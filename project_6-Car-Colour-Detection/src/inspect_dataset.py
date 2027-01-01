
from pathlib import Path
from PIL import Image
from collections import Counter

DATASET_DIR = Path("dataset/processed")
SPLITS = ["train", "valid", "test"]

total_images = 0
classes = None

print("=" * 55)
print("PROJECT 6 - CAR COLOUR DATASET INSPECTION")
print("=" * 55)

for split in SPLITS:
    split_dir = DATASET_DIR / split

    if not split_dir.exists():
        print(f"\nERROR: Missing folder: {split_dir}")
        continue

    counts = Counter()
    corrupted = []

    for colour_dir in sorted(split_dir.iterdir()):
        if not colour_dir.is_dir():
            continue

        for image_path in colour_dir.iterdir():
            if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()
                counts[colour_dir.name] += 1
            except Exception:
                corrupted.append(str(image_path))

    if classes is None:
        classes = sorted(counts.keys())

    split_total = sum(counts.values())
    total_images += split_total

    print(f"\n{split.upper()} SET")
    for colour in sorted(counts):
        print(f"{colour:10s}: {counts[colour]}")

    print("Total:", split_total)
    print("Corrupted images:", len(corrupted))

    if corrupted:
        print("First corrupted files:", corrupted[:5])

print("\n" + "=" * 55)
print("TOTAL VALID IMAGES:", total_images)
print("CLASSES:", classes)
print("NUMBER OF CLASSES:", len(classes) if classes else 0)
print("=" * 55)
