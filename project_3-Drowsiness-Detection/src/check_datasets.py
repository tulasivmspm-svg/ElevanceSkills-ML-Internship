
import os
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def inspect_dataset(folder_name):
    folder = DATASET_DIR / folder_name

    print("\n" + "=" * 55)
    print(f"DATASET: {folder_name}")
    print("=" * 55)

    if not folder.exists():
        print("ERROR: Folder not found!")
        print("Expected location:", folder)
        return

    images = [
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print("Total images:", len(images))

    if not images:
        print("No images found. Please check extraction.")
        return

    extensions = Counter(
        path.suffix.lower() for path in images
    )

    print("\nImage formats:")
    for extension, count in extensions.items():
        print(f"{extension}: {count}")

    print("\nSample filenames:")
    for path in images[:5]:
        print(path.name)

    if folder_name == "MRL_Eye_Dataset":
        eye_states = Counter()

        for path in images:
            parts = path.stem.split("_")

            if len(parts) >= 8:
                state = parts[4]

                if state in ("0", "1"):
                    eye_states[state] += 1

        print("\nMRL eye-state labels:")
        print("Closed eyes (0):", eye_states["0"])
        print("Open eyes (1):", eye_states["1"])
        print("Other/unparsed:", len(images) - sum(eye_states.values()))

    elif folder_name == "UTKFace":
        ages = []
        invalid = 0

        for path in images:
            try:
                age = int(path.name.split("_")[0])

                if 0 <= age <= 116:
                    ages.append(age)
                else:
                    invalid += 1

            except (ValueError, IndexError):
                invalid += 1

        print("\nUTKFace age-label inspection:")
        print("Valid age labels:", len(ages))
        print("Invalid/unparsed filenames:", invalid)

        if ages:
            print("Minimum age:", min(ages))
            print("Maximum age:", max(ages))
            print("Average age:", round(sum(ages) / len(ages), 2))


if __name__ == "__main__":
    print("PROJECT 3 - DATASET VERIFICATION")

    inspect_dataset("MRL_Eye_Dataset")
    inspect_dataset("UTKFace")

    print("\nDataset verification completed!")
