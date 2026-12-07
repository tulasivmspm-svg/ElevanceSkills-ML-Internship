
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "dataset" / "age_splits" / "train.csv"

df = pd.read_csv(CSV_PATH)

# Select 12 random images
samples = df.sample(12, random_state=42).reset_index(drop=True)

fig, axes = plt.subplots(3, 4, figsize=(14, 11))

for index, ax in enumerate(axes.flat):

    row = samples.iloc[index]

    image_path = PROJECT_DIR / row["image_path"]

    image = Image.open(image_path).convert("RGB")

    ax.imshow(image)
    ax.set_title(f"Actual Age: {row['age']} years")
    ax.axis("off")

plt.suptitle(
    "UTKFace Dataset - Sample Images and Age Labels",
    fontsize=16
)

plt.tight_layout()
plt.savefig(
    PROJECT_DIR / "outputs" / "age_dataset_samples.png",
    dpi=200
)

plt.show()

print("\nImage dimension inspection:")

for path in samples["image_path"].head(5):

    image_path = PROJECT_DIR / path

    with Image.open(image_path) as image:
        print(path, "->", image.size, "Mode:", image.mode)

print("\nAge dataset inspection completed!")
