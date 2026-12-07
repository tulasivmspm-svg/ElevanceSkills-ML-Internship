
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent

SPLIT_DIR = PROJECT_DIR / "dataset" / "splits"

train_df = pd.read_csv(SPLIT_DIR / "train.csv")

# Select 6 open-eye and 6 closed-eye images
closed_samples = train_df[
    train_df["label"] == 0
].sample(6, random_state=42)

open_samples = train_df[
    train_df["label"] == 1
].sample(6, random_state=42)

samples = pd.concat([
    closed_samples,
    open_samples
]).reset_index(drop=True)

fig, axes = plt.subplots(3, 4, figsize=(12, 9))

for index, ax in enumerate(axes.flat):

    row = samples.iloc[index]

    image_path = PROJECT_DIR / row["image_path"]

    image = Image.open(image_path).convert("L")

    ax.imshow(image, cmap="gray")

    label = row["label_name"].upper()

    ax.set_title(label, fontsize=11)

    ax.axis("off")

plt.suptitle(
    "MRL Eye Dataset - Sample Images",
    fontsize=16
)

plt.tight_layout()

plt.show()

# Check image dimensions
print("\nImage dimension inspection:")

for path in samples["image_path"].head(5):

    image_path = PROJECT_DIR / path

    with Image.open(image_path) as image:

        print(
            path,
            "->",
            image.size,
            "Mode:",
            image.mode
        )

print("\nDataset visualization completed!")
