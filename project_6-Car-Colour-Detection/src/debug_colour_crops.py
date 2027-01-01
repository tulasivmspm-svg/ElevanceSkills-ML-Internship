
from pathlib import Path
import cv2
import torch

from detect_cars import (
    detector,
    classifier,
    transform,
    DEVICE,
    classes
)

ROOT = Path(__file__).resolve().parent.parent

image_path = input("Enter traffic image path: ").strip().strip('"')

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

output_dir = ROOT / "outputs" / "debug_crops"
output_dir.mkdir(parents=True, exist_ok=True)

result = detector(
    image,
    conf=0.45,
    iou=0.5,
    classes=[2],
    verbose=False
)[0]

print("\nCAR COLOUR DIAGNOSTIC")
print("=" * 45)

car_number = 0

for box in result.boxes:

    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        continue

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    from PIL import Image

    pil_image = Image.fromarray(rgb)
    tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probabilities = torch.softmax(
            classifier(tensor), dim=1
        )[0]

    top_values, top_indices = torch.topk(
        probabilities, min(3, len(classes))
    )

    car_number += 1

    print(f"\nCar {car_number}:")

    for value, index in zip(top_values, top_indices):
        print(
            f"  {classes[index.item()]}: "
            f"{value.item() * 100:.2f}%"
        )

    crop_path = output_dir / f"car_{car_number}.jpg"
    cv2.imwrite(str(crop_path), crop)

print("\nTotal car crops saved:", car_number)
print("Folder:", output_dir)
