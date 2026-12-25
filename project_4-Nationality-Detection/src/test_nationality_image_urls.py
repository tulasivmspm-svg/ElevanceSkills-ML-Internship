
import csv
import gzip
import random
import time
from pathlib import Path
from io import BytesIO
from urllib.parse import urlsplit, urlunsplit

import requests
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent

METADATA = (
    PROJECT_DIR / "dataset" / "nationality dataset" / "links.tsv.gz"
)

OUTPUT_DIR = (
    PROJECT_DIR / "test_inputs" / "nationality_url_test"
)

USER_AGENT = (
    "Project4NationalityTest/1.0 "
    "(https://github.com/tulasivmspm-svg/ElevanceSkills-ML-Internship)"
)

AFRICAN_COUNTRIES = {
    "algeria", "cameroon", "egypt", "ethiopia",
    "ghana", "kenya", "morocco", "nigeria",
    "senegal", "south_africa", "tanzania",
    "tunisia", "uganda", "zimbabwe"
}


def get_group(nationality):
    if nationality == "india":
        return "indian"

    if nationality == "united_states_of_america":
        return "united_states"

    if nationality in AFRICAN_COUNTRIES:
        return "african"

    return "other"


def get_original_url(url):
    parts = urlsplit(url)

    marker = "/commons/thumb/"

    if marker not in parts.path:
        return url

    path = parts.path.replace(marker, "/commons/", 1)

    # Remove the final thumbnail filename, such as 200px-image.jpg
    path = path.rsplit("/", 1)[0]

    return urlunsplit((
        parts.scheme,
        parts.netloc,
        path,
        parts.query,
        parts.fragment
    ))


def main():
    if not METADATA.exists():
        raise FileNotFoundError(METADATA)

    groups = {
        "indian": [],
        "united_states": [],
        "african": [],
        "other": []
    }

    print("Reading metadata...")

    with gzip.open(
        METADATA, "rt", encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file, delimiter="\t")

        for row in reader:
            nationality = row["nationality"].strip()
            url = row["image"].strip()

            if url.startswith("https://"):
                groups[get_group(nationality)].append(row)

    random.seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    results = []

    for group, records in groups.items():

        sample = random.sample(
            records, min(5, len(records))
        )

        folder = OUTPUT_DIR / group
        folder.mkdir(parents=True, exist_ok=True)

        print(f"\nTesting {group}: {len(sample)} images")

        for index, row in enumerate(sample, start=1):

            original_url = get_original_url(row["image"])

            try:
                response = session.get(
                    original_url,
                    timeout=30
                )
                response.raise_for_status()

                image = Image.open(
                    BytesIO(response.content)
                ).convert("RGB")

                output_path = folder / f"{index}.jpg"
                image.save(output_path, "JPEG")

                results.append({
                    "group": group,
                    "nationality": row["nationality"],
                    "id": row["id"],
                    "status": "success",
                    "file": str(output_path)
                })

                print(f"  SUCCESS: {row['nationality']}")

            except Exception as error:

                results.append({
                    "group": group,
                    "nationality": row["nationality"],
                    "id": row["id"],
                    "status": "failed",
                    "file": str(error)
                })

                print(f"  FAILED: {row['nationality']} - {error}")

            time.sleep(0.5)

    report = OUTPUT_DIR / "download_report.csv"

    with open(
        report, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "group", "nationality", "id",
                "status", "file"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    successful = sum(
        item["status"] == "success"
        for item in results
    )

    print("\nTEST COMPLETED")
    print(f"Successful images: {successful}/{len(results)}")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
