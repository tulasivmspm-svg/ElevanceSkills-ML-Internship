
import csv
import gzip
import random
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "dataset" / "nationality dataset" / "links.tsv.gz"
OUTPUT = ROOT / "dataset" / "nationality_images"

MANIFEST = ROOT / "dataset" / "nationality_download_manifest.csv"
FAILURES = ROOT / "dataset" / "nationality_download_failures.csv"

IMAGES_PER_COUNTRY = 300
WORKERS = 4
MAX_RETRIES = 3

AFRICAN_COUNTRIES = [
    "south_africa", "nigeria", "egypt", "tunisia", "morocco",
    "algeria", "kenya", "ghana", "cameroon", "senegal"
]

OTHER_COUNTRIES = [
    "germany", "france", "united_kingdom", "italy", "spain",
    "canada", "japan", "australia", "brazil", "russia",
    "austria", "argentina", "finland", "belgium",
    "czech_republic", "hungary", "israel", "switzerland",
    "mexico", "south_korea"
]

COUNTRIES = [
    "india",
    "united_states_of_america",
    *AFRICAN_COUNTRIES,
    *OTHER_COUNTRIES
]

HEADERS = {
    "User-Agent": (
        "Project4NationalityDataset/1.0 "
        "(https://github.com/tulasivmspm-svg/ElevanceSkills-ML-Internship)"
    )
}


def original_image_url(url):
    parts = urlsplit(url)
    path = parts.path.split("/")

    if "thumb" in path:
        index = path.index("thumb")
        new_path = "/".join(path[:index] + path[index + 1:index + 4])
        return urlunsplit(
            (parts.scheme, parts.netloc, new_path, parts.query, "")
        )

    return url


def download_one(record, folder):
    image_id = str(record["id"])
    destination = folder / f"{image_id}.jpg"
    url = original_image_url(record["image"])

    if destination.exists():
        return {
            "success": True,
            "record": {
                "id": image_id,
                "nationality": record["nationality"],
                "image_path": str(destination.relative_to(ROOT)),
                "source_url": url
            }
        }

    last_error = "Unknown error"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(
                url,
                headers=HEADERS,
                timeout=30
            )

            if response.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {response.status_code}"
                time.sleep(attempt * 2)
                continue

            response.raise_for_status()

            image = Image.open(BytesIO(response.content))
            image.verify()

            image = Image.open(BytesIO(response.content))
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((1200, 1200))

            temp_destination = destination.with_suffix(".tmp.jpg")
            image.save(temp_destination, "JPEG", quality=90)
            temp_destination.replace(destination)

            return {
                "success": True,
                "record": {
                    "id": image_id,
                    "nationality": record["nationality"],
                    "image_path": str(destination.relative_to(ROOT)),
                    "source_url": url
                }
            }

        except Exception as error:
            last_error = str(error)

            if attempt < MAX_RETRIES:
                time.sleep(attempt)

    return {
        "success": False,
        "failure": {
            "id": image_id,
            "nationality": record["nationality"],
            "source_url": url,
            "error": last_error
        }
    }


def load_metadata():
    print("Reading metadata...")

    country_records = {country: [] for country in COUNTRIES}

    with gzip.open(
        METADATA, "rt", encoding="utf-8", newline=""
    ) as file:
        reader = csv.DictReader(file, delimiter="\t")

        for row in reader:
            country = row.get("nationality", "").strip()
            url = row.get("image", "").strip()

            if country in country_records and url.startswith("http"):
                country_records[country].append(row)

    return country_records


def main():
    if not METADATA.exists():
        print("ERROR: Metadata file not found:", METADATA)
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)

    country_records = load_metadata()

    manifest_exists = MANIFEST.exists()
    failure_exists = FAILURES.exists()

    total_new = 0

    with open(MANIFEST, "a", newline="", encoding="utf-8") as manifest_file, \
         open(FAILURES, "a", newline="", encoding="utf-8") as failure_file:

        manifest_writer = csv.DictWriter(
            manifest_file,
            fieldnames=["id", "nationality", "image_path", "source_url"]
        )

        failure_writer = csv.DictWriter(
            failure_file,
            fieldnames=["id", "nationality", "source_url", "error"]
        )

        if not manifest_exists:
            manifest_writer.writeheader()

        if not failure_exists:
            failure_writer.writeheader()

        for number, country in enumerate(COUNTRIES, start=1):
            folder = OUTPUT / country
            folder.mkdir(parents=True, exist_ok=True)

            existing = len(list(folder.glob("*.jpg")))
            needed = IMAGES_PER_COUNTRY - existing

            print(f"\n[{number}/{len(COUNTRIES)}] {country}")
            print(f"Existing: {existing}, Needed: {max(0, needed)}")

            if needed <= 0:
                print("Target already reached. Skipping.")
                continue

            records = country_records[country]
            random.shuffle(records)

            if not records:
                print("No metadata records found.")
                continue

            successful = 0
            failed = 0
            iterator = iter(records)

            with ThreadPoolExecutor(max_workers=WORKERS) as executor:
                pending = {}

                # Keep only a small number of downloads running at once.
                for _ in range(WORKERS):
                    record = next(iterator, None)
                    if record is not None:
                        future = executor.submit(
                            download_one, record, folder
                        )
                        pending[future] = record

                while pending and successful < needed:
                    completed, _ = wait(
                        pending,
                        return_when=FIRST_COMPLETED
                    )

                    for future in completed:
                        pending.pop(future)

                        result = future.result()

                        if result["success"]:
                            manifest_writer.writerow(result["record"])
                            manifest_file.flush()
                            successful += 1

                            if successful % 25 == 0:
                                print(
                                    f"  Downloaded {successful}/{needed}"
                                )
                        else:
                            failure_writer.writerow(result["failure"])
                            failure_file.flush()
                            failed += 1

                        if successful >= needed:
                            break

                        next_record = next(iterator, None)

                        if next_record is not None:
                            new_future = executor.submit(
                                download_one, next_record, folder
                            )
                            pending[new_future] = next_record

            final_count = len(list(folder.glob("*.jpg")))

            print(
                f"Finished: {final_count}/{IMAGES_PER_COUNTRY} "
                f"| New: {successful} | Failed: {failed}"
            )

    print("\nDOWNLOAD RUN COMPLETED")
    print("New successful downloads:", total_new + sum(
        len(list((OUTPUT / country).glob("*.jpg")))
        for country in COUNTRIES
    ))
    print("Image folder:", OUTPUT)
    print("Success report:", MANIFEST)
    print("Failure report:", FAILURES)


if __name__ == "__main__":
    main()
