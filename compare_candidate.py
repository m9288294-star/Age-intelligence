"""Compare the external model with the bundled model on the recorded holdout."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
from age_and_gender import AgeAndGender

from age_pipeline import AgeEstimator, FaceNotUsable, crop_face, decode_image
from compare_holdout import image_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--labels", type=Path, default=Path("age-trained.predictions.csv"))
    args = parser.parse_args()
    with args.labels.open(newline="", encoding="utf-8") as source:
        labels = {row["sample_digest"]: int(row["label_age"]) for row in csv.DictReader(source)}
    cv2.setNumThreads(1)
    existing = AgeEstimator.load(Path("age-trained.keras"), "face")
    candidate = AgeAndGender()
    results = []
    seen = set()
    for data in image_files(args.archive):
        digest = hashlib.sha256(data).hexdigest()[:16]
        if digest not in labels or digest in seen:
            continue
        seen.add(digest)
        try:
            image = decode_image(data)
            face = crop_face(image, existing.detector.detect(image))
            current = existing.checked_age(float(existing.predict_views(face)[0]))
            new = candidate.age(np.ascontiguousarray(face))["value"]
        except (FaceNotUsable, ValueError, RuntimeError):
            continue
        results.append((labels[digest], current, new))
        if len(results) % 50 == 0:
            print(f"Compared {len(results)} images", flush=True)
    if not results:
        raise SystemExit("No usable holdout images found.")
    values = np.asarray(results)
    for name, column in (("existing", 1), ("candidate", 2)):
        print(f"{name}: MAE={np.abs(values[:, column] - values[:, 0]).mean():.3f} years; n={len(values)}/{len(labels)}")
    average = (values[:, 1] + values[:, 2]) / 2
    print(f"average: MAE={np.abs(average - values[:, 0]).mean():.3f} years; n={len(values)}/{len(labels)}")


if __name__ == "__main__":
    main()
