"""Compare single and mirrored predictions on the supplied recorded holdout."""

import argparse
import csv
import hashlib
import tarfile
from pathlib import Path

import cv2
import numpy as np

from age_pipeline import AgeEstimator, FaceNotUsable, crop_face, decode_image


def image_files(path):
    with tarfile.open(path, mode="r|gz") as archive:
        try:
            for item in archive:
                if item.isfile() and item.name.lower().endswith(".jpg"):
                    with archive.extractfile(item) as source:
                        yield source.read()
        except (tarfile.ReadError, EOFError) as error:
            print(f"Archive ended early: {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--labels", type=Path, default=Path("age-trained.predictions.csv"))
    parser.add_argument("--model", type=Path, default=Path("age-trained.keras"))
    args = parser.parse_args()
    with args.labels.open(newline="", encoding="utf-8") as source:
        labels = {row["sample_digest"]: int(row["label_age"]) for row in csv.DictReader(source)}
    cv2.setNumThreads(1)
    estimator = AgeEstimator.load(args.model, "face")
    results = []
    seen = set()
    for data in image_files(args.archive):
        digest = hashlib.sha256(data).hexdigest()[:16]
        if digest not in labels or digest in seen:
            continue
        seen.add(digest)
        try:
            image = decode_image(data)
            face = crop_face(image, estimator.detector.detect(image))
            views = estimator.predict_views(face, include_flip=True)
            full = estimator.predict_views(image)[0]
        except FaceNotUsable:
            continue
        if np.isfinite(views).all() and np.isfinite(full) and 0 <= views[0] <= 116 and 0 <= views.mean() <= 116 and 0 <= full <= 116:
            results.append((labels[digest], float(views[0]), float(views.mean()), float(full)))
        if results and len(results) % 50 == 0:
            print(f"Compared {len(results)} images", flush=True)
    if not results:
        raise SystemExit("No usable holdout images found.")
    values = np.asarray(results)
    for name, column in (("face/single", 1), ("face/flip", 2), ("full/single", 3)):
        print(f"{name}: MAE={np.abs(values[:, column] - values[:, 0]).mean():.3f} years; n={len(values)}/{len(labels)}")


if __name__ == "__main__":
    main()
