import csv
import hashlib
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from age_pipeline import AgeEstimator, FaceNotUsable, crop_face, decode_image
from train_age import image_files, split


def main(archive, distributions=False):
    cv2.setNumThreads(1)
    model = AgeEstimator.load(Path("age-trained.keras"), "face")
    samples = {}
    for name, data in image_files(archive):
        label = re.match(r"(\d+)_[01]_[0-4]_", name)
        key = hashlib.sha256(data).hexdigest()[:16]
        if not label or int(label[1]) > 116 or key in samples:
            continue
        try:
            image = decode_image(data)
            face = crop_face(image, model.detector.detect(image))
        except (ValueError, FaceNotUsable):
            continue
        samples[key] = int(label[1]), face
    ages = np.array([row[0] for row in samples.values()])
    (_, validation, test), _ = split(ages, 35)
    keys = list(samples)
    with open("age-trained.predictions.csv", newline="") as source:
        recorded = {row["sample_digest"] for row in csv.DictReader(source)}
    if {keys[index] for index in test} != recorded:
        raise ValueError("Holdout mismatch")
    print("Verified split", len(validation), len(test), flush=True)
    for indices in (validation, test):
        rows = []
        for index in indices:
            age, face = samples[keys[index]]
            row = [age, model.predict_views(face)[0], model.candidate.age(np.ascontiguousarray(face))["value"]]
            if distributions:
                from fusion import distribution
                row.extend(distribution(model.candidate, face))
            rows.append(row)
        yield np.array(rows).T


if __name__ == "__main__":
    validation, test = main(Path(sys.argv[1]))
    def error(rows, weight):
        ages, cnn, candidate = rows
        return np.abs(ages - weight * cnn - (1 - weight) * candidate).mean()

    best = min(range(40, 76, 5), key=lambda percent: error(validation, percent / 100))
    for weight in (0.5, best / 100):
        print(weight, "validation", error(validation, weight), "test", error(test, weight))
