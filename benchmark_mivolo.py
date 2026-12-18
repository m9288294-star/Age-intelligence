import csv
import hashlib
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from age_pipeline import decode_image
from compare_holdout import image_files
from mivolo import MiVOLO


def benchmark(archive):
    cv2.setNumThreads(1)
    estimator = MiVOLO()
    with open("age-trained.predictions.csv", newline="") as source:
        labels = {row["sample_digest"]: int(row["label_age"]) for row in csv.DictReader(source)}
    errors, timings = [], []
    for data in image_files(archive):
        key = hashlib.sha256(data).hexdigest()[:16]
        if key not in labels:
            continue
        start = perf_counter()
        prediction = estimator.estimate(decode_image(data))
        timings.append(perf_counter() - start)
        errors.append(abs(prediction - labels.pop(key)))
        if len(errors) % 50 == 0:
            print(len(errors), np.mean(errors), np.median(timings), flush=True)
    if labels:
        raise ValueError("Incomplete benchmark")
    values = np.array(errors)
    print(len(values), np.mean(values), np.median(values), (values <= 5).sum(),
          (values <= 10).sum(), np.median(timings))


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
