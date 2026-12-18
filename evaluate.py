import argparse
import csv
import math
import os
from pathlib import Path
from statistics import mean

from age_pipeline import MAX_UPLOAD_BYTES, AgeEstimator, FaceNotUsable, InvalidImage, crop_face, decode_image, make_detector

STRATEGIES = (
    ("full", "single"), ("full", "flip"),
    ("haar", "single"), ("haar", "flip"),
    ("yunet", "single"), ("yunet", "flip"),
)
AGE_BANDS = ((0, 13), (13, 20), (20, 35), (35, 50), (50, 65), (65, 117))


def describe(errors):
    if not errors:
        return "n=0; MAE=N/A; bias=N/A"
    return f"n={len(errors)}; MAE={mean(map(abs, errors)):.2f} years; bias={mean(errors):+.2f} years"


def score_image(estimator, detectors, rgb, use_flip):
    for name in ("full", "haar", "yunet"):
        try:
            image = rgb if name == "full" else crop_face(rgb, detectors[name].detect(rgb))
        except FaceNotUsable as exc:
            yield name, str(exc), {}
            continue

        warnings = []
        predictions = {}
        for views in (("single", "flip") if use_flip else ("single",)):
            try:
                ages = estimator.predict_views(image, include_flip=views == "flip")
                predictions[views] = estimator.checked_age(float(ages.mean()))
            except Exception as exc:
                warnings.append(f"{views}: {exc}")
        yield name, "; ".join(warnings), predictions


def run_evaluation(estimator, csv_file: Path, use_flip: bool = True):
    detectors = {name: make_detector(name) for name in ("haar", "yunet")}
    samples = []
    invalid = 0
    with csv_file.open(newline="", encoding="utf-8-sig") as csv_input:
        rows = csv.DictReader(csv_input)
        if not rows.fieldnames or not {"image", "age"} <= set(rows.fieldnames):
            raise ValueError("CSV must contain image and age columns.")
        for row in rows:
            try:
                age = float(row["age"])
                if not math.isfinite(age) or not 0 <= age <= 116:
                    raise ValueError("Age must be between 0 and 116.")
                path = csv_file.parent / row["image"]
                with path.open("rb") as image_file:
                    contents = image_file.read(MAX_UPLOAD_BYTES + 1)
                if len(contents) > MAX_UPLOAD_BYTES:
                    raise InvalidImage("Image exceeds the 10 MB upload limit.")
                rgb = decode_image(contents)
            except (OSError, TypeError, ValueError) as exc:
                print(f"Skipped CSV line {rows.line_num}: {exc}")
                invalid += 1
                continue

            errors = {}
            for detector, warning, predictions in score_image(estimator, detectors, rgb, use_flip):
                if warning:
                    print(f"CSV line {rows.line_num} ({detector}): {warning}")
                for views, prediction in predictions.items():
                    errors[(detector, views)] = prediction - age
            samples.append((age, errors))
    return samples, invalid


def print_report(samples, invalid, use_flip):
    baseline = ("haar", "single")
    print(f"\nValid inputs: {len(samples)}; invalid inputs: {invalid}")
    if not samples:
        return
    for key in STRATEGIES:
        if key[1] == "flip" and not use_flip:
            continue
        accepted = [errors[key] for _, errors in samples if key in errors]
        label = "/".join(key)
        print(f"\n{label}: {describe(accepted)}; coverage={len(accepted)}/{len(samples)}")
        if key != baseline:
            paired = [(errors[baseline], errors[key]) for _, errors in samples if key in errors and baseline in errors]
            if paired:
                delta = mean(abs(new) - abs(old) for old, new in paired)
                print(f"  Change in MAE vs haar/single on shared inputs: {delta:+.2f} years (n={len(paired)})")
            else:
                print("  No shared inputs with haar/single.")
        for low, high in AGE_BANDS:
            eligible = [errors for age, errors in samples if low <= age < high]
            if eligible:
                selected = [errors[key] for errors in eligible if key in errors]
                print(f"  Ages {low}–{high - 1}: {describe(selected)}; coverage={len(selected)}/{len(eligible)}")


def main():
    parser = argparse.ArgumentParser(description="Compare age estimators on the same labeled portraits.")
    parser.add_argument("csv_file", type=Path, help="CSV with image and age columns; image paths are relative to the CSV.")
    parser.add_argument("--model", type=Path, default=Path(os.getenv("MODEL_PATH", "age-trained.keras")))
    parser.add_argument("--single-only", action="store_true", help="Skip horizontally flipped estimates.")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Age model not found: {args.model}")
    estimator = AgeEstimator.load(args.model, "full")
    samples, invalid = run_evaluation(estimator, args.csv_file, not args.single_only)
    print_report(samples, invalid, not args.single_only)


if __name__ == "__main__":
    main()
