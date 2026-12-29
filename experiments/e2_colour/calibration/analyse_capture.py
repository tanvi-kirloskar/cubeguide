#!/usr/bin/env python3
"""Exploratory six-centre colour calibration for CubeGuide E2.

This script samples a small fixed ROI at each image centre. It deliberately does
not attempt face detection, perspective rectification, or nine-sticker sampling.
Raw images are expected in the ignored local-data/ directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROI_FRACTION = 0.035


def euclidean_distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        raise ValueError("Vectors must have equal dimensions.")
    return float(np.linalg.norm(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)))


def centre_roi(image: np.ndarray, fraction: float = ROI_FRACTION) -> np.ndarray:
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a non-empty three-channel image.")
    if not 0 < fraction <= 0.25:
        raise ValueError("ROI fraction must be in (0, 0.25].")
    height, width = image.shape[:2]
    roi_width = max(16, int(round(width * fraction)))
    roi_height = max(16, int(round(height * fraction)))
    cx, cy = width // 2, height // 2
    x0, x1 = max(0, cx - roi_width // 2), min(width, cx + (roi_width + 1) // 2)
    y0, y1 = max(0, cy - roi_height // 2), min(height, cy + (roi_height + 1) // 2)
    return image[y0:y1, x0:x1]


def sample_median_rgb_lab(image_path: Path) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int]]:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    roi = centre_roi(image_bgr)
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    median_rgb = np.median(roi_rgb.reshape(-1, 3), axis=0).astype(np.float32)
    median_bgr_float = (median_rgb[::-1] / 255.0).reshape(1, 1, 3).astype(np.float32)
    lab = cv2.cvtColor(median_bgr_float, cv2.COLOR_BGR2Lab)[0, 0]
    return (
        tuple(float(round(v, 3)) for v in median_rgb),
        tuple(float(round(v, 3)) for v in lab),
        (int(roi.shape[1]), int(roi.shape[0])),
    )


def leave_one_image_out(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = sorted({row["face_colour"] for row in rows})
    results: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        centroids: dict[str, np.ndarray] = {}
        for label in labels:
            training = [
                np.asarray(other["lab_median"], dtype=np.float64)
                for j, other in enumerate(rows)
                if j != index and other["face_colour"] == label
            ]
            if training:
                centroids[label] = np.mean(training, axis=0)
        sample = np.asarray(row["lab_median"], dtype=np.float64)
        distances = sorted(
            ((label, euclidean_distance(tuple(sample), tuple(centroid))) for label, centroid in centroids.items()),
            key=lambda item: item[1],
        )
        predicted, best_distance = distances[0]
        results.append({
            "id": row["id"],
            "face_colour": row["face_colour"],
            "predicted_colour": predicted,
            "correct": predicted == row["face_colour"],
            "delta_e_76_to_predicted_centroid": round(best_distance, 4),
            "runner_up_colour": distances[1][0] if len(distances) > 1 else None,
            "runner_up_delta_e_76": round(distances[1][1], 4) if len(distances) > 1 else None,
        })
    return results


def run(repo_root: Path, manifest_path: Path, data_dir: Path, output_dir: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    measured: list[dict[str, Any]] = []
    for entry in manifest["images"]:
        image_path = data_dir / manifest["dataset_id"] / manifest["capture_session"] / entry["filename"]
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Missing private capture image: {image_path}. "
                "Place the originals under local-data/; raw images are not stored in Git."
            )
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {entry['filename']}: expected {entry['sha256']}, got {digest}")
        rgb, lab, roi_size = sample_median_rgb_lab(image_path)
        measured.append({
            "id": entry["id"],
            "filename": entry["filename"],
            "face_colour": entry["face_colour"],
            "capture_condition": entry["capture_condition"],
            "rgb_median": rgb,
            "lab_median": lab,
            "roi_width_px": roi_size[0],
            "roi_height_px": roi_size[1],
        })

    predictions = leave_one_image_out(measured)
    correct = sum(1 for item in predictions if item["correct"])
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for item in predictions:
        confusion[item["face_colour"]][item["predicted_colour"]] += 1

    by_colour: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for item in measured:
        by_colour[item["face_colour"]].append(item["lab_median"])
    prototypes = {
        label: [round(float(v), 4) for v in np.mean(values, axis=0)]
        for label, values in sorted(by_colour.items())
    }

    output = {
        "experiment_id": "E2-CAL-003",
        "dataset_id": manifest["dataset_id"],
        "capture_session": manifest["capture_session"],
        "method": "fixed centre ROI median RGB -> CIELAB (D65) -> leave-one-image-out nearest class centroid using Delta E 76",
        "roi_fraction_of_frame_width_and_height": ROI_FRACTION,
        "sample_count": len(measured),
        "class_count": len(prototypes),
        "correct_count": correct,
        "exploratory_accuracy": round(correct / len(predictions), 4) if predictions else None,
        "class_prototypes_lab": prototypes,
        "measurements": measured,
        "predictions": predictions,
        "confusion_matrix": {label: dict(counts) for label, counts in sorted(confusion.items())},
        "interpretation": "Exploratory centre-sticker proxy only. This is not a face-detection, nine-sticker, 54-sticker, or independent-subject validation result.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "e2-calibration-capture-003-results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "e2-calibration-capture-003-measurements.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "filename", "face_colour", "capture_condition", "r", "g", "b", "L", "a", "b_lab", "roi_width_px", "roi_height_px"])
        writer.writeheader()
        for row in measured:
            writer.writerow({
                "id": row["id"], "filename": row["filename"], "face_colour": row["face_colour"],
                "capture_condition": row["capture_condition"],
                "r": row["rgb_median"][0], "g": row["rgb_median"][1], "b": row["rgb_median"][2],
                "L": row["lab_median"][0], "a": row["lab_median"][1], "b_lab": row["lab_median"][2],
                "roi_width_px": row["roi_width_px"], "roi_height_px": row["roi_height_px"],
            })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--manifest", type=Path, default=Path("datasets/manifests/d01-frontal-calibration-capture-003.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("local-data"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/e2_colour/calibration/reports"))
    args = parser.parse_args()
    manifest_path = args.manifest if args.manifest.is_absolute() else args.repo_root / args.manifest
    data_dir = args.data_dir if args.data_dir.is_absolute() else args.repo_root / args.data_dir
    output_dir = args.output_dir if args.output_dir.is_absolute() else args.repo_root / args.output_dir
    result = run(args.repo_root, manifest_path, data_dir, output_dir)
    print(f"Experiment: {result['experiment_id']}")
    print(f"Samples: {result['sample_count']} across {result['class_count']} colours")
    print(f"Leave-one-image-out centre-proxy accuracy: {result['correct_count']}/{result['sample_count']} ({result['exploratory_accuracy']:.1%})")
    print("Interpretation: exploratory only; not a full-sticker or independent-subject validation.")


if __name__ == "__main__":
    main()
