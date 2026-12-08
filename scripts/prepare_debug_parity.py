"""Generate Python preprocessing stage fixtures for the debug Android parity runner."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ANDROID_SRC = ROOT / "mobile_app" / "android" / "app" / "src"
ASSET_DIRS = (
    ANDROID_SRC / "debug" / "assets" / "phase3_parity",
    ANDROID_SRC / "profile" / "assets" / "phase3_parity",
)
SAVED_PYTHON = ROOT / "outputs" / "export" / "parity"
STAGE_NAMES = (
    "gray",
    "background_normalized",
    "otsu_mask",
    "after_component_filter",
    "crop",
    "resized",
    "preprocessed",
)


def preprocess_stages(gray: np.ndarray) -> dict[str, np.ndarray]:
    stages: dict[str, np.ndarray] = {"gray": gray.copy()}
    height, width = gray.shape
    if max(height, width) > 1600:
        scale = 1600 / max(height, width)
        gray = cv2.resize(
            gray,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        height, width = gray.shape
        stages["gray"] = gray.copy()
    if min(height, width) < 48:
        raise ValueError("image resolution too low")

    kernel = max(21, max(height, width) // 40)
    if kernel % 2 == 0:
        kernel += 1
    background = cv2.medianBlur(
        cv2.dilate(gray, np.ones((5, 5), np.uint8)), kernel
    )
    normalized = cv2.divide(gray, background, scale=255)
    stages["background_normalized"] = normalized.copy()

    threshold, _ = cv2.threshold(
        normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    ink = (normalized <= threshold).astype(np.uint8)
    stages["otsu_mask"] = ink * 255
    component_count, component_labels, stats, _ = cv2.connectedComponentsWithStats(
        ink, connectivity=8
    )
    if component_count > 1:
        keep = stats[:, cv2.CC_STAT_AREA] >= 12
        keep[0] = False
        ink = keep[component_labels].astype(np.uint8)
    stages["after_component_filter"] = ink * 255
    if ink.sum() < 0.0004 * ink.size:
        raise ValueError("signature appears empty")

    ys, xs = np.nonzero(ink)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    margin_x = max(2, int(round((x1 - x0 + 1) * 0.08)))
    margin_y = max(2, int(round((y1 - y0 + 1) * 0.08)))
    x0, x1 = max(0, x0 - margin_x), min(width - 1, x1 + margin_x)
    y0, y1 = max(0, y0 - margin_y), min(height - 1, y1 + margin_y)

    mask = cv2.dilate(ink, np.ones((3, 3), np.uint8))[y0 : y1 + 1, x0 : x1 + 1]
    crop = normalized[y0 : y1 + 1, x0 : x1 + 1]
    crop = np.where((mask > 0) & (crop <= threshold), crop, 255).astype(np.uint8)
    stages["crop"] = crop.copy()

    scale = min(256 / crop.shape[1], 128 / crop.shape[0])
    resized_width = max(1, min(256, int(round(crop.shape[1] * scale))))
    resized_height = max(1, min(128, int(round(crop.shape[0] * scale))))
    resized = cv2.resize(
        crop, (resized_width, resized_height), interpolation=cv2.INTER_AREA
    )
    stages["resized"] = resized.copy()
    canvas = np.full((128, 256), 255, np.uint8)
    top, left = (128 - resized_height) // 2, (256 - resized_width) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    stages["preprocessed"] = canvas
    return stages


def main() -> None:
    for assets_dir in ASSET_DIRS:
        expected_file = assets_dir / "parity_expected.json"
        stage_manifest_file = assets_dir / "python_stages.json"
        entries = json.loads(expected_file.read_text(encoding="utf-8"))
        stage_manifest: dict[str, dict[str, object]] = {}
        for entry in entries:
            source = assets_dir / entry["file"]
            gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError(f"Could not read {source}")
            stages = preprocess_stages(gray)
            stem = entry["file"].removesuffix("_original.png")
            python_stage_files: dict[str, str] = {}
            stage_directory = assets_dir / "python_stages"
            stage_directory.mkdir(parents=True, exist_ok=True)
            for name in STAGE_NAMES:
                relative = f"python_stages/{stem}_{name}.png"
                target = assets_dir / relative
                if not cv2.imwrite(str(target), stages[name]):
                    raise RuntimeError(f"Could not write {target}")
                python_stage_files[name] = relative

            known_path = SAVED_PYTHON / f"{stem}_preprocessed.png"
            known = cv2.imread(str(known_path), cv2.IMREAD_GRAYSCALE)
            if known is None or not np.array_equal(known, stages["preprocessed"]):
                raise RuntimeError(
                    f"Generated Python input differs from saved parity input: {known_path}"
                )
            stage_manifest[entry["file"]] = {
                "preprocessed_png": python_stage_files["preprocessed"],
                "stages": python_stage_files,
            }

        stage_manifest_file.write_text(
            json.dumps(stage_manifest, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Prepared {len(entries)} parity stage manifests in {assets_dir}")


if __name__ == "__main__":
    main()
