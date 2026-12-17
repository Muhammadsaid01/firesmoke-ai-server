import argparse
import json
import time
from pathlib import Path

from app.detectors.fire_smoke import FireSmokeDetector
from app.utils.image_decoder import ImageDecoder


SAMPLES_DIR = Path("samples")
OUTPUT_DIR = Path("outputs/model_comparison")

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


def evaluate_model(model_path: Path) -> dict:
    detector = FireSmokeDetector(
        model_path=model_path
    )

    image_paths = sorted(
        path
        for path in SAMPLES_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError("No sample images found")

    report = {
        "model": model_path.name,
        "configuration": detector.get_model_info(),
        "total_images": len(image_paths),
        "results": [],
    }

    print(f"\nEvaluating: {model_path.name}")

    for image_path in image_paths:
        image = ImageDecoder.decode(
            image_path.read_bytes()
        )

        started_at = time.perf_counter()

        detections = detector.detect(image)

        elapsed_ms = round(
            (time.perf_counter() - started_at) * 1000,
            2,
        )

        fire = [
            item for item in detections
            if item["class_name"] == "fire"
        ]

        smoke = [
            item for item in detections
            if item["class_name"] == "smoke"
        ]

        result = {
            "image": image_path.name,
            "fire_detected": bool(fire),
            "smoke_detected": bool(smoke),
            "fire_confidence": max(
                (item["confidence"] for item in fire),
                default=0.0,
            ),
            "smoke_confidence": max(
                (item["confidence"] for item in smoke),
                default=0.0,
            ),
            "inference_time_ms": elapsed_ms,
            "detections": detections,
        }

        report["results"].append(result)

        print(
            f"{image_path.name:20} "
            f"Fire: {bool(fire)!s:5} "
            f"Smoke: {bool(smoke)!s:5} "
            f"Time: {elapsed_ms:.2f} ms"
        )

    report["average_inference_ms"] = round(
        sum(
            item["inference_time_ms"]
            for item in report["results"]
        ) / len(report["results"]),
        2,
    )

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "models",
        nargs="+",
        type=Path,
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for model_path in args.models:
        report = evaluate_model(model_path)

        output_path = (
            OUTPUT_DIR
            / f"{model_path.stem}_report.json"
        )

        output_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(
            f"Average inference: "
            f"{report['average_inference_ms']} ms"
        )

        print(f"Report saved: {output_path}")


if __name__ == "__main__":
    main()
