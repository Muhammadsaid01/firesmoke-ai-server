import argparse
from pathlib import Path

from ultralytics import YOLO


def validate_model(model_path: Path) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = YOLO(str(model_path))

    expected_classes = {
        0: "smoke",
        1: "fire",
    }

    if model.task != "detect":
        raise ValueError(
            f"Unexpected model task: {model.task}"
        )

    if model.names != expected_classes:
        raise ValueError(
            f"Invalid class mapping: {model.names}"
        )

    size_mb = model_path.stat().st_size / (1024 ** 2)

    print("=" * 50)
    print("MODEL VALIDATION")
    print("=" * 50)
    print(f"Model: {model_path.name}")
    print(f"Size: {size_mb:.2f} MiB")
    print(f"Task: {model.task}")
    print(f"Classes: {model.names}")
    print("Status: PASSED")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        type=Path,
        help="Path to YOLO model weights",
    )

    args = parser.parse_args()

    validate_model(args.model)
