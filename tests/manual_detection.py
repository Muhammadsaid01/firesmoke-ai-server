import json
import time
from pathlib import Path

import cv2

from app.detectors.fire_smoke import FireSmokeDetector
from app.utils.image_decoder import ImageDecoder


SAMPLES_DIR = Path("samples")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)


def main():

    detector = FireSmokeDetector()

    image_paths = sorted(
        path for path in SAMPLES_DIR.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_paths:
        print("No sample images found")
        return

    for image_path in image_paths:

        print(f"\nTesting: {image_path.name}")

        image = ImageDecoder.decode(
            image_path.read_bytes()
        )

        start_time = time.perf_counter()

        detections = detector.detect(image)

        elapsed = (
            time.perf_counter() - start_time
        ) * 1000

        print(json.dumps(detections, indent=4))
        print(f"Inference time: {elapsed:.2f} ms")

        for detection in detections:

            bbox = detection["bbox"]

            x1 = int(bbox["x1"])
            y1 = int(bbox["y1"])
            x2 = int(bbox["x2"])
            y2 = int(bbox["y2"])

            class_name = detection["class_name"]
            confidence = detection["confidence"]

            color = (
                (0, 0, 255)
                if class_name == "fire"
                else (255, 180, 0)
            )

            label = f"{class_name}: {confidence:.1%}"

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                image,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        output_path = (
            OUTPUT_DIR / f"detected_{image_path.name}"
        )

        if not cv2.imwrite(str(output_path), image):
            raise RuntimeError(
                f"Failed to save: {output_path}"
            )

        print("Saved:", output_path)


if __name__ == "__main__":
    main()