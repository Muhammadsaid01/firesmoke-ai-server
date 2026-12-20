import random
from pathlib import Path

from ultralytics import YOLO
from app.core.config import settings


dataset = (
    Path.home()
    / "FireSmokeAI-training"
    / "datasets"
    / "firesmoke_v2_dataset"
    / "test"
)

model = YOLO(str(settings.MODEL_PATH))

candidates = []

for label in (dataset / "labels").glob("*.txt"):
    lines = label.read_text().splitlines()

    if any(
        line.split()[0] == "0"
        for line in lines
        if line.strip()
    ):
        candidates.extend(
            (dataset / "images").glob(label.stem + ".*")
        )

random.seed(42)

images = random.sample(
    sorted(candidates),
    min(20, len(candidates))
)

assert images, "No smoke test images found"

passed = 0

for image in images:

    result = model.predict(
        source=str(image),
        conf=settings.SMOKE_CONFIDENCE,
        iou=settings.IOU_THRESHOLD,
        imgsz=settings.IMAGE_SIZE,
        device=settings.MODEL_DEVICE,
        classes=[0],
        verbose=False
    )[0]

    detected = len(result.boxes) > 0

    confidence = max(
        (float(box.conf.item()) for box in result.boxes),
        default=0.0
    )

    passed += int(detected)

    print(
        f"{image.name} | "
        f"{'PASS' if detected else 'MISS'} | "
        f"{confidence:.2%}"
    )

print("=" * 60)
print(f"Smoke detected: {passed}/{len(images)}")
print(f"Image detection rate: {passed / len(images):.2%}")