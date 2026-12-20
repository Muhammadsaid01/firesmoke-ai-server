from ultralytics import YOLO

from app.core.config import settings


model = YOLO(str(settings.MODEL_PATH))

print("Model:", settings.MODEL_PATH)
print("Device:", settings.MODEL_DEVICE)

for threshold in [0.01, 0.05, 0.10, 0.15, 0.20]:

    results = model.predict(
        source="samples/smoke.jpg",
        conf=threshold,
        iou=0.7,
        imgsz=640,
        device=settings.MODEL_DEVICE,
        verbose=False
    )

    print("\n" + "=" * 50)
    print("Threshold:", threshold)
    print("=" * 50)

    for result in results:

        print("Total detections:", len(result.boxes))

        for box in result.boxes:

            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            print(
                f"Class: {model.names[class_id]} | "
                f"Confidence: {confidence:.2%}"
            )