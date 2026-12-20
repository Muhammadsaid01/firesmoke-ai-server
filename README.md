# FireSmokeAI V2

Real-time fire and smoke detection server for parking facilities and CCTV monitoring systems.

**Version:** 2.0.0
**Status:** MVP
**Model architecture:** YOLOv8n
**Communication protocol:** TCP/IP

## 1. Overview

FireSmokeAI is a computer vision system designed to detect fire and smoke in images received from external camera systems.

The system receives images through a TCP connection, performs AI inference, and returns structured JSON responses containing detection results, confidence scores, bounding box coordinates, and processing time.

## 2. Key Features

- Fire and smoke detection
- Custom fine-tuned YOLOv8n model
- Independent class-specific confidence thresholds
- TCP/IP server communication
- Structured JSON responses
- Multiple client connections
- Image validation and decoding
- Model integrity verification using SHA-256
- CPU and configurable accelerator support
- Node.js testing client
- Automated regression tests

## 3. Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.11 |
| Deep Learning | PyTorch |
| Object Detection | Ultralytics YOLOv8 |
| Image Processing | OpenCV |
| Numerical Computing | NumPy |
| Communication | TCP/IP |
| Client | Node.js |
| Testing | Pytest |
| Configuration | JSON, python-dotenv |

## 4. Model Information

| Parameter | Value |
| --- | --- |
| Model | firesmoke_v2.pt |
| Version | 2.0.0 |
| Architecture | YOLOv8n |
| Model size | 6.18 MiB |
| Parameters | 3,138,246 |
| Input image size | 640 |
| Training epochs | 30 |
| Best epoch | 20 |
| Smoke class ID | 0 |
| Fire class ID | 1 |
| Smoke threshold | 0.20 |
| Fire threshold | 0.15 |
| NMS IoU | 0.70 |

## 5. Dataset

The model was fine-tuned using public fire and smoke detection datasets and additional annotated company-provided images.

| Dataset split | Images |
| --- | ---: |
| Training | 14,263 |
| Validation | 1,708 |
| Testing | 2,305 |
| Total | 18,276 |

Dataset preparation included annotation validation, bounding box correction, duplicate filtering, and the inclusion of negative samples.

## 6. Model Evaluation

| Metric | V2 |
| --- | ---: |
| Precision | 73.43% |
| Recall | 64.97% |
| mAP@50 | 71.80% |
| mAP@50–95 | 40.86% |
| Smoke AP@50 | 80.74% |
| Fire AP@50 | 62.86% |

An additional smoke-positive image check returned smoke detections in 19 out of 20 selected test images. This is an image-level detection presence rate, not overall model accuracy.

## 7. Installation

Create a Python environment:

```bash
conda create -n firesmoke python=3.11 -y
conda activate firesmoke
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create the environment configuration:

```bash
cp .env.example .env
```

Place the supplied model weights and model configuration inside the `models/` directory.

## 8. Configuration

Default server configuration:

```dotenv
APP_NAME=FireSmokeAI
APP_VERSION=2.0.0
APP_ENV=development
SERVER_HOST=127.0.0.1
SERVER_PORT=9002
SOCKET_TIMEOUT=45
MODEL_CONFIG_PATH=models/model_config.json
MODEL_DEVICE=cpu
MAX_IMAGE_BYTES=2097152
MAX_REQUEST_BYTES=10485760
LOG_LEVEL=INFO
```

Model thresholds and class mappings are defined in `models/model_config.json`.

## 9. Start Server

```bash
python -m app.main
```

Default TCP endpoint:

```text
127.0.0.1:9002
```

## 10. Test Client

```bash
node clients/client.cjs 9002 127.0.0.1 samples/fire.jpg
```

Multiple images can be submitted through the same client invocation.

## 11. Automated Testing

```bash
python -m pytest tests/ -v
```

Latest regression test results:

- Total tests: 97
- Passed: 97
- Failed: 0
- Execution time: 2.62 seconds

## 12. Known Limitations

- Small, distant, or visually ambiguous fire and smoke regions may be missed.
- Sunlight reflections, vehicle lights, fog, and similar visual conditions may cause false positives.
- Class-specific thresholds remain provisional.
- Independent operational CCTV validation has not yet been completed.
- Dataset duplicate filtering does not guarantee complete scene independence.
- This version is an MVP and is not a certified fire alarm or production-ready safety system.

## 13. Future Improvements

- Independent CCTV dataset evaluation
- Hard-negative mining
- Improved small-object detection
- Temporal verification
- Performance optimization
- Production deployment validation
