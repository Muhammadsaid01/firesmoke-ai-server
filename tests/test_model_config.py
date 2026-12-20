import hashlib
import json

import pytest

from app.core.model_config import (
    load_model_config,
    calculate_sha256,
    validate_probability,
)


@pytest.fixture
def model_config_fixture(tmp_path):

    model_path = tmp_path / "firesmoke_v2.pt"
    model_path.write_bytes(b"test-model-content")

    config = {
        "model_version": "2.0.0",
        "model_file": model_path.name,
        "task": "detect",
        "sha256": hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest(),
        "image_size": 640,
        "classes": {
            "0": "smoke",
            "1": "fire"
        },
        "thresholds": {
            "smoke": 0.20,
            "fire": 0.15
        },
        "nms_iou": 0.70,
        "production_ready": False
    }

    config_path = tmp_path / "model_config.json"

    config_path.write_text(
        json.dumps(config),
        encoding="utf-8"
    )

    return config_path, model_path, config


def save_config(path, config):

    path.write_text(
        json.dumps(config),
        encoding="utf-8"
    )


def test_valid_configuration(model_config_fixture):

    config_path, model_path, _ = model_config_fixture

    result = load_model_config(config_path)

    assert result.version == "2.0.0"
    assert result.model_path == model_path
    assert result.image_size == 640
    assert result.smoke_confidence == 0.20
    assert result.fire_confidence == 0.15
    assert result.iou_threshold == 0.70
    assert result.smoke_class_id == 0
    assert result.fire_class_id == 1
    assert result.production_ready is False


def test_missing_configuration(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_model_config(
            tmp_path / "missing.json"
        )


def test_missing_model(model_config_fixture):

    config_path, model_path, _ = model_config_fixture

    model_path.unlink()

    with pytest.raises(FileNotFoundError):
        load_model_config(config_path)


def test_invalid_sha256(model_config_fixture):

    config_path, _, config = model_config_fixture

    config["sha256"] = "invalid_hash"

    save_config(config_path, config)

    with pytest.raises(ValueError, match="SHA256"):
        load_model_config(config_path)


def test_modified_model(model_config_fixture):

    config_path, model_path, _ = model_config_fixture

    model_path.write_bytes(b"modified-model")

    with pytest.raises(ValueError, match="SHA256"):
        load_model_config(config_path)


def test_invalid_task(model_config_fixture):

    config_path, _, config = model_config_fixture

    config["task"] = "classify"

    save_config(config_path, config)

    with pytest.raises(ValueError):
        load_model_config(config_path)


def test_invalid_class_mapping(model_config_fixture):

    config_path, _, config = model_config_fixture

    config["classes"] = {
        "0": "fire",
        "1": "smoke"
    }

    save_config(config_path, config)

    with pytest.raises(ValueError):
        load_model_config(config_path)


@pytest.mark.parametrize(
    "image_size",
    [0, -640, 641, "640", True]
)
def test_invalid_image_size(
    model_config_fixture,
    image_size
):

    config_path, _, config = model_config_fixture

    config["image_size"] = image_size

    save_config(config_path, config)

    with pytest.raises(ValueError):
        load_model_config(config_path)


@pytest.mark.parametrize(
    "value",
    [-0.1, 0, 1.1, "0.2", True, None,
     float("nan"), float("inf")]
)
def test_invalid_probability(value):

    with pytest.raises(ValueError):
        validate_probability(value, "confidence")


@pytest.mark.parametrize(
    "value",
    [0.15, 0.20, 0.70, 1.0]
)
def test_valid_probability(value):

    assert validate_probability(
        value,
        "confidence"
    ) == value


def test_invalid_smoke_threshold(model_config_fixture):

    config_path, _, config = model_config_fixture

    config["thresholds"]["smoke"] = 1.5

    save_config(config_path, config)

    with pytest.raises(ValueError):
        load_model_config(config_path)


def test_invalid_fire_threshold(model_config_fixture):

    config_path, _, config = model_config_fixture

    config["thresholds"]["fire"] = -0.5

    save_config(config_path, config)

    with pytest.raises(ValueError):
        load_model_config(config_path)


def test_invalid_iou_threshold(model_config_fixture):

    config_path, _, config = model_config_fixture

    config["nms_iou"] = 1.5

    save_config(config_path, config)

    with pytest.raises(ValueError):
        load_model_config(config_path)


def test_invalid_model_path(model_config_fixture):

    config_path, _, config = model_config_fixture

    config["model_file"] = "../model.pt"

    save_config(config_path, config)

    with pytest.raises(ValueError):
        load_model_config(config_path)


def test_invalid_production_status(model_config_fixture):

    config_path, _, config = model_config_fixture

    config["production_ready"] = "false"

    save_config(config_path, config)

    with pytest.raises(ValueError):
        load_model_config(config_path)


def test_calculate_sha256(tmp_path):

    file_path = tmp_path / "test.pt"
    content = b"FireSmokeAI V2"

    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_sha256(file_path) == expected


def test_invalid_json(model_config_fixture):

    config_path, _, _ = model_config_fixture

    config_path.write_text("{invalid json")

    with pytest.raises(json.JSONDecodeError):
        load_model_config(config_path)