"""CPU-only checks for single-device CANN trace identity."""

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.smoke

SUPPORT = Path(__file__).resolve().parents[1] / "nightly_support"
SPEC = importlib.util.spec_from_file_location("device_decoder", SUPPORT / "complete_profile.py")
decoder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(decoder)


@pytest.mark.parametrize("device", [0, 5, 12])
def test_uses_recorded_device(tmp_path, device):
    directory = tmp_path / f"device_{device}"
    directory.mkdir()
    info = {"DeviceInfo": [{"id": device, "hwts_frequency": 1000}]}
    (directory / f"info.json.{device}").write_text(json.dumps(info))
    assert decoder.device_info(directory) == info


def test_does_not_borrow_device_zero_metadata(tmp_path):
    directory = tmp_path / "device_5"
    directory.mkdir()
    wrong = json.dumps({"DeviceInfo": [{"id": 0, "hwts_frequency": 500}]})
    (directory / "info.json.0").write_text(wrong)
    with pytest.raises(FileNotFoundError):
        decoder.device_info(directory)
    (directory / "info.json.5").write_text(wrong)
    with pytest.raises(ValueError, match="does not match"):
        decoder.device_info(directory)


def test_rejects_mixed_device_window(tmp_path, monkeypatch):
    monkeypatch.setattr(decoder, "names_for", lambda path: {})
    for device in (0, 5):
        data = tmp_path / f"device_{device}" / "data"
        data.mkdir(parents=True)
        (data / "ffts_profile.data.0.slice_0").touch()
    with pytest.raises(ValueError, match="across device"):
        decoder.decode(tmp_path)
