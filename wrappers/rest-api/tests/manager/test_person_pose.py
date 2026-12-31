# License: Apache 2.0. See LICENSE file in root directory.
# Copyright(c) 2026 RealSense, Inc. All Rights Reserved.

"""Skeletons on the host: crop and joint geometry, smoothing, the worker's life, and running without the
model or a runtime. No device needed; no model either."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.models.person_analytics import PersonAnalyticsConfig
from app.services import openvino_models, person_analytics as analytics, person_detector, person_pose as pp
from app.services.person_analytics import PersonAnalytics

RGB = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)


@pytest.mark.parametrize("bbox", [[200, 100, 300, 400], [100, 200, 500, 300], [-20, 350, 90, 520]],
                         ids=["tall", "wide", "off_the_image"])
def test_joint_found_in_the_crop_maps_back_to_the_image(bbox):
    x, scale, offset = pp.crop(RGB, bbox)
    assert x.shape == (1, 3, pp.INPUT_H, pp.INPUT_W) and x.dtype == np.float32
    assert scale[0] == pytest.approx(scale[1])  # not stretched
    sx, sy = np.zeros((1, 17, 384), np.float32), np.zeros((1, 17, 512), np.float32)
    sx[0, :, 192], sy[0, :, 256] = 0.9, 0.7  # every joint at the center of the input
    joints = pp.decode(sx, sy, scale, offset)
    assert joints.shape == (17, 3)
    assert joints[0] == pytest.approx([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2, 0.7])


def test_crop_with_and_without_opencv(monkeypatch):
    pytest.importorskip("cv2")
    want, scale, offset = pp.crop(RGB, [200, 100, 300, 400])
    monkeypatch.setattr(person_detector, "cv2", None)
    got, *back = pp.crop(RGB, [200, 100, 300, 400])
    assert np.abs(got - want).mean() < 3 / 57  # 3 gray levels: cv2 rounds positions to 1/32 px, seen on pure noise
    assert np.array_equal(back, [scale, offset])


def test_smoothing_steadies_joints_per_track_and_forgets_lost_ones():
    pose = pp.PoseEstimator.__new__(pp.PoseEstimator)
    pose._filters = {}
    rng, xs = np.random.default_rng(1), []
    for i in range(90):
        j = np.column_stack([np.full((17, 2), 100.0) + rng.normal(0, 3, (17, 2)), np.full(17, 0.8)])
        pose.smooth({4: j}, i / 30)
        xs.append(j[0, 0])
    assert np.std(xs[45:]) < 1.5 and j[0, 2] == 0.8
    pose.smooth({5: j}, 4.0)
    assert list(pose._filters) == [5]


def test_status_lists_devices_and_says_what_is_missing(monkeypatch, tmp_path):
    model = tmp_path / "pose.onnx"
    assert "No pose model" in pp.status(model)["reason"]
    model.write_bytes(b"x")
    monkeypatch.setattr(openvino_models, "devices", lambda: ["npu", "gpu", "cpu"])
    monkeypatch.setattr(person_detector, "ort", None)
    assert pp.status(model) == {"available": True, "devices": ["npu"], "reason": None}
    monkeypatch.setattr(openvino_models, "devices", lambda: [])
    s = pp.status(model)
    assert not s["available"] and "installed" in s["reason"]
    monkeypatch.setattr(person_detector, "ort",
                        SimpleNamespace(get_available_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]))
    assert pp.status(model)["devices"] == ["gpu", "cpu"]


# ---- Through PersonAnalytics ----

def _publish(pa, n):
    intr = SimpleNamespace(fx=600.0, fy=600.0, ppx=320.0, ppy=240.0)
    profile = SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: intr))
    color = SimpleNamespace(get_data=lambda: RGB, get_width=lambda: 640, get_height=lambda: 480,
                            get_profile=lambda: profile, get_frame_number=lambda: n)
    color.as_video_frame = lambda: color
    person = {"bbox": [200, 100, 300, 400], "score": 90, "distance_m": 2.0, "world": None, "com_px": None}
    pa._publish("dev", [person], n, n * 1000 / 30, color, {})


def _skeleton_events(emit):
    return [c.args[1] for c in emit.call_args_list if c.args[0] == analytics.SKELETONS_EVENT]


def _until(condition, what):
    for _ in range(200):
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError(what)


def test_skeletons_follow_the_config(monkeypatch):
    opened = []

    class Pose(pp.PoseEstimator):
        def __init__(self, model, device):
            opened.append(device)
            self._filters = {}

        def estimate(self, rgb, bbox):
            return np.column_stack([np.full((17, 2), 250.0), np.full(17, 0.8)])

    monkeypatch.setattr(pp, "PoseEstimator", Pose)
    emit = MagicMock()
    pa = PersonAnalytics(emit)
    _publish(pa, 0)
    assert not pa._models  # off by default

    pa.set_config("dev", PersonAnalyticsConfig(skeleton=True))
    _publish(pa, 1)
    _until(lambda: opened, "model not loaded")
    _publish(pa, 2)
    _until(lambda: _skeleton_events(emit), "no skeletons")
    event = _skeleton_events(emit)[0]
    assert event["od_frame_number"] == 2 and event["skeleton_device"] == "npu" and event["image"]["width"] == 640
    assert event["skeletons"][0]["joints"][16] == [250.0, 250.0, 0.8]

    pa.set_config("dev", PersonAnalyticsConfig(skeleton=True, skeleton_device="gpu"))
    _publish(pa, 3)
    _until(lambda: opened == ["npu", "gpu"], "device not switched")
    pa.set_config("dev", PersonAnalyticsConfig())
    _publish(pa, 4)
    assert not pa._models


def test_skeletons_turn_off_when_the_model_cannot_load(monkeypatch):
    monkeypatch.setattr(pp, "PoseEstimator", MagicMock(side_effect=RuntimeError("bad model")))
    pa = PersonAnalytics(MagicMock())
    pa.set_config("dev", PersonAnalyticsConfig(skeleton=True, nms_score=50))
    _publish(pa, 1)
    _until(lambda: not pa.get_config("dev").skeleton, "still on")
    assert pa.get_config("dev").nms_score == 50


def test_config_rejects_skeletons_on_a_missing_device(monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import app.api.dependencies as dependencies
    from app.services.rs_manager import RealSenseManager
    mgr = RealSenseManager(MagicMock())
    mgr.get_device = MagicMock()
    monkeypatch.setattr(dependencies, "_realsense_manager", mgr)
    client, base = TestClient(app), "/api/v1/devices/dev/person-analytics"
    monkeypatch.setattr(pp, "status", lambda model: {"available": True, "devices": ["gpu", "cpu"], "reason": None})
    assert client.get(f"{base}/skeleton").json()["devices"] == ["gpu", "cpu"]
    r = client.put(f"{base}/config", json={"skeleton": True, "skeleton_device": "npu"})
    assert r.status_code == 400 and "gpu, cpu" in r.text
    assert client.put(f"{base}/config", json={"skeleton": True, "skeleton_device": "gpu"}).status_code == 200
