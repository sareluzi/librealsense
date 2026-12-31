# License: Apache 2.0. See LICENSE file in root directory.
# Copyright(c) 2026 RealSense, Inc. All Rights Reserved.

"""Hand gestures on the host: palm decoding, the hand crop, how close a hand is, steadying, and running
through PersonAnalytics. No device or model needed."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.models.person_analytics import PersonAnalyticsConfig
from app.services import hand_gestures as hg, openvino_models, person_analytics as analytics
from app.services.person_analytics import PersonAnalytics

FX = 640.0


def hand(span_px, at=(320, 240)):
    """Joints of an upright open hand whose wrist to middle knuckle is span_px."""
    j = np.tile(np.array(at, float), (21, 1))
    for joint, (x, y) in {5: (-.4, -.95), 9: (0, -1), 13: (.3, -.9), 17: (.5, -.8)}.items():
        j[joint] += np.array([x, y]) * span_px
    return j


def test_palms_are_decoded_around_their_anchor():
    raw, logits = np.zeros((1, 2016, 18), np.float32), np.full((1, 2016, 1), -9, np.float32)
    cell = 2 * (24 * 5 + 7)  # 8 px stride: row 5, column 7, first of its two anchors
    raw[0, cell, :6] = [1, 2, 40, 40, 0, 20]  # center offset, size, wrist offset
    logits[0, cell] = 4
    (palm,), scores = hg.decode_palms(raw, logits)
    assert scores.tolist() == [4]
    assert palm[0].tolist() == [7.5 * 8 + 1, 5.5 * 8 + 2] and palm[1].tolist() == [40, 40]
    assert palm[2].tolist() == [60, 64]


def test_a_palm_seen_in_several_tiles_is_one_hand():
    where, size = np.array([400., 300.]), 60.0

    def detector(inputs):  # sees the palm wherever its tile contains it
        x, y, s = next(squares)
        raw, logits = np.zeros((1, 2016, 18), np.float32), np.full((1, 2016, 1), -9, np.float32)
        if x < where[0] < x + s and y < where[1] < y + s:
            k = s / hg.PALM_SIZE
            raw[0, 0] = np.tile((where - [x, y]) / k - hg.ANCHORS[0], 9)
            raw[0, 0, 2:4] = size / k
            logits[0, 0] = 3
        return raw, logits

    squares = iter(hg.tiles(1280, 720))
    g = hg.HandGestures.__new__(hg.HandGestures)
    g._palm = detector
    palm, = g._palms(np.zeros((720, 1280, 3), np.uint8))
    assert palm[0] == pytest.approx(where, abs=.01) and palm[1] == pytest.approx([size, size])


@pytest.mark.parametrize("size", [(1280, 720), (1280, 960), (640, 480), (424, 240)])
def test_tiles_cover_the_image(size):
    seen = np.zeros(size[::-1], bool)
    for x, y, s in hg.tiles(*size)[1:]:
        assert x >= 0 and y >= 0 and x + s <= size[0] + .01 and y + s <= size[1] + .01
        seen[round(y):round(y + s), round(x):round(x + s)] = True
    assert seen.all() and len(hg.tiles(*size)) <= 7


@pytest.mark.parametrize("fingers", [(0, -1), (1, 0), (0, 1), (-1, 0)], ids=["up", "right", "down", "left"])
def test_hand_crop_turns_the_fingers_up(fingers):
    fingers = np.array(fingers, float)
    wrist = np.array([300., 200.])
    palm = np.tile(wrist, (9, 1))
    palm[4] = wrist + 60 * fingers         # middle knuckle
    palm[0], palm[1] = wrist + 30 * fingers, 70  # box center, size
    back = hg.hand_crop(palm)
    to_crop = lambda p: np.linalg.solve(back[:, :2], p - back[:, 2])
    w, m = to_crop(wrist), to_crop(palm[4])
    assert m[0] == pytest.approx(w[0]) and m[1] < w[1]
    assert (0 < w).all() and (w < hg.HAND_SIZE).all()
    assert to_crop(wrist + 150 * fingers)[1] > 0  # room for the finger tips


def test_distance_comes_from_depth_unless_that_makes_the_hand_impossible():
    j = hand(60)
    assert hg.hand_distance(j, np.full((480, 640), 900, np.uint16), FX) == (0.9, 0.9)
    # Too close for depth: none, or the wall behind. Then the size tells: 0.09 m * 640 / 200 px
    big = hand(200)
    for depth in (np.zeros((480, 640), np.uint16), np.full((480, 640), 3000, np.uint16), None):
        measured, distance = hg.hand_distance(big, depth, FX)
        assert measured is None and distance == pytest.approx(0.288)
    assert hg.hand_distance(hand(20, at=(-50, -50)), np.full((480, 640), 900, np.uint16), FX)[0] is None  # outside


def _steady():
    g = hg.HandGestures.__new__(hg.HandGestures)
    g._hands = []
    return g


def test_a_gesture_is_reported_once_it_lasts():
    g, seen = _steady(), []
    for i, gesture in enumerate(["Victory"] * 5 + ["Thumb_Up"] + ["Victory"] * 2 + [None] * 4):
        h = {"joints": hand(60), "gesture": gesture, "score": 0.9, "distance_m": 1.0}
        g.steady([h], i / 30)
        seen.append(h["gesture"])
    assert seen == [None, None] + ["Victory"] * 8 + [None] * 2  # the one-frame Thumb_Up never shows


def test_two_hands_keep_their_own_gesture():
    g = _steady()
    for i in range(5):
        hands = [{"joints": hand(60, (100, 240)), "gesture": "Victory", "score": 1, "distance_m": 1},
                 {"joints": hand(60, (500, 240)), "gesture": "Open_Palm", "score": 1, "distance_m": 1}]
        hands = hands[::-1] if i % 2 else hands
        g.steady(hands, i / 30)
    assert {round(h["joints"][0][0]): h["gesture"] for h in hands} == {100: "Victory", 500: "Open_Palm"}


def test_status(monkeypatch, tmp_path):
    model = tmp_path / "g.task"
    assert "No hand gesture model" in hg.status(model)["reason"]
    model.write_bytes(b"x")
    monkeypatch.setattr(openvino_models, "devices", lambda: [])
    assert "OpenVINO" in hg.status(model)["reason"]
    monkeypatch.setattr(openvino_models, "devices", lambda: ["npu", "cpu"])
    assert hg.status(model) == {"available": True, "devices": ["npu", "cpu"], "reason": None}


def test_hands_need_no_person_and_are_off_by_default(monkeypatch):
    class Model:
        def __init__(self, path, device):
            pass

        def find(self, rgb, depth, fx, max_distance_m):
            assert max_distance_m == 0.8 and depth is None
            return [{"joints": hand(60), "gesture": "Thumb_Up", "score": 0.9, "distance_m": 0.7}]

    monkeypatch.setattr(hg, "HandGestures", Model)
    profile = SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: SimpleNamespace(fx=FX)))
    color = SimpleNamespace(get_data=lambda: np.zeros((480, 640, 3), np.uint8), get_width=lambda: 640, get_height=lambda: 480,
                            get_profile=lambda: profile, get_frame_number=lambda: 3, get_timestamp=lambda: 0.0)
    color.as_video_frame = lambda: color
    emit = MagicMock()
    pa = PersonAnalytics(emit)
    pa.on_frame("dev", color, None)
    assert not pa._models
    pa.set_config("dev", PersonAnalyticsConfig(hands=True, hands_max_distance_m=0.8, smoothing=False))
    for _ in range(100):
        pa.on_frame("dev", color, None)
        time.sleep(0.01)
        if emit.called:
            break
    name, event = emit.call_args.args
    assert name == analytics.HANDS_EVENT and event["hands_device"] == "npu" and event["image"] == {"width": 640, "height": 480}
    assert event["hands"][0]["gesture"] == "Thumb_Up" and len(event["hands"][0]["joints"]) == 21
    pa.stop_models("dev")
    assert not pa._models
