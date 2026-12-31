# License: Apache 2.0. See LICENSE file in root directory.
# Copyright(c) 2026 RealSense, Inc. All Rights Reserved.

"""Hands near the camera, their 21 joints and their gesture, on this host's NPU, GPU or CPU.

Optional: needs OpenVINO and Google's gesture_recognizer.task (settings HAND_GESTURE_MODEL). The bundle's
four models run as in MediaPipe's own graphs (mediapipe/tasks/cc/vision: hand_detector, hand_landmarks_detector
and hand_gesture_recognizer): palms in the whole image, then for each palm a rotated crop of the hand, its
joints, and the gesture they make. Unlike there, palms are also looked for in overlapping tiles: in the whole
1280x720 image the detector misses most hands beyond 0.8 m, with the tiles it finds them up to 1.5 m.
"""

import io
import math
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.services import openvino_models
from app.services.person_detector import nms, warp
from app.services.person_motion import BOX_BETA, BOX_MIN_CUTOFF_HZ, OneEuro

PALM_SIZE, HAND_SIZE = 192, 224
MIN_SCORE = 0.5          # palm, hand presence and gesture
PALM_NMS_IOU = 0.3
HAND_SCALE, HAND_SHIFT = 2.6, -0.5  # palm box -> crop of the whole hand
PALM_JOINTS = (0, 5, 9, 13, 17)     # wrist and knuckles: flat and wide enough for a depth reading
HAND_SPAN_M = 0.09       # typical wrist to middle knuckle, and across the knuckles
MAX_HAND_SPAN_M = 0.16   # a depth that makes the hand larger is not the hand's
GESTURE_FRAMES = 3       # frames a new gesture must last to be reported
MODELS = ("hand_detector", "hand_landmarks_detector", "gesture_embedder", "canned_gesture_classifier")


def status(model_path: Path) -> Dict[str, Any]:
    """Whether gestures can run here, on which devices (preferred first), and if not, why."""
    if not Path(model_path).is_file():
        return {"available": False, "devices": [], "reason": f"No hand gesture model at {model_path}"}
    devices = openvino_models.devices()
    return {"available": bool(devices), "devices": devices,
            "reason": None if devices else "OpenVINO is not installed (pip install openvino)"}


@lru_cache(maxsize=None)
def _load(model_path: Path, device: str) -> Tuple[List[Any], List[str]]:
    """The bundle's models, compiled, and the gesture names."""
    with zipfile.ZipFile(model_path) as bundle, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for task in bundle.namelist():
            zipfile.ZipFile(io.BytesIO(bundle.read(task))).extractall(tmp)
        files = [Path(tmp) / f"{m}.tflite" for m in MODELS]
        labels = zipfile.ZipFile(files[-1]).read("labels.txt").decode().split()
        return [openvino_models.compile_model(f, device, (1, 128) if f == files[-1] else None) for f in files], labels


def _anchors() -> np.ndarray:
    grid = lambda n: (np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2) + 0.5) / n
    return np.concatenate([np.repeat(grid(24), 2, 0), np.repeat(grid(12), 6, 0)]) * PALM_SIZE


ANCHORS = _anchors()


@lru_cache()
def tiles(width: int, height: int) -> List[Tuple[float, float, float]]:
    """Squares (x, y, size) to look for palms in: one around the whole image, then ones 2/3 its height."""
    full, size = max(width, height), min(width, height) * 2 / 3
    starts = lambda length: np.linspace(0, length - size, math.ceil((length - size) / (size * 5 / 6)) + 1)
    return [((width - full) / 2, (height - full) / 2, full), *((x, y, size) for y in starts(height) for x in starts(width))]


def decode_palms(raw: np.ndarray, logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Palms as N x 9 x 2 points in the detector's input (box center, box size, then 7 key points), and scores."""
    logits = logits.reshape(-1)
    keep = logits >= math.log(MIN_SCORE / (1 - MIN_SCORE))
    palms = raw.reshape(-1, 9, 2)[keep]
    palms[:, [0, *range(2, 9)]] += ANCHORS[keep][:, None]
    return palms, logits[keep]


def hand_crop(palm: np.ndarray) -> np.ndarray:
    """2x3 matrix from the hand crop's pixels (fingers up) to the image, for a palm in image pixels."""
    center, size, wrist, middle = palm[0], palm[1], palm[2], palm[4]
    rotation = math.pi / 2 - math.atan2(wrist[1] - middle[1], middle[0] - wrist[0])
    c, s = math.cos(rotation), math.sin(rotation)
    center = center + size[1] * HAND_SHIFT * np.array([-s, c])
    k = size.max() * HAND_SCALE / HAND_SIZE
    linear = k * np.array([[c, -s], [s, c]])
    return np.column_stack([linear, center - linear @ [HAND_SIZE / 2, HAND_SIZE / 2]])


def _view(rgb: np.ndarray, back: np.ndarray, size: int) -> np.ndarray:
    return warp(rgb, back, size, size)[None].astype(np.float32) * np.float32(1 / 255)


def _canonical(joints: np.ndarray) -> np.ndarray:
    """Joints relative to the wrist, scaled to the hand's size: what the gesture model takes."""
    j = joints - joints[0]
    return (j / (np.ptp(j[:, :2], axis=0).max() + 1e-5))[None].astype(np.float32)


def hand_distance(joints: np.ndarray, depth_mm: Optional[np.ndarray], fx: float) -> Tuple[Optional[float], float]:
    """(measured distance or None, distance to judge closeness by), m.

    Too close to the camera there is no depth, or only the background's: then the hand's size tells.
    """
    span = max(np.linalg.norm(joints[a, :2] - joints[b, :2]) for a, b in ((0, 9), (5, 17)))
    if depth_mm is not None:
        h, w = depth_mm.shape
        windows = [depth_mm[max(0, y - 4):y + 5, max(0, x - 4):x + 5].ravel()
                   for x, y in joints[list(PALM_JOINTS), :2].astype(int) if 0 <= x < w and 0 <= y < h]
        depths = np.concatenate(windows or [np.empty(0)])
        depths = depths[depths > 0]
        if depths.size >= 20:
            z = float(np.percentile(depths, 25)) / 1000  # the near side: gaps show the background
            if span * z / fx <= MAX_HAND_SPAN_M:
                return z, z
    return None, HAND_SPAN_M * fx / max(span, 1)


class HandGestures:
    def __init__(self, model_path: Path, device: str):
        compiled, self._labels = _load(model_path, device)
        self._palm, self._hand, self._embed, self._classify = (self._runner(c) for c in compiled)
        self._hands: List[Dict[str, Any]] = []  # the last frame's hands, to steady this one's

    @staticmethod
    def _runner(compiled: Any):
        request = compiled.create_infer_request()
        names = [o.get_any_name() for o in compiled.outputs]

        def run(inputs: Any) -> List[np.ndarray]:
            out = request.infer(inputs)
            return [np.array(out[n]) for n in names]
        return run

    def find(self, rgb: np.ndarray, depth_mm: Optional[np.ndarray], fx: float, max_distance_m: float
             ) -> List[Dict[str, Any]]:
        """Hands within max_distance_m: joints (21 x [x, y] image pixels), gesture, score, distance."""
        found, seen = [], []
        # Largest first: a tile that cuts through a hand can take a part of it for another, smaller palm
        for palm in sorted(self._palms(rgb), key=lambda p: -p[1].max()):
            if any((low < palm[0]).all() and (palm[0] < high).all() for low, high in seen):
                continue
            back = hand_crop(palm)
            joints, presence, right, world = self._hand([_view(rgb, back, HAND_SIZE)])
            if presence.item() < MIN_SCORE:
                continue
            joints = joints.reshape(21, 3)
            size = np.hypot(*back[:, 0])
            image = np.column_stack([joints[:, :2] @ back[:, :2].T + back[:, 2], joints[:, 2] * size / 0.4])
            seen.append((image[:, :2].min(axis=0), image[:, :2].max(axis=0)))
            measured, distance = hand_distance(image, depth_mm, fx)
            if distance > max_distance_m:
                continue
            world = world.reshape(21, 3)
            world[:, :2] = world[:, :2] @ (back[:, :2] / size).T
            embedding, = self._embed({"hand": _canonical(image), "world_hand": _canonical(world), "handedness": right})
            scores = self._classify([embedding])[0].reshape(-1)
            best = int(scores.argmax())
            gesture = self._labels[best] if best and scores[best] >= MIN_SCORE else None  # 0 is "None"
            found.append({"joints": image[:, :2], "gesture": gesture, "score": float(scores[best]) if gesture else None,
                          "distance_m": measured})
        return found

    def _palms(self, rgb: np.ndarray) -> np.ndarray:
        palms, scores = [], []
        for x, y, size in tiles(rgb.shape[1], rgb.shape[0]):
            k = size / PALM_SIZE
            p, s = decode_palms(*self._palm([_view(rgb, np.array([[k, 0, x], [0, k, y]]), PALM_SIZE)]))
            palms.append(p * k + np.array([x, y]) * np.array([1, 0, *[1] * 7])[:, None])  # the box size only scales
            scores.append(s)
        palms = np.concatenate(palms)
        boxes = np.concatenate([palms[:, 0] - palms[:, 1] / 2, palms[:, 0] + palms[:, 1] / 2], axis=1)
        return palms[nms(boxes, np.concatenate(scores), PALM_NMS_IOU)]

    def steady(self, hands: List[Dict[str, Any]], t: float) -> None:
        """Smooth each hand's joints in place, and hold back a gesture until it lasts GESTURE_FRAMES."""
        previous, self._hands = self._hands, []
        for hand in hands:
            center = hand["joints"].mean(axis=0)
            reach = np.ptp(hand["joints"], axis=0).max()
            near = min(previous, key=lambda p: np.linalg.norm(p["center"] - center), default=None)
            if near is None or np.linalg.norm(near["center"] - center) > reach:
                near = {"filter": OneEuro(BOX_MIN_CUTOFF_HZ, BOX_BETA), "t": t, "shown": None, "next": None, "count": 0}
            else:
                previous.remove(near)
            near["count"] = near["count"] + 1 if hand["gesture"] == near["next"] else 1
            near["next"] = hand["gesture"]
            if near["count"] >= GESTURE_FRAMES:
                near["shown"] = near["next"]
            if hand["gesture"] != near["shown"]:
                hand["gesture"], hand["score"] = near["shown"], None
            hand["joints"] = near["filter"](hand["joints"].copy(), t - near["t"]).copy()
            near.update(center=center, t=t)
            self._hands.append(near)
