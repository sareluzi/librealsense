# License: Apache 2.0. See LICENSE file in root directory.
# Copyright(c) 2026 RealSense, Inc. All Rights Reserved.

"""Skeletons (17 COCO joints) of detected persons, on this host's NPU, GPU or CPU.

Optional: needs the RTMPose model file (settings PERSON_POSE_MODEL) and ONNX Runtime (GPU, CPU) or
OpenVINO (NPU). Pre- and post-processing follow the model's own pipeline.json: the box widened by 1.25
to the 192x256 input's aspect ratio, ImageNet normalization, and SimCC decoding (joint = argmax / 2).
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from app.services import openvino_models, person_detector
from app.services.person_motion import BOX_BETA, BOX_MIN_CUTOFF_HZ, OneEuro

INPUT_W, INPUT_H = 192, 256
PADDING = 1.25
SIMCC_SPLIT = 2.0
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def status(model_path: Path) -> Dict[str, Any]:
    """Whether skeletons can run here, on which devices (preferred first), and if not, why."""
    if not Path(model_path).is_file():
        return {"available": False, "devices": [], "reason": f"No pose model at {model_path}"}
    have = person_detector.ort.get_available_providers() if person_detector.ort else []
    devices = ["npu"] * ("npu" in openvino_models.devices()) + [d for d in ("gpu", "cpu") if person_detector.PROVIDERS[d] in have]
    return {"available": bool(devices), "devices": devices,
            "reason": None if devices else "Neither ONNX Runtime nor OpenVINO with an NPU is installed"}


def crop(rgb: np.ndarray, bbox: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Model input for one box, and the (scale, offset) that take input pixels back to the image."""
    x1, y1, x2, y2 = bbox
    w, h = max(x2 - x1, 1) * PADDING, max(y2 - y1, 1) * PADDING
    w, h = max(w, h * INPUT_W / INPUT_H), max(h, w * INPUT_H / INPUT_W)
    scale = np.array([w / INPUT_W, h / INPUT_H], np.float32)
    offset = np.array([(x1 + x2 - w) / 2, (y1 + y2 - h) / 2], np.float32)

    back = np.array([[scale[0], 0, offset[0]], [0, scale[1], offset[1]]])
    x = (person_detector.warp(rgb, back, INPUT_W, INPUT_H) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32), scale, offset


def decode(simcc_x: np.ndarray, simcc_y: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """17 x (x, y, score) in image pixels; the score is the weaker of the two axes' peaks."""
    x, y = simcc_x[0], simcc_y[0]
    xy = np.stack([x.argmax(axis=1), y.argmax(axis=1)], axis=1) / SIMCC_SPLIT * scale + offset
    return np.column_stack([xy, np.minimum(x.max(axis=1), y.max(axis=1))])


class PoseEstimator:
    def __init__(self, model_path: Path, device: str):
        self.device = device
        self._run: Callable[[np.ndarray], Sequence[np.ndarray]]
        if device == "npu":
            request = openvino_models.compile_model(model_path, "npu", (1, 3, INPUT_H, INPUT_W)).create_infer_request()
            self._run = lambda x: [request.infer([x])[name] for name in ("simcc_x", "simcc_y")]
        else:
            self._run = person_detector.open_model(model_path, device, ("simcc_x", "simcc_y"))
        self._filters: Dict[int, Tuple[OneEuro, float]] = {}  # track -> joint smoothing, time of its last frame

    def estimate(self, rgb: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
        x, scale, offset = crop(rgb, bbox)
        return decode(*self._run(x), scale, offset)

    def smooth(self, joints: Dict[int, np.ndarray], t: float) -> None:
        """Steady each track's joints in place, like its box; tracks no longer seen are forgotten."""
        filters = {}
        for track, j in joints.items():
            f, last = self._filters.get(track) or (OneEuro(BOX_MIN_CUTOFF_HZ, BOX_BETA), t)
            j[:, :2] = f(j[:, :2].copy(), t - last)
            filters[track] = (f, t)
        self._filters = filters
