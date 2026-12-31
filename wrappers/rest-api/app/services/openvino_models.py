# License: Apache 2.0. See LICENSE file in root directory.
# Copyright(c) 2026 RealSense, Inc. All Rights Reserved.

"""Models on OpenVINO: this host's NPU, Intel GPU or CPU. Optional; without OpenVINO there are no devices."""

from functools import lru_cache
from pathlib import Path
from typing import Any, List, Optional, Tuple

try:
    import openvino
except ImportError:
    openvino = None


@lru_cache()
def devices() -> List[str]:
    """Which of "npu", "gpu" and "cpu" OpenVINO can use here, preferred first."""
    try:
        have = {d.split(".")[0].lower() for d in openvino.Core().available_devices} if openvino else set()
    except Exception:
        have = set()
    return [d for d in ("npu", "gpu", "cpu") if d in have]


@lru_cache(maxsize=None)
def compile_model(path: Path, device: str, shape: Optional[Tuple[int, ...]] = None) -> Any:
    """Compiled once per server run (it takes seconds); make an infer request per user of it."""
    core = openvino.Core()
    model = core.read_model(str(path))
    if shape:  # NPUs need a fixed one
        model.reshape(list(shape))
    # One CPU thread: it is then the caller's, whose CPU time is measured
    config = {"PERFORMANCE_HINT": "LATENCY", **({"INFERENCE_NUM_THREADS": 1} if device == "cpu" else {})}
    return core.compile_model(model, device.upper(), config)
