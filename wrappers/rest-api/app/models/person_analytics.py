# License: Apache 2.0. See LICENSE file in root directory.
# Copyright(c) 2026 RealSense, Inc. All Rights Reserved.

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class PersonAnalyticsConfig(BaseModel):
    # Defaults match the C++ viewer's object detection NMS
    nms_score: int = Field(45, ge=0, le=100, description="Minimum detection score (0-100)")
    nms_iou: float = Field(0.55, ge=0.0, le=1.0, description="Overlap above which the lower-scored box is dropped")
    tracking: bool = Field(True, description="Keep an ID and name on each person across frames")
    velocity: bool = Field(True, description="Report each tracked person's velocity (needs tracking)")
    smoothing: bool = Field(True, description="Steady boxes and distances, keep a tracked person through a slightly "
                            "lower score or a few missed frames (needs tracking)")
    detection: Literal["camera", "host"] = Field(
        "camera", description="Where persons are detected: by the camera (its object_detection stream) or on this "
                              "host with the camera's model (needs ONNX Runtime and the model file; color, and depth "
                              "aligned to it for distances, must stream)")
    host_device: Literal["cpu", "gpu"] = Field("cpu", description="Host device for detection on the host")
    skeleton: bool = Field(False, description="Find each person's skeleton on this host and send it as "
                           "person_skeletons events (needs the pose model; color must stream)")
    skeleton_device: Literal["npu", "gpu", "cpu"] = Field("npu", description="Host device for skeletons")
    hands: bool = Field(False, description="Find hands near the camera and their gestures on this host and send them as "
                        "hands events (needs the hand gesture model; color must stream)")
    hands_device: Literal["npu", "gpu", "cpu"] = Field("npu", description="Host device for hands")
    hands_max_distance_m: float = Field(1.5, gt=0, le=10, description="Hands farther than this are ignored")


class HostModelStatus(BaseModel):
    available: bool
    devices: List[str] = Field(description="Host devices it can run on")
    reason: Optional[str] = Field(None, description="Why it is unavailable")


class TrackInfo(BaseModel):
    track_id: int
    name: Optional[str] = None
    present: bool
    seconds_since_seen: float


class TrackName(BaseModel):
    name: Optional[str] = Field(None, max_length=64, description="Name for the person; null or empty removes it")
