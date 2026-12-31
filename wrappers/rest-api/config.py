# License: Apache 2.0. See LICENSE file in root directory.
# Copyright(c) 2026 RealSense, Inc. All Rights Reserved.

from pathlib import Path
from typing import Optional

class Settings():
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "RealSense REST API"

    # Security
    SECRET_KEY: str = "your-secret-key-here"  # Change in production
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # CORS
    CORS_ORIGINS: list = ["*"]

    # WebRTC
    STUN_SERVER: Optional[str] = None
    TURN_SERVER: Optional[str] = None
    TURN_USERNAME: Optional[str] = None
    TURN_PASSWORD: Optional[str] = None

    # Named persons of the person tracker sample, kept across server restarts
    PERSON_IDENTITIES_FILE: Path = Path.home() / ".realsense" / "person-tracker-identities.json"
    # The camera's person detection model, for detecting on the host instead (optional)
    PERSON_DETECTOR_MODEL: Path = (Path.home() / ".realsense" / "models"
                                   / "damo-epoch233-mean_ap0.668_inp_416_batch_1_bench.onnx")
    # RTMPose, for persons' skeletons (optional)
    PERSON_POSE_MODEL: Path = Path.home() / ".realsense" / "models" / "rtmpose-s_body7_256x192.onnx"
    # Google's MediaPipe gesture recognizer, for hands and their gestures (optional)
    HAND_GESTURE_MODEL: Path = Path.home() / ".realsense" / "models" / "gesture_recognizer.task"

settings = Settings()