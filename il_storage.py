"""Raw episode storage and non-blocking video writer for hand-guided IL."""
from __future__ import annotations

import hashlib
import json
import queue
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ALL_JOINTS = ARM_JOINTS + ("gripper",)
JOINT_UNITS = {j: ("percent" if j == "gripper" else "deg") for j in ALL_JOINTS}


def calibration_hash(cal_path: Path) -> str | None:
    if not cal_path.exists():
        return None
    return hashlib.sha256(cal_path.read_bytes()).hexdigest()[:16]


def next_episode_id(raw_root: Path) -> str:
    raw_root.mkdir(parents=True, exist_ok=True)
    existing = []
    for p in raw_root.iterdir():
        if p.is_dir() and p.name.startswith("ep_"):
            try:
                existing.append(int(p.name.split("_", 1)[1]))
            except ValueError:
                pass
    idx = (max(existing) + 1) if existing else 0
    return f"ep_{idx:04d}"


class AsyncVideoWriter:
    """Background-thread mp4 writer so encoding never blocks acquisition."""

    def __init__(self, path: Path, fps: float, width: int, height: int):
        self.path = path
        self._q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=120)
        self.dropped = 0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            frame = self._q.get()
            if frame is None:
                break
            self._writer.write(frame)
        self._writer.release()

    def write(self, frame: np.ndarray) -> None:
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10.0)


def save_metadata(ep_dir: Path, meta: dict[str, Any]) -> None:
    (ep_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_episode(ep_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta = json.loads((ep_dir / "metadata.json").read_text())
    samples = []
    samples_path = ep_dir / "samples.jsonl"
    if samples_path.exists():
        for line in samples_path.read_text().splitlines():
            if line.strip():
                samples.append(json.loads(line))
    return meta, samples
