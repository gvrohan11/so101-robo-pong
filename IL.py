"""Hand-guided imitation-learning demonstration collector for SO-101.

Workflow:
  python IL.py
  1. Connects to camera and SO-101 follower (saved calibration).
  2. Shows one camera preview window.
  3. Confirms arm is physically supported, then disables torque on the 5 arm
     joints while keeping the gripper powered for keyboard open/close control.
  4. Press 'r' in the preview window to start recording.
  5. Guide the arm: approach -> grasp ('c' to close, 'o' to open) -> lift.
  6. Press 's' (success), 'f' (failure), or 'd' (discard) when done.
  7. Saves raw episode to il_data/raw/ep_XXXX/ and exits safely.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np

from grab_test import GREEN_HI, GREEN_LO, detect_green
from il_storage import (
    ALL_JOINTS,
    ARM_JOINTS,
    JOINT_UNITS,
    AsyncVideoWriter,
    calibration_hash,
    next_episode_id,
    save_metadata,
)

HERE = Path(__file__).resolve().parent


def find_port() -> str | None:
    ports = sorted(glob.glob("/dev/tty.usbmodem*") + glob.glob("/dev/ttyACM*"))
    return ports[0] if len(ports) == 1 else None


def connect_robot(port: str, robot_id: str, cal_dir: Path):
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig

    cfg = SO101FollowerConfig(port=port, id=robot_id, calibration_dir=cal_dir)
    robot = SO101Follower(cfg)
    robot.connect(calibrate=False)
    return robot


def read_joints(robot) -> dict[str, float]:
    obs = robot.get_observation()
    return {j: float(obs[f"{j}.pos"]) for j in ALL_JOINTS}


def detect_object_start(frame: np.ndarray, t_ns: int) -> dict:
    """Run green-object detector on initial frame; return pixel metadata."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, GREEN_LO, GREEN_HI)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    det = detect_green(frame)
    if det is None or not contours:
        return {
            "detected": False,
            "coord_frame": "pixels",
            "center_px": None,
            "bbox_xywh_px": None,
            "area_px2": None,
            "timestamp_ns": t_ns,
        }
    u, v, area = det
    c = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(c)
    return {
        "detected": True,
        "coord_frame": "pixels",
        "center_px": [int(u), int(v)],
        "bbox_xywh_px": [int(x), int(y), int(bw), int(bh)],
        "area_px2": float(area),
        "timestamp_ns": t_ns,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Hand-guided IL demonstration collector")
    ap.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    ap.add_argument("--fps", type=float, default=20.0, help="Target sampling rate (Hz)")
    ap.add_argument("--port", default=None, help="Follower serial port")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    ap.add_argument("--calibration-dir", type=Path, default=HERE / "calibration")
    ap.add_argument("--data-dir", type=Path, default=HERE / "il_data" / "raw")
    ap.add_argument("--task", default="pick_up_green_object")
    ap.add_argument("--open-pct", type=float, default=45.0)
    ap.add_argument("--close-pct", type=float, default=1.0)
    args = ap.parse_args()

    port = args.port or find_port()
    if not port:
        raise SystemExit("No SO-101 serial port found; pass --port")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    cal_file = args.calibration_dir / f"{args.robot_id}.json"
    print(f"Connecting to SO-101 on {port} (id={args.robot_id})...")
    robot = connect_robot(port, args.robot_id, args.calibration_dir)

    torque_arm = True
    torque_gripper = True
    writer: AsyncVideoWriter | None = None
    ep_dir: Path | None = None
    status = "interrupted"
    samples_count = 0
    sync_errors_ms: list[float] = []
    sample_times_s: list[float] = []
    t_start_ns = 0

    try:
        # 1. Confirm physical support before disabling arm torque
        print("\n=== SAFE HAND-GUIDANCE SETUP ===")
        print("The 5 arm joints will be powered OFF so you can guide the arm by hand.")
        print("The gripper will STAY POWERED so you can open ('o') and close ('c') it.")
        input("Support the arm with your hand, then press ENTER to disable arm torque...")

        robot.bus.disable_torque(motors=list(ARM_JOINTS))
        torque_arm = False
        print("Arm torque OFF (hand-guided). Gripper torque ON.")
        print("\nPreview open. Position the arm at the start pose.")
        print("Keys: [r] start recording | [o] open gripper | [c] close gripper | [q] quit")

        gripper_cmd: float | None = None
        last_frame: np.ndarray | None = None
        last_frame_ns = 0

        # 2. Wait for 'r' to start recording
        while True:
            ret, frame = cap.read()
            if ret:
                last_frame = frame
                last_frame_ns = time.time_ns()
                vis = frame.copy()
                cv2.putText(vis, "READY: Press 'r' to record | 'o'/'c' gripper | 'q' quit",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                cv2.imshow("SO-101 IL Collector", vis)

            key = cv2.waitKey(15) & 0xFF
            if key == ord("q"):
                print("Exited before recording.")
                return
            elif key == ord("o"):
                gripper_cmd = float(np.clip(args.open_pct, 0.0, 100.0))
                robot.send_action({"gripper.pos": gripper_cmd})
            elif key == ord("c"):
                gripper_cmd = float(np.clip(args.close_pct, 0.0, 100.0))
                robot.send_action({"gripper.pos": gripper_cmd})
            elif key == ord("r") and last_frame is not None:
                break

        # 3. Initialize episode directory and save initial detection
        ep_id = next_episode_id(args.data_dir)
        ep_dir = args.data_dir / ep_id
        ep_dir.mkdir(parents=True, exist_ok=False)

        cv2.imwrite(str(ep_dir / "init_frame.jpg"), last_frame)
        obj_start = detect_object_start(last_frame, last_frame_ns)

        h0, w0 = last_frame.shape[:2]
        writer = AsyncVideoWriter(ep_dir / "frames.mp4", args.fps, w0, h0)
        samples_f = (ep_dir / "samples.jsonl").open("w", encoding="utf-8")

        meta_base = {
            "episode_id": ep_id,
            "task": args.task,
            "status": "interrupted",
            "hand_occlusion": False,
            "fps_target": args.fps,
            "joint_order": list(ALL_JOINTS),
            "joint_units": JOINT_UNITS,
            "calibration_id": args.robot_id,
            "calibration_sha256": calibration_hash(cal_file),
            "camera_index": args.camera,
            "camera_shape": [h0, w0, 3],
            "object_start": obj_start,
        }
        save_metadata(ep_dir, meta_base)

        print(f"\nRecording {ep_id} — guide the arm to grasp and lift the object.")
        print("Press [s] success, [f] failure, or [d] discard when done.")

        period_s = 1.0 / args.fps
        t_start_ns = time.time_ns()
        frame_idx = 0

        # 4. Continuous recording loop
        while True:
            t_loop = time.perf_counter()
            ret, frame = cap.read()
            t_frame_ns = time.time_ns()
            if not ret:
                continue

            joints = read_joints(robot)
            t_joint_ns = time.time_ns()

            # Save unchanged raw frame asynchronously
            writer.write(frame)

            t_rel_s = (t_joint_ns - t_start_ns) / 1e9
            sync_err_ms = abs(t_joint_ns - t_frame_ns) / 1e6
            sync_errors_ms.append(sync_err_ms)
            sample_times_s.append(t_rel_s)

            rec = {
                "t_ns": t_joint_ns,
                "t_rel_s": round(t_rel_s, 6),
                "frame_idx": frame_idx,
                "frame_t_ns": t_frame_ns,
                "joints": joints,
                "gripper_cmd": gripper_cmd,
                "torque_arm": torque_arm,
                "torque_gripper": torque_gripper,
            }
            samples_f.write(json.dumps(rec) + "\n")
            samples_f.flush()
            frame_idx += 1
            samples_count += 1

            vis = frame.copy()
            cv2.putText(vis, f"REC {ep_id} t={t_rel_s:.1f}s | [s]win [f]fail [d]discard | [o/c] grip",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2)
            cv2.imshow("SO-101 IL Collector", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                status = "success"
                break
            elif key == ord("f"):
                status = "failure"
                break
            elif key in (ord("d"), ord("q")):
                status = "discard"
                break
            elif key == ord("o"):
                gripper_cmd = float(np.clip(args.open_pct, 0.0, 100.0))
                robot.send_action({"gripper.pos": gripper_cmd})
            elif key == ord("c"):
                gripper_cmd = float(np.clip(args.close_pct, 0.0, 100.0))
                robot.send_action({"gripper.pos": gripper_cmd})
            elif key == ord("["):
                cur_g = gripper_cmd if gripper_cmd is not None else joints["gripper"]
                gripper_cmd = float(np.clip(cur_g - 5.0, 0.0, 100.0))
                robot.send_action({"gripper.pos": gripper_cmd})
            elif key == ord("]"):
                cur_g = gripper_cmd if gripper_cmd is not None else joints["gripper"]
                gripper_cmd = float(np.clip(cur_g + 5.0, 0.0, 100.0))
                robot.send_action({"gripper.pos": gripper_cmd})

            elapsed = time.perf_counter() - t_loop
            if elapsed < period_s:
                time.sleep(period_s - elapsed)

        samples_f.close()
        writer.close()
        writer = None

        duration_s = sample_times_s[-1] if sample_times_s else 0.0
        gaps = np.diff(sample_times_s) if len(sample_times_s) > 1 else np.array([0.0])
        occ_ans = input("Did your hand substantially obscure the object/grasp? [y/N]: ").strip().lower()
        hand_occlusion = occ_ans in ("y", "yes")

        meta_base.update({
            "status": status,
            "hand_occlusion": hand_occlusion,
            "duration_s": round(float(duration_s), 3),
            "num_samples": samples_count,
            "fps_actual": round(samples_count / duration_s, 2) if duration_s > 0 else 0.0,
            "dropped_frames": writer.dropped if writer else 0,
            "max_gap_s": round(float(gaps.max()), 4),
            "mean_sync_error_ms": round(float(np.mean(sync_errors_ms)), 2) if sync_errors_ms else 0.0,
        })
        save_metadata(ep_dir, meta_base)
        print(f"Saved {ep_id} (status={status}, samples={samples_count}, duration={duration_s:.2f}s).")

    finally:
        if writer is not None:
            writer.close()
        cap.release()
        cv2.destroyAllWindows()
        # Disconnect without re-enabling arm torque or dropping the gripper
        robot.bus.disconnect(disable_torque=False)
        print("Disconnected safely (arm torque remains OFF; gripper state preserved).")


if __name__ == "__main__":
    main()
