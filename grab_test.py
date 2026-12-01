"""Prototype 4-step eye-in-hand grab pipeline for SO-101.

Dry-run by default (camera + detection + planned joint deltas, no arm motion).
Pass --go to actually move the arm.

Usage:
  python grab_test.py                  # dry-run: verify green object detection
  python grab_test.py --go             # align XY -> open -> descend -> close -> lift
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import cv2
import numpy as np

from so101_fk import fk_gripper, ik_step, pixel_to_plane

HERE = Path(__file__).resolve().parent

# Green object HSV range (S>=120 avoids picking up pale/tinted table surfaces)
GREEN_LO = np.array([35, 120, 70])
GREEN_HI = np.array([85, 255, 255])

# Proportional gains for eye-in-hand visual servoing (deg per pixel)
KP_PAN = 0.03       # shoulder_pan per horizontal pixel error
KP_REACH = 0.02     # shoulder_lift / elbow_flex per vertical pixel error
MAX_STEP_DEG = 1.5  # max joint change per servo iteration
ALIGN_TOL_PX = 18   # stop aligning when within this radius of target pixel
MAX_HOVER_AREA = 26000  # stop approaching if object area (px^2) reaches this hover size
HOVER_Z_M = 0.12        # stop approaching when gripper tip reaches 12 cm above table


def find_port() -> str | None:
    ports = sorted(glob.glob("/dev/tty.usbmodem*") + glob.glob("/dev/ttyACM*"))
    return ports[0] if len(ports) == 1 else None


def detect_green(bgr: np.ndarray) -> tuple[int, int, float] | None:
    """Return (u, v, area) of the largest green blob, or None."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, GREEN_LO, GREEN_HI)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 150:
        return None
    m = cv2.moments(c)
    if m["m00"] == 0:
        return None
    u = int(m["m10"] / m["m00"])
    v = int(m["m01"] / m["m00"])
    return u, v, area


def connect_robot(port: str, robot_id: str, cal_dir: Path):
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig

    cfg = SO101FollowerConfig(
        port=port,
        id=robot_id,
        calibration_dir=cal_dir,
    )
    robot = SO101Follower(cfg)
    robot.connect(calibrate=False)
    return robot


def read_pos(robot) -> dict[str, float]:
    obs = robot.get_observation()
    return {k.removesuffix(".pos"): float(v) for k, v in obs.items() if k.endswith(".pos")}


def send_pos(robot, pos: dict[str, float]) -> None:
    robot.send_action({f"{k}.pos": v for k, v in pos.items()})


def pause_with_ui(cap, seconds: float, label: str, writer=None) -> bool:
    """Pause while keeping the camera window responsive. Returns False if user pressed 'q'."""
    print(f"Pausing {seconds:.1f}s ({label})...")
    end = time.time() + seconds
    while time.time() < end:
        ret, frame = cap.read()
        if ret:
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.imshow("SO-101 Grab", frame)
            if writer is not None:
                writer.write(frame)
        if (cv2.waitKey(30) & 0xFF) == ord("q"):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="4-step eye-in-hand grab prototype")
    ap.add_argument("--go", action="store_true", help="Actually move the SO-101 arm")
    ap.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    ap.add_argument("--port", default=None, help="Follower serial port")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    ap.add_argument("--calibration-dir", type=Path, default=HERE / "calibration")
    ap.add_argument("--u-grasp", type=int, default=None, help="Target grasp X pixel (default: center)")
    ap.add_argument("--v-grasp", type=int, default=None, help="Target grasp Y pixel (default: center)")
    ap.add_argument("--descend-cm", type=float, default=7.0, help="Straight-down IK descent in cm")
    ap.add_argument("--open-pct", type=float, default=45.0, help="Gripper open percent")
    ap.add_argument("--close-pct", type=float, default=1.0, help="Gripper closed percent")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    ret0, frame0 = cap.read()
    writer = None
    if ret0:
        h0, w0 = frame0.shape[:2]
        out_path = HERE / "grab_test_last.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, 15.0, (w0, h0))
        print(f"Recording video to {out_path}")

    robot = None
    if args.go:
        port = args.port or find_port()
        if not port:
            cap.release()
            raise SystemExit("No SO-101 serial port found; pass --port")
        print(f"Connecting to SO-101 on {port} (id={args.robot_id})...")
        robot = connect_robot(port, args.robot_id, args.calibration_dir)
        print("Connected. Keep someone at the power disconnect.")

    try:
        target_pos = read_pos(robot) if (args.go and robot is not None) else None

        # Step 1: Find the green figure
        print("Step 1: Finding green figure (press 'q' to abort)...")
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            det = detect_green(frame)
            vis = frame.copy()
            if det is not None:
                u, v, area = det
                cv2.circle(vis, (u, v), 10, (0, 255, 0), 2)
                cv2.putText(vis, f"Found green figure (area={int(area)})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("SO-101 Grab", vis)
                if writer is not None:
                    writer.write(vis)
                cv2.waitKey(1)
                print(f"Found green figure at ({u}, {v}), area={int(area)}.")
                break
            cv2.putText(vis, "Searching for green figure...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("SO-101 Grab", vis)
            if writer is not None:
                writer.write(vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                print("Aborted by user.")
                return

        # Step 2: Pause 1.5s
        if not pause_with_ui(cap, 1.5, "Step 2: Found - pausing", writer):
            return

        # Step 3: Go towards it until safe hover distance
        print("Step 3: Moving toward green figure...")
        aligned = False
        while not aligned:
            ret, frame = cap.read()
            if not ret:
                continue
            h, w = frame.shape[:2]
            u_tgt = args.u_grasp if args.u_grasp is not None else w // 2
            v_tgt = args.v_grasp if args.v_grasp is not None else int(h * 0.65)

            det = detect_green(frame)
            vis = frame.copy()
            cv2.drawMarker(vis, (u_tgt, v_tgt), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)

            if det is not None:
                u, v, area = det
                err_u = u - u_tgt
                err_v = v - v_tgt
                dist = float(np.hypot(err_u, err_v))
                cv2.circle(vis, (u, v), 10, (0, 255, 0), 2)
                cv2.line(vis, (u_tgt, v_tgt), (u, v), (0, 255, 255), 2)

                d_pan = float(np.clip(KP_PAN * err_u, -MAX_STEP_DEG, MAX_STEP_DEG))
                d_reach = float(np.clip(-KP_REACH * err_v, -MAX_STEP_DEG, MAX_STEP_DEG))

                fk_str = ""
                at_hover_z = False
                if target_pos is not None:
                    cam_pos, cam_rot = fk_gripper(target_pos)
                    proj = pixel_to_plane(u, v, w, h, cam_pos, cam_rot, z_plane=0.02)
                    d_str = f"{proj[1]*100:.1f}cm" if proj is not None else "?"
                    fk_str = f" z={cam_pos[2]*100:.1f}cm d={d_str}"
                    at_hover_z = cam_pos[2] <= HOVER_Z_M

                status = f"err=({err_u:+d},{err_v:+d})px area={int(area)}{fk_str}"
                cv2.putText(vis, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)

                if dist <= ALIGN_TOL_PX or area >= MAX_HOVER_AREA:
                    print(f"Hover reached (dist={dist:.1f}px, area={int(area)}{fk_str}).")
                    aligned = True
                elif args.go and robot is not None and target_pos is not None:
                    target_pos["shoulder_pan"] += d_pan
                    target_pos["shoulder_lift"] += d_reach
                    target_pos["elbow_flex"] -= d_reach * 0.5
                    send_pos(robot, target_pos)
                    time.sleep(0.05)
            else:
                cv2.putText(vis, "No green object detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("SO-101 Grab", vis)
            if writer is not None:
                writer.write(vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Aborted by user.")
                return
            if not args.go and aligned:
                print("[DRY-RUN] Would now: open gripper -> descend -> close -> lift.")
                break

        if args.go and robot is not None and aligned and target_pos is not None:
            # Step 4: Pause at safe distance
            if not pause_with_ui(cap, 1.5, "Step 4: Safe distance - pausing", writer):
                return

            # Step 5: Open gripper
            print("Step 5: Opening gripper...")
            target_pos["gripper"] = args.open_pct
            send_pos(robot, target_pos)

            # Step 6: Pause 1.5s
            if not pause_with_ui(cap, 1.5, "Step 6: Gripper open - pausing", writer):
                return

            # Step 7: Closed-loop straight-down IK descent (keeps shoulder_pan centered)
            descend_m = args.descend_cm / 100.0
            print(f"Step 7: Closed-loop IK descent ({args.descend_cm:.1f} cm)...")
            cur_xyz, _ = fk_gripper(target_pos)
            goal_xyz = cur_xyz.copy()
            steps = 14
            for i in range(steps):
                goal_xyz[2] = cur_xyz[2] - descend_m * ((i + 1) / steps)
                target_pos = ik_step(goal_xyz, target_pos, max_deg=3.0)

                ret, frame = cap.read()
                if ret:
                    h, w = frame.shape[:2]
                    u_tgt = args.u_grasp if args.u_grasp is not None else w // 2
                    det = detect_green(frame)
                    vis = frame.copy()
                    if det is not None:
                        u, v, _ = det
                        err_u = u - u_tgt
                        d_pan = float(np.clip(KP_PAN * err_u, -1.0, 1.0))
                        target_pos["shoulder_pan"] += d_pan
                        cv2.circle(vis, (u, v), 8, (0, 255, 0), 2)
                    cv2.putText(vis, f"Step 7: IK descend {i+1}/{steps}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.imshow("SO-101 Grab", vis)
                    if writer is not None:
                        writer.write(vis)
                    cv2.waitKey(1)

                send_pos(robot, target_pos)
                time.sleep(0.06)

            # Step 8: Pause 1.5s
            if not pause_with_ui(cap, 1.5, "Step 8: Ready to grip - pausing", writer):
                return

            # Step 9: Grip figurine (close)
            print("Step 9: Closing gripper...")
            target_pos["gripper"] = args.close_pct
            send_pos(robot, target_pos)

            # Step 10: Pause 1.5s
            if not pause_with_ui(cap, 1.5, "Step 10: Gripped - pausing", writer):
                return

            # Step 11: Lift straight up with IK
            print("Step 11: Lifting...")
            lift_steps = 18
            lift_xyz, _ = fk_gripper(target_pos)
            lift_goal = lift_xyz.copy()
            for i in range(lift_steps):
                lift_goal[2] = lift_xyz[2] + (descend_m * 1.3) * ((i + 1) / lift_steps)
                target_pos = ik_step(lift_goal, target_pos, max_deg=3.0)
                send_pos(robot, target_pos)
                time.sleep(0.06)

            pause_with_ui(cap, 2.0, "Step 11: Holding lifted", writer)
            print("Grab sequence complete.")
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
        if robot is not None:
            robot.disconnect()


if __name__ == "__main__":
    main()
