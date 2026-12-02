"""Run the trained ACT policy on the SO-101 follower.

DRY RUN BY DEFAULT: connects camera + arm, predicts actions, prints them, sends NOTHING.
--go actually moves the arm. Keep a hand on the power switch.

  python run_act.py                 # dry run, watch predicted targets follow the object
  python run_act.py --go            # live, 20 s, re-plan every 20 steps, 8 deg/step cap
Ctrl+C stops: arm holds its current position (torque stays on, like IL.py).
"""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, default=ROOT/'il_data/trained_models/020000/pretrained_model')
    ap.add_argument('--port', default='/dev/tty.usbmodem5C821074031')
    ap.add_argument('--robot-id', default='my_awesome_follower_arm')
    ap.add_argument('--camera', type=int, default=0, help='same OpenCV index as IL.py recording (0)')
    ap.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    ap.add_argument('--fps', type=float, default=20.0)
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--n-action-steps', type=int, default=20, help='actions executed per predicted chunk (max 100)')
    ap.add_argument('--max-step-deg', type=float, default=8.0, help='max change per joint per tick')
    ap.add_argument('--latch-grip', action='store_true',
                    help='after the gripper has opened (>40), once the policy commands close (<30) for 3 ticks in a row, keep the gripper closed for the rest of the run')
    ap.add_argument('--grip-close', type=float, default=20.0, help='gripper value held while latched (demos close on the object at ~24)')
    ap.add_argument('--no-video', action='store_true', help='skip saving the wrist-cam video')
    ap.add_argument('--go', action='store_true', help='actually send actions to the arm')
    args = ap.parse_args()

    import cv2
    import numpy as np
    import torch
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from IL import connect_robot, read_joints
    from toss_motion import JOINTS, limits_from_calibration

    # --- policy (same loading as check_act_offline.py) ---
    cfg = ACTConfig.from_pretrained(args.checkpoint)
    cfg.device = args.device
    cfg.pretrained_backbone_weights = None
    if not 1 <= args.n_action_steps <= cfg.chunk_size:
        ap.error(f'--n-action-steps must be 1..{cfg.chunk_size}')
    cfg.n_action_steps = args.n_action_steps
    cfg.temporal_ensemble_coeff = None
    policy = ACTPolicy.from_pretrained(args.checkpoint, config=cfg, local_files_only=True).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=args.checkpoint,
        preprocessor_overrides={'device_processor': {'device': args.device}},
        postprocessor_overrides={'device_processor': {'device': 'cpu'}})
    want_shape = tuple(cfg.input_features['observation.images.wrist'].shape)  # (3, H, W)

    cal = json.loads((ROOT/f'calibration/{args.robot_id}.json').read_text())
    limits = limits_from_calibration(cal, 2.0)
    limits['gripper'] = (0.0, 100.0)
    lo = np.array([limits[j][0] for j in JOINTS]); hi = np.array([limits[j][1] for j in JOINTS])

    # --- camera: opened exactly like IL.py (no resolution override) ---
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f'Could not open camera {args.camera}')
    ok, frame = cap.read()
    if not ok or frame.shape[:2] != want_shape[1:]:
        cap.release()
        raise SystemExit(f'Camera {args.camera} gives {None if not ok else frame.shape[:2]}, policy expects {want_shape[1:]}. Wrong camera index?')

    print(f'Connecting to SO-101 on {args.port} ...')
    robot = connect_robot(args.port, args.robot_id, ROOT/'calibration')
    log_dir = ROOT/'il_data/act_runs'; log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir/f"{time.strftime('%Y%m%d_%H%M%S')}{'_go' if args.go else '_dry'}.jsonl"
    print(('LIVE: ARM WILL MOVE.' if args.go else 'DRY RUN: nothing is sent to the arm.')
          + f' {args.seconds:.0f}s, re-plan every {args.n_action_steps} steps, cap {args.max_step_deg} deg/step. Log: {log_path}')
    if args.go:
        input('Hand on the power switch, object placed. Press Enter to start (Ctrl+C to abort) ')

    video = None
    if not args.no_video:
        vid_path = log_path.with_suffix('.mp4')
        video = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (960, 540))
        print(f'Recording wrist cam to {vid_path}')
    policy.reset()
    period = 1.0 / args.fps
    t0 = time.perf_counter(); tick = 0
    close_ticks = 0; latched = False; opened = False
    try:
        with open(log_path, 'w') as log:
            while time.perf_counter() - t0 < args.seconds:
                t_tick = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('camera read failed')
                joints = read_joints(robot)
                state = np.array([joints[j] for j in JOINTS], dtype=np.float32)
                img = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
                obs = {'observation.state': torch.from_numpy(state), 'observation.images.wrist': img}
                t_inf = time.perf_counter()
                with torch.inference_mode():
                    action = post(policy.select_action(pre(obs))).detach().cpu().numpy().reshape(-1)
                inf_ms = (time.perf_counter() - t_inf) * 1000
                if action.shape != (len(JOINTS),) or not np.isfinite(action).all():
                    raise RuntimeError(f'bad action {action}')
                opened = opened or state[5] > 40.0  # demos start closed, open to ~44, then close on the object
                if args.latch_grip and opened and not latched:
                    close_ticks = close_ticks + 1 if action[5] < 30.0 else 0
                    if close_ticks >= 3:
                        latched = True
                        print(f'{tick:4d} GRIP LATCHED closed at {args.grip_close}')
                if latched:
                    action = action.copy(); action[5] = args.grip_close
                safe = np.clip(action, lo, hi)
                safe = np.clip(safe, state - args.max_step_deg, state + args.max_step_deg)
                if video is not None:
                    v = cv2.resize(frame, (960, 540))
                    lines = [f't {tick} ({time.perf_counter()-t0:5.1f}s)  inf {inf_ms:5.0f}ms' + ('  LATCHED' if latched else ''),
                             f'grip state {state[5]:5.1f}  cmd {safe[5]:5.1f}  raw {action[5]:5.1f}',
                             'state ' + ' '.join(f'{x:6.1f}' for x in state[:5]),
                             'cmd   ' + ' '.join(f'{x:6.1f}' for x in safe[:5])]
                    for i, txt in enumerate(lines):
                        cv2.putText(v, txt, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                        cv2.putText(v, txt, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    video.write(v)
                if args.go:
                    robot.send_action({f'{j}.pos': float(v) for j, v in zip(JOINTS, safe)})
                log.write(json.dumps(dict(tick=tick, state=state.tolist(), raw=action.tolist(), sent=safe.tolist() if args.go else None, inf_ms=round(inf_ms, 1))) + '\n')
                if tick % 5 == 0:
                    print(f'{tick:4d} inf {inf_ms:6.1f}ms  state ' + ' '.join(f'{v:7.1f}' for v in state)
                          + '  ->  ' + ' '.join(f'{v:7.1f}' for v in safe))
                tick += 1
                time.sleep(max(0.0, period - (time.perf_counter() - t_tick)))
    except KeyboardInterrupt:
        print('\nStopped by user.')
    finally:
        try:
            if args.go:  # hold where it is
                hold = read_joints(robot)
                robot.send_action({f'{j}.pos': hold[j] for j in JOINTS})
        finally:
            robot.bus.disconnect(disable_torque=False)
            cap.release()
            if video is not None:
                video.release()
            print(f'Done. {tick} ticks. Arm holding position, torque on. Log: {log_path}')


if __name__ == '__main__':
    main()
