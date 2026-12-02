"""Reproducible conversion from raw hand-guided episodes to ACT training data.

Preserves raw data in il_data/raw/. Computes derived position-target actions
at (t + offset_s) on a fixed training timestep (1 / fps), never crossing
episode boundaries, and optionally exports to LeRobotDataset.

Usage:
  python il_convert.py --inspect
  python il_convert.py --fps 20 --offset-s 0.05
  python il_convert.py --export-lerobot --repo-id local/so101_green_grab
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from il_storage import ALL_JOINTS, load_episode

HERE = Path(__file__).resolve().parent


def derive_episode_actions(
    samples: list[dict[str, Any]],
    fps: float = 20.0,
    offset_s: float = 0.05,
    max_gap_s: float = 0.25,
) -> dict[str, Any]:
    """Resample one episode onto fixed dt=1/fps and derive action targets at t + offset_s.

    Note: Derived targets are future measured joint positions (not recorded motor commands).
    """
    if len(samples) < 2:
        raise ValueError("Episode must have at least 2 samples to derive actions.")
    if not all(np.isfinite(v) for v in (fps, offset_s, max_gap_s)) or fps <= 0 or offset_s <= 0 or max_gap_s <= 0:
        raise ValueError("fps, offset_s and max_gap_s must be finite and positive")

    t_raw = np.array([s["t_rel_s"] for s in samples], dtype=float)
    q_raw = np.array([[s["joints"][j] for j in ALL_JOINTS] for s in samples], dtype=float)
    f_raw = np.array([s["frame_idx"] for s in samples], dtype=int)
    if not np.isfinite(t_raw).all() or not np.isfinite(q_raw).all() or np.any(np.diff(t_raw) <= 0):
        raise ValueError("Samples require finite positions and strictly increasing timestamps")
    if np.any(np.diff(t_raw) > max_gap_s):
        raise ValueError("Recording gap exceeds max_gap_s; split or recollect this episode instead of compressing time")

    dt = 1.0 / fps
    t_grid = np.arange(t_raw[0], t_raw[-1] + 1e-9, dt)

    # Flag any grid points that fall inside a large recording gap
    gaps = np.diff(t_raw)
    bad_gaps = np.where(gaps > max_gap_s)[0]
    valid_mask = np.ones(len(t_grid), dtype=bool)
    for idx in bad_gaps:
        valid_mask &= ~((t_grid > t_raw[idx]) & (t_grid < t_raw[idx + 1]))

    t_valid = t_grid[valid_mask]
    obs_state = np.column_stack([np.interp(t_valid, t_raw, q_raw[:, j]) for j in range(len(ALL_JOINTS))])

    # Future target timestamps clamped to this episode's end (never cross-episode)
    t_target = np.minimum(t_valid + offset_s, t_raw[-1])
    act_target = np.column_stack([np.interp(t_target, t_raw, q_raw[:, j]) for j in range(len(ALL_JOINTS))])

    # Nearest raw frame index for each grid timestamp
    # Camera and joint reads happen at different times. Select the nearest
    # CAMERA timestamp, not always the next joint sample (which leaks future views).
    frame_times = np.array([
        s["t_rel_s"] + (s["frame_t_ns"] - s["t_ns"]) / 1e9
        if "frame_t_ns" in s and "t_ns" in s else s["t_rel_s"]
        for s in samples], dtype=float)
    if not np.isfinite(frame_times).all() or np.any(np.diff(frame_times) <= 0):
        raise ValueError("Camera timestamps must be finite and strictly increasing")
    right = np.clip(np.searchsorted(frame_times, t_valid), 0, len(samples)-1)
    left = np.maximum(right-1, 0)
    nearest_idx = np.where(abs(frame_times[left]-t_valid) <= abs(frame_times[right]-t_valid), left, right)
    frame_indices = f_raw[nearest_idx].tolist()

    return {
        "fps": fps,
        "offset_s": offset_s,
        "max_gap_s": max_gap_s,
        "action_note": "Derived future measured joint positions at t + offset_s (not motor commands).",
        "joint_order": list(ALL_JOINTS),
        "timestamps_s": t_valid.tolist(),
        "frame_indices": frame_indices,
        "observation_state": obs_state.tolist(),
        "action": act_target.tolist(),
        "dropped_gap_steps": int((~valid_mask).sum()),
    }


def convert_all(
    raw_root: Path,
    derived_root: Path,
    fps: float = 20.0,
    offset_s: float = 0.05,
    max_gap_s: float = 0.25,
    include_failures: bool = False,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    derived_root.mkdir(parents=True, exist_ok=True)
    results = []
    for ep_dir in sorted(raw_root.glob("ep_*")):
        if not ep_dir.is_dir() or not (ep_dir / "metadata.json").exists():
            continue
        meta, samples = load_episode(ep_dir)
        status = meta.get("status", "interrupted")
        if status in ("discard", "interrupted"):
            continue
        if status == "failure" and not include_failures:
            continue
        if len(samples) < 2:
            continue
        derived = derive_episode_actions(samples, fps=fps, offset_s=offset_s, max_gap_s=max_gap_s)
        out_path = derived_root / f"{meta['episode_id']}.json"
        out_path.write_text(json.dumps({"metadata": meta, "derived": derived}, indent=2) + "\n")
        results.append((meta, derived))
    return results


def export_lerobot_dataset(
    raw_root: Path,
    converted: list[tuple[dict[str, Any], dict[str, Any]]],
    repo_id: str,
    out_dir: Path,
    fps: float,
) -> None:
    try:
        import cv2
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise SystemExit(
            f"LeRobotDataset export requires 'lerobot[dataset]' ({exc}).\n"
            "Install with: pip install 'lerobot[dataset]'"
        ) from exc

    if not converted:
        raise SystemExit("No valid episodes to export.")

    h, w, c = converted[0][0]["camera_shape"]
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(ALL_JOINTS),), "names": list(ALL_JOINTS)},
        "action": {"dtype": "float32", "shape": (len(ALL_JOINTS),), "names": list(ALL_JOINTS)},
        "observation.images.wrist": {"dtype": "video", "shape": (h, w, c), "names": ["height", "width", "channels"]},
    }
    ds = LeRobotDataset.create(repo_id=repo_id, fps=int(fps), root=out_dir, features=features)

    for meta, derived in converted:
        ep_dir = raw_root / meta["episode_id"]
        cap = cv2.VideoCapture(str(ep_dir / "frames.mp4"))
        frames_cache: dict[int, np.ndarray] = {}
        idx = 0
        while True:
            ret, fr = cap.read()
            if not ret:
                break
            frames_cache[idx] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            idx += 1
        cap.release()

        for f_idx, obs_s, act_s in zip(
            derived["frame_indices"], derived["observation_state"], derived["action"]
        ):
            img = frames_cache.get(f_idx)
            if img is None:
                raise ValueError(f"Missing video frame {f_idx} in {ep_dir}; refusing misaligned export")
            ds.add_frame({
                "observation.state": np.array(obs_s, dtype=np.float32),
                "action": np.array(act_s, dtype=np.float32),
                "observation.images.wrist": img,
                "task": meta.get("task", "pick_up_green_object"),
            })
        ds.save_episode()
    print(f"Exported {len(converted)} episodes to LeRobotDataset at {out_dir}")


def inspect_episodes(converted: list[tuple[dict[str, Any], dict[str, Any]]]) -> None:
    if not converted:
        print("No converted episodes found.")
        return
    for meta, derived in converted:
        obs = np.array(derived["observation_state"])
        act = np.array(derived["action"])
        max_delta = np.max(np.abs(act - obs), axis=0)
        print(
            f"{meta['episode_id']}: status={meta['status']} occ={meta.get('hand_occlusion')} "
            f"dur={meta.get('duration_s')}s steps={len(obs)} "
            f"fps_actual={meta.get('fps_actual')} sync_err={meta.get('mean_sync_error_ms')}ms "
            f"max_action_delta={np.round(max_delta, 2).tolist()}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert raw IL episodes for ACT")
    ap.add_argument("--raw-dir", type=Path, default=HERE / "il_data" / "raw")
    ap.add_argument("--derived-dir", type=Path, default=HERE / "il_data" / "derived")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--offset-s", type=float, default=0.05)
    ap.add_argument("--max-gap-s", type=float, default=0.25)
    ap.add_argument("--include-failures", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--export-lerobot", action="store_true")
    ap.add_argument("--repo-id", default="local/so101_green_grab")
    ap.add_argument("--lerobot-dir", type=Path, default=HERE / "il_data" / "lerobot_dataset")
    args = ap.parse_args()

    converted = convert_all(
        args.raw_dir,
        args.derived_dir,
        fps=args.fps,
        offset_s=args.offset_s,
        max_gap_s=args.max_gap_s,
        include_failures=args.include_failures,
    )
    print(f"Converted {len(converted)} episode(s) -> {args.derived_dir}")
    if args.inspect:
        inspect_episodes(converted)
    if args.export_lerobot:
        export_lerobot_dataset(args.raw_dir, converted, args.repo_id, args.lerobot_dir, args.fps)


if __name__ == "__main__":
    main()
