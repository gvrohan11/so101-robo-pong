"""Offline tests for hand-guided IL storage and ACT conversion."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from il_convert import convert_all, derive_episode_actions
from il_storage import ALL_JOINTS, next_episode_id, save_metadata


def _make_samples(n: int = 20, dt: float = 0.05, gap_at: int | None = None) -> list[dict]:
    out = []
    t = 0.0
    for i in range(n):
        if gap_at is not None and i == gap_at:
            t += 0.5  # inject a 0.5s gap
        joints = {j: float(i) for j in ALL_JOINTS}
        out.append({
            "t_ns": int(t * 1e9),
            "t_rel_s": t,
            "frame_idx": i,
            "frame_t_ns": int(t * 1e9),
            "joints": joints,
            "gripper_cmd": 1.0,
            "torque_arm": False,
            "torque_gripper": True,
        })
        t += dt
    return out


class TestILPipeline(unittest.TestCase):
    def test_append_resume_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(next_episode_id(root), "ep_0000")
            (root / "ep_0000").mkdir()
            (root / "ep_0002").mkdir()
            self.assertEqual(next_episode_id(root), "ep_0003")

    def test_derive_actions_offset_and_boundary(self):
        samples = _make_samples(n=10, dt=0.05)
        res = derive_episode_actions(samples, fps=20.0, offset_s=0.05, max_gap_s=0.25)
        obs = res["observation_state"]
        act = res["action"]
        self.assertEqual(len(obs), len(act))
        # At t=0, action should be state at t=0.05 (value 1.0)
        self.assertAlmostEqual(obs[0][0], 0.0, places=4)
        self.assertAlmostEqual(act[0][0], 1.0, places=4)
        # At final step, action must clamp to final sample (9.0), never cross-episode
        self.assertAlmostEqual(act[-1][0], 9.0, places=4)

    def test_gap_handling(self):
        samples = _make_samples(n=10, dt=0.05, gap_at=5)
        with self.assertRaisesRegex(ValueError, "Recording gap"):
            derive_episode_actions(samples, fps=20.0, offset_s=0.05, max_gap_s=0.25)

    def test_nearest_camera_frame_not_next_joint_sample(self):
        samples = _make_samples(n=4, dt=0.1)
        res = derive_episode_actions(samples, fps=25)
        self.assertEqual(res['frame_indices'][:3], [0, 0, 1])
        for s in samples:
            s['frame_t_ns'] -= 40_000_000
        res = derive_episode_actions(samples, fps=25)
        self.assertEqual(res['frame_indices'][:3], [0, 1, 1])

    def test_bad_timestamps_refused(self):
        samples = _make_samples()
        samples[1]['t_rel_s'] = samples[0]['t_rel_s']
        with self.assertRaisesRegex(ValueError, 'strictly increasing'):
            derive_episode_actions(samples)

    def test_filtering_interrupted_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            derived = Path(tmp) / "derived"
            for ep_id, status in [("ep_0000", "success"), ("ep_0001", "failure"), ("ep_0002", "interrupted")]:
                ep_dir = raw / ep_id
                ep_dir.mkdir(parents=True)
                save_metadata(ep_dir, {"episode_id": ep_id, "status": status, "camera_shape": [480, 640, 3]})
                (ep_dir / "samples.jsonl").write_text(
                    "\n".join(json.dumps(s) for s in _make_samples(5)) + "\n"
                )
            res_ok = convert_all(raw, derived, include_failures=False)
            self.assertEqual([m["episode_id"] for m, _ in res_ok], ["ep_0000"])
            res_all = convert_all(raw, derived, include_failures=True)
            self.assertEqual([m["episode_id"] for m, _ in res_all], ["ep_0000", "ep_0001"])


if __name__ == "__main__":
    unittest.main()
