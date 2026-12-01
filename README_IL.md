# Hand-Guided Imitation Learning (SO-101)

Collects hand-guided demonstrations for picking up the green object without a leader arm, preserving raw timestamped data and converting it into ACT training format.

## 1. Safe Hand-Guidance Procedure
1. **Support the arm** before running `IL.py` (or before pressing `ENTER` at the torque prompt).
2. `IL.py` disables torque **only on the 5 arm joints** (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`) so you can guide the arm freely.
3. The **gripper stays powered** so it holds the object and responds to keyboard commands.
4. On exit, `IL.py` disconnects with `disable_torque=False`—it never re-enables arm torque with stale goal positions or drops the gripper.

## 2. Collecting Demonstrations
```bash
/Users/rohan/miniforge3/envs/lerobot/bin/python IL.py
```
Keys in the preview window:
- `r` — start recording (captures `init_frame.jpg` and green-object pixel bbox/center)
- `o` / `c` — open (`45%`) / close (`1%`) gripper
- `[` / `]` — nudge gripper `-5%` / `+5%`
- `s` — save as **success**
- `f` — save as **failure**
- `d` (or `q`) — **discard**

Episodes append automatically to `il_data/raw/ep_0000/`, `ep_0001/`, etc.

## 3. Pilot Validation & ACT Conversion
Collect 3–5 pilot episodes first, then inspect timing, sync error, and derived actions:
```bash
/Users/rohan/miniforge3/envs/lerobot/bin/python il_convert.py --inspect
```
To export to `LeRobotDataset` (requires `pip install 'lerobot[dataset]'` first):
```bash
/Users/rohan/miniforge3/envs/lerobot/bin/python il_convert.py --export-lerobot
```

## 4. Offline Tests
```bash
/Users/rohan/miniforge3/envs/lerobot/bin/python -m unittest test_il.py -v
```
