"""Inspect recorded-data ACT predictions. Never imports or connects to hardware."""
import argparse
import json
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    ap.add_argument('--checkpoint', type=Path, default=root/'il_data/trained_models/020000/pretrained_model')
    ap.add_argument('--dataset', type=Path, default=root/'il_data/lerobot_dataset')
    ap.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    ap.add_argument('--samples', type=int, default=3)
    args = ap.parse_args()
    if args.samples < 1:
        ap.error('samples must be positive')
    import numpy as np
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from toss_motion import JOINTS, limits_from_calibration

    meta = json.loads((args.dataset/'meta/info.json').read_text())
    for name in ('action', 'observation.state'):
        if meta['features'][name]['names'] != list(JOINTS):
            raise ValueError(f'{name}: unexpected joint order')
    cfg = ACTConfig.from_pretrained(args.checkpoint)
    cfg.device = args.device
    cfg.pretrained_backbone_weights = None  # complete weights are in checkpoint; no downloads
    policy = ACTPolicy.from_pretrained(args.checkpoint, config=cfg, local_files_only=True).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=args.checkpoint,
        preprocessor_overrides={'device_processor': {'device': args.device}},
        postprocessor_overrides={'device_processor': {'device': 'cpu'}})
    dataset = LeRobotDataset('local/so101_green_grab', root=args.dataset, video_backend='pyav')
    cal = json.loads((root/'calibration/my_awesome_follower_arm.json').read_text())
    limits = limits_from_calibration(cal, 2.0)
    results = []
    for index in np.linspace(0, len(dataset)-1, min(args.samples,len(dataset)),dtype=int):
        item = dataset[int(index)]
        obs = {k: item[k] for k in cfg.input_features}
        batch = pre(obs)
        if args.device == 'mps': torch.mps.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(batch)
            actions = post(chunk).detach().cpu().numpy()[0]
        elapsed = time.perf_counter()-t
        if actions.shape != (cfg.chunk_size, len(JOINTS)) or not np.isfinite(actions).all():
            raise ValueError('Invalid output shape or nonfinite actions')
        state = item['observation.state'].numpy()
        target = item['action'].numpy()
        violations = {j: int(((actions[:,n]<limits[j][0]) | (actions[:,n]>limits[j][1])).sum())
                      for n,j in enumerate(JOINTS)}
        row = dict(frame=int(index), episode=int(item['episode_index']), inference_s=elapsed,
                   first_action=actions[0].tolist(), first_target=target.tolist(),
                   first_error=(actions[0]-target).tolist(),
                   first_delta_from_state=(actions[0]-state).tolist(),
                   max_step_delta=np.abs(np.diff(actions,axis=0)).max(axis=0).tolist(),
                   outside_margin_counts=violations)
        results.append(row)
        print(json.dumps(row), flush=True)
    report = dict(device=args.device, joint_order=list(JOINTS), fps=meta['fps'],
                  chunk_size=cfg.chunk_size, results=results,
                  note='Training-data spot checks, not held-out evaluation or clearance certification. Later chunk targets are not compared across episode boundaries.')
    out = root/'il_data/act_offline_check.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(f'NO HARDWARE CONTACT. Report: {out}')

if __name__ == '__main__':
    main()
