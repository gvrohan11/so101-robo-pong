"""Read-only audit of recorded IL data and exported action alignment. No hardware."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from il_storage import ALL_JOINTS, load_episode, calibration_hash
from toss_motion import limits_from_calibration

root=Path(__file__).resolve().parent
calpath=root/'calibration/my_awesome_follower_arm.json'
limits=limits_from_calibration(json.loads(calpath.read_text()),0)
calhash=calibration_hash(calpath)
export=pd.concat([pd.read_parquet(p) for p in sorted((root/'il_data/lerobot_dataset/data').rglob('*.parquet'))],ignore_index=True)
rows=[]
for path in sorted((root/'il_data/derived').glob('ep_*.json')):
 saved=json.loads(path.read_text());meta,d=saved['metadata'],saved['derived']
 ep=root/'il_data/raw'/meta['episode_id']
 _,samples=load_episode(ep)
 t=np.array([s['t_rel_s'] for s in samples]); q=np.array([[s['joints'][j] for j in ALL_JOINTS] for s in samples])
 grid=np.array(d['timestamps_s']); frames=np.array(d['frame_indices']); obs=np.array(d['observation_state']); act=np.array(d['action'])
 lookup={s['frame_idx']:i for i,s in enumerate(samples)}
 inds=np.array([lookup[int(f)] for f in frames]); tsframe=np.array([(s['frame_t_ns']-s['t_ns'])/1e9+s['t_rel_s'] for s in samples])
 skew=tsframe[inds]-grid
 nearest=np.minimum(np.abs(t[np.clip(np.searchsorted(t,grid),0,len(t)-1)]-grid),np.abs(t[np.clip(np.searchsorted(t,grid)-1,0,len(t)-1)]-grid))
 expected=np.column_stack([np.interp(np.minimum(grid+d['offset_s'],t[-1]),t,q[:,i]) for i in range(6)])
 cap=cv2.VideoCapture(str(ep/'frames.mp4')); video_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
 n=len(rows); group=export[export.episode_index==n]
 match=len(group)==len(obs) and np.allclose(np.stack(group['observation.state']),obs,atol=1e-5) and np.allclose(np.stack(group.action),act,atol=1e-5)
 rows.append(dict(episode=meta['episode_id'],steps=len(grid),duration_s=float(t[-1]-t[0]),calibration_matches=meta.get('calibration_sha256')==calhash,
     dropped_video=meta.get('dropped_frames'),video_frames=video_count,raw_samples=len(samples),export_matches=bool(match),
     max_gap_s=float(np.diff(t).max()),sync_abs_max_ms=float(np.abs(skew).max()*1000),sync_abs_p95_ms=float(np.percentile(np.abs(skew),95)*1000),
     nonnearest_frame_count=int((np.abs(t[inds]-grid)>nearest+1e-6).sum()),offset_s=d['offset_s'],target_error=float(np.max(np.abs(expected-act))),
     stationary_fraction=float((np.abs(act-obs).max(axis=1)<.1).mean()),
     outside_calibration={j:int(((q[:,i]<limits[j][0])|(q[:,i]>limits[j][1])).sum()) for i,j in enumerate(ALL_JOINTS)},
     hand_occlusion=meta.get('hand_occlusion'),tail_frames_padded_for_100_step_chunk=min(99,len(grid)),
     start=q[0].tolist(),end=q[-1].tolist()))
report={'calibration_hash':calhash,'episodes':rows,'total_export_frames':len(export),'note':'Metadata/video counts and numerical alignment checked. Camera exposure timestamps and physical pickup success cannot be established from these fields alone.'}
out=root/'il_data/il_audit.json';out.write_text(json.dumps(report,indent=2)+'\n')
print('episodes',len(rows),'export_frames',len(export))
for key in ('calibration_matches','export_matches'):print(key,sum(r[key] for r in rows),'/',len(rows))
for key in ('max_gap_s','sync_abs_max_ms','target_error'):print(key,max(r[key] for r in rows))
print('nonnearest frames',sum(r['nonnearest_frame_count'] for r in rows))
print('dropped frames',sum(r['dropped_video'] or 0 for r in rows))
print('video/sample mismatches',sum(r['video_frames']!=r['raw_samples'] for r in rows))
print('raw calibration violations',{j:sum(r['outside_calibration'][j] for r in rows) for j in ALL_JOINTS})
print('near stationary fraction',sum(r['stationary_fraction']*r['steps'] for r in rows)/sum(r['steps'] for r in rows))
print(out)
