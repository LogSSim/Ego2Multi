#!/usr/bin/env python3
"""Run the reusable stereo experiment on a batch with cached left/WiLoR poses."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True,help='Batch containing raw/policy_data and work_v6/episodes')
    p.add_argument('--cache-root',type=Path)
    p.add_argument('--output-root',type=Path)
    p.add_argument('--hand-calibration',type=Path,help='Reuse the same operator/hand dimensions in new scenes')
    p.add_argument('--sapiens-python',type=Path,default=ROOT/'preours/.sapiens2_runtime/bin/python')
    p.add_argument('--fit-python',type=Path,default=Path('/home/operator/anaconda3/envs/humanego/bin/python'))
    p.add_argument('--reuse-right',action='store_true',help='Reuse right-view inference only if model and input hashes match')
    p.add_argument('--steps',type=int,default=1000)
    args=p.parse_args();batch=args.data_root.resolve();cache=(args.cache_root or batch/'work_v6/episodes').resolve()
    out=(args.output_root or batch/'nn_v5').resolve()
    names=[d.name for d in sorted((batch/'raw/policy_data').glob('episode_*')) if (d/'metadata.json').is_file()]
    if not names:raise SystemExit('No episodes under data-root/raw/policy_data')
    for name in names:
        for filename in ['hand_pose_sapiens2.npz','hand_pose_wilor_official.npz','sapiens2_depth_fused_actions.npz']:
            if not (cache/name/filename).is_file():
                raise SystemExit('Missing prerequisite cache: '+str(cache/name/filename))
    commands=[
        [str(args.sapiens_python),str(ROOT/'scripts/estimate_stereo_sapiens2.py'),
         '--data-root',str(batch/'raw/policy_data'),'--cache-root',str(cache),'--output-root',str(out)],
        [str(args.fit_python),str(ROOT/'scripts/fit_nn_v5_stereo_kinematics.py'),
         '--data-root',str(batch),'--cache-root',str(cache),'--output-root',str(out),'--steps',str(args.steps)],
        [sys.executable,str(ROOT/'scripts/check_nn_v5_stereo.py'),'--data-root',str(batch),'--cache-root',str(cache),'--output-root',str(out)],
    ]
    if args.reuse_right:commands[0].append('--reuse-right')
    if args.hand_calibration:commands[1].extend(['--hand-calibration',str(args.hand_calibration.resolve())])
    for command in commands:
        print('Running '+Path(command[1]).name,flush=True)
        subprocess.run(command,cwd=ROOT,check=True)
    print('Finished: '+str(out),flush=True)


if __name__=='__main__':main()
