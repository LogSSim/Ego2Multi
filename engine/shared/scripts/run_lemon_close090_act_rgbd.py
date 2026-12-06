#!/usr/bin/env python3
"""Supervise data preflight, 100-epoch ACT RGB-D training and held-out evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare_lemon_close090_act_rgbd import ROOT,OUTPUT,VERSION
from train_our_data_act import json_write, sha256


def report_plot(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
    metrics=json.loads((run/'metrics.json').read_text())
    validation=[row for row in rows if 'validation' in row]
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),constrained_layout=True)
    axes[0,0].plot([row['epoch'] for row in rows],[row['train']['l1'] for row in rows])
    axes[0,0].set(title='Training action L1',xlabel='Epoch')
    for axis,key,title in [(axes[0,1],'position_mm_mean','Validation position error (mm)'),
                           (axes[1,0],'rotation_deg_mean','Validation rotation error (degrees)')]:
        axis.plot([row['epoch'] for row in validation],[row['validation']['all'][key] for row in validation],label='ACT RGB-D + camera pose')
        axis.plot([row['epoch'] for row in validation],[row['hold_current']['all'][key] for row in validation],label='Hold current pose',linestyle='--')
        axis.set(title=title,xlabel='Epoch');axis.legend(fontsize=8)
    axes[1,1].plot([row['epoch'] for row in validation],[row['validation']['all']['grasp']['f1'] for row in validation])
    axes[1,1].set(title='Validation gripper F1',xlabel='Epoch',ylim=(0,1))
    test,hold=metrics['test']['all'],metrics['hold_current_test']['all']
    fig.suptitle(f"Close 0.90 | head RGB-D + T_marker_head | test {test['position_mm_mean']:.1f} mm, "
                 f"{test['rotation_deg_mean']:.1f} deg, F1 {test['grasp']['f1']:.3f}\n"
                 f"Offline demo-state proxies; 38/5/5 episodes; best validation epoch {metrics['best_epoch']}")
    fig.savefig(run/'learning_curves.png',dpi=160);plt.close(fig)
    report=dict(status='complete',close_threshold=.90,reopen_threshold=1.,best_epoch=metrics['best_epoch'],
        epochs=len(rows),test=test,hold_current_test=hold,
        position_error_change_percent=100*(test['position_mm_mean']/hold['position_mm_mean']-1),
        rotation_error_change_percent=100*(test['rotation_deg_mean']/hold['rotation_deg_mean']-1),
        evaluation='Held-out offline demonstrations with temporally regularized estimated current states; no robot rollout',
        checkpoint=str(run/'best.pt'),metrics=str(run/'metrics.json'),plot=str(run/'learning_curves.png'))
    json_write(run/'experiment_report.json',report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=OUTPUT)
    parser.add_argument('--output',type=Path,default=OUTPUT/'runs/head_rgbd_marker_100ep')
    args=parser.parse_args();run=args.output;run.mkdir(parents=True,exist_ok=True)
    lock=(run/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (run/'job.json').exists():raise FileExistsError('Use a fresh run directory')
    job=dict(phase='preparing_data',supervisor_pid=os.getpid(),target_version=VERSION,epochs=100,
             close_threshold=.90,reopen_threshold=1.,data_directory=str(args.data),run_directory=str(run),
             started_utc=datetime.now(timezone.utc).isoformat())
    def save():json_write(run/'job.json',job)
    save();environment=os.environ.copy();environment.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    try:
        while True:
            report_path=args.data/'preparation_report.json'
            report=json.loads(report_path.read_text()) if report_path.exists() else {}
            if report.get('status')=='passed':break
            pid=int((args.data/'preparation.pid').read_text())
            proc=Path('/proc')/str(pid)/'stat'
            if not proc.exists() or proc.read_text().split()[2]=='Z':
                raise RuntimeError('Data preparation stopped before passing; inspect preparation.log')
            time.sleep(5)
        assert len(report['episodes'])==48 and report['total_frames']==7579
        command=[sys.executable,'-u',str(ROOT/'scripts/train_our_data_act_rgb_standard.py'),
            '--source',str(args.data/'episodes'),'--epochs','100','--batch-size','128','--workers','2',
            '--device','cuda:0','--target-version',VERSION,'--use-depth','--allow-offline-observations',
            '--camera-names','head_left','--split-counts','38','5','5','--split-file',str(args.data/'split.json'),
            '--checkpoint-every','10','--backbone-weights',
            '/home/operator/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth']
        preflight=command+['--output',str(run/'preflight'),'--check-only','--benchmark-batches','64','128']
        job.update(phase='preflight',preparation_report_sha256=sha256(report_path),preflight_command=preflight);save()
        with (run/'preflight.log').open('w') as log:
            subprocess.run(preflight,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
        checked=json.loads((run/'preflight/verification.json').read_text())
        assert checked['passed'] and checked['depth_loaded'] and checked['gradient_l1']['camera_extrinsic_input']>0
        expected={row['episode']:row['prepared_npz_sha256'] for row in report['episodes']}
        assert json.loads((run/'preflight/input_sha256.json').read_text())==expected
        safe=[row for row in checked['benchmarks'] if row['passed'] and row['peak_cuda_allocated_bytes']<19*1024**3]
        assert safe,'No safe training batch size passed'
        batch=max(row['batch_size'] for row in safe);command[command.index('--batch-size')+1]=str(batch)
        training=command+['--output',str(run)]
        job.update(phase='training',batch_size=batch,training_command=training);save()
        with (run/'training.log').open('w') as log:
            process=subprocess.Popen(training,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
            job['training_pid']=process.pid;save();code=process.wait()
        if code:raise subprocess.CalledProcessError(code,training)
        assert json.loads((run/'status.json').read_text())['status']=='complete'
        report_plot(run)
        job.update(phase='complete',exit_code=0,completed_utc=datetime.now(timezone.utc).isoformat());save()
    except Exception as error:
        job.update(phase='failed',error=repr(error),exit_code=getattr(error,'returncode',1),
                   stopped_utc=datetime.now(timezone.utc).isoformat());save();raise


if __name__=='__main__':main()
