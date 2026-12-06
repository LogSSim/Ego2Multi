#!/usr/bin/env python3
"""Inspect the single saved held-out evaluation; export frame-aligned predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from prepare_lemon_close090_act_rgbd import OUTPUT, VERSION
from train_our_data_act import json_write, metrics, rotation_decode, sha256, windows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=OUTPUT/'runs/head_rgbd_marker_100ep')
    args=parser.parse_args();run=args.run
    status=json.loads((run/'status.json').read_text());assert status['status']=='complete'
    config=json.loads((run/'config.json').read_text());assert config['dataset_variant']==VERSION
    split=json.loads((run/'split.json').read_text());stats=json.loads((run/'normalization.json').read_text())
    recorded=json.loads((run/'metrics.json').read_text());assert recorded['test_evaluations_this_run']==1
    with np.load(run/'test_predictions.npz',allow_pickle=False) as archive:
        arrays={key:archive[key] for key in archive.files}
    samples=[];episodes={}
    for name in split['test']:
        with np.load(Path(config['source'])/(name+'.npz'),allow_pickle=False) as archive:
            data={key:archive[key] for key in ('frame_index','time_s','valid','target_action10','state_action10')}
        starts,_=windows(data,config['horizon'],config['sample_stride'],config['max_delta_time_s'])
        samples.extend((name,frame) for frame in starts);episodes[name]=data
    indices=arrays['sample_index'];assert len(indices)==len(samples) and set(indices)==set(range(len(samples)))
    predicted=arrays['pred'].copy();target=arrays['target'].copy();held=arrays['hold'].copy()
    for value in (predicted,target,held):
        value[...,:3]=value[...,:3]*np.asarray(stats['pos_std'],np.float32)+np.asarray(stats['pos_mean'],np.float32)
    directory=run/'heldout_predictions';directory.mkdir(exist_ok=True)
    results=[]
    for name in split['test']:
        selected=np.asarray([index for index,sample in enumerate(indices) if samples[sample][0]==name],int)
        starts=np.asarray([samples[indices[index]][1] for index in selected],int)
        future=starts[:,None]+np.arange(1,config['horizon']+1)[None]
        data=episodes[name]
        np.testing.assert_allclose(target[selected],data['target_action10'][future],atol=1e-7,rtol=0)
        np.testing.assert_allclose(held[selected],np.broadcast_to(data['state_action10'][starts,None],held[selected].shape),atol=1e-7,rtol=0)
        model_metric=metrics(arrays['pred'][selected],arrays['target'][selected],stats)
        baseline_metric=metrics(arrays['hold'][selected],arrays['target'][selected],stats)
        transforms=np.broadcast_to(np.eye(4),(len(selected),config['horizon'],4,4)).copy()
        transforms[...,:3,:3]=rotation_decode(torch.from_numpy(predicted[selected])).numpy()
        transforms[...,:3,3]=predicted[selected,...,:3]
        np.testing.assert_allclose(np.linalg.det(transforms[...,:3,:3]),1.,atol=1e-5,rtol=0)
        destination=directory/(name+'.npz')
        metadata=dict(episode=name,target_version=VERSION,coordinate_frame='desk_marker',controlled_frame='grasp_center_not_flange',
            position_units='metres',horizon=config['horizon'],future_indices='input row + 1..8',best_epoch=recorded['best_epoch'],
            grasp_threshold=.5,label_close_threshold=.90,label_reopen_threshold=1.,
            evaluation='Reuses the single saved test evaluation; zero-z prior, offline estimated current states; no new test inference')
        np.savez_compressed(destination,input_frame_index=data['frame_index'][starts],future_frame_index=data['frame_index'][future],
            input_time_s=data['time_s'][starts],future_time_s=data['time_s'][future],
            predicted_action10_regression=predicted[selected],target_action10=target[selected],hold_current_action10=held[selected],
            predicted_T_marker_grasp=transforms,predicted_grasp_state=(np.clip(predicted[selected,:,9],0,1)>=.5).astype(np.int8),
            metadata_json=np.asarray(json.dumps(metadata)))
        results.append(dict(episode=name,windows=len(selected),model=model_metric,hold_current=baseline_metric,
                            prediction_file=str(destination),prediction_sha256=sha256(destination)))
    count=sum(row['windows'] for row in results);assert count==recorded['test']['windows']
    overall=metrics(arrays['pred'],arrays['target'],stats)
    for key in ('position_mm_mean','rotation_deg_mean'):
        np.testing.assert_allclose(overall['all'][key],recorded['test']['all'][key],atol=1e-8,rtol=0)
    labels=[row['episode'].split('_')[2] for row in results];x=np.arange(len(labels));width=.36
    figure,axes=plt.subplots(3,1,figsize=(10,8),constrained_layout=True)
    for axis,key,title in [(axes[0],'position_mm_mean','Position error (mm)'),(axes[1],'rotation_deg_mean','Rotation error (degrees)')]:
        axis.bar(x-width/2,[row['model']['all'][key] for row in results],width,label='ACT RGB-D + marker-camera pose')
        axis.bar(x+width/2,[row['hold_current']['all'][key] for row in results],width,label='Hold current pose')
        axis.set(title=title,xticks=x,xticklabels=labels);axis.grid(axis='y',alpha=.2);axis.legend(fontsize=8)
    axes[2].bar(x-width/2,[row['model']['all']['grasp']['f1'] for row in results],width,label='ACT')
    axes[2].bar(x+width/2,[row['hold_current']['all']['grasp']['f1'] for row in results],width,label='Hold current')
    axes[2].set(title='Gripper F1',xticks=x,xticklabels=labels,ylim=(0,1.05));axes[2].grid(axis='y',alpha=.2)
    figure.suptitle('Close 0.90 | five held-out episodes | all eight future steps\nOffline estimated state inputs; no robot rollout')
    figure.savefig(run/'heldout_comparison.png',dpi=160);plt.close(figure)
    worst=max(results,key=lambda row:row['model']['all']['position_mm_mean'])
    with np.load(worst['prediction_file'],allow_pickle=False) as a:
        times=a['future_time_s'][:,0];p=a['predicted_action10_regression'][:,0];t=a['target_action10'][:,0];b=a['hold_current_action10'][:,0]
    gaps=np.flatnonzero(np.diff(times)>config['max_delta_time_s'])+1
    times=np.insert(times,gaps,np.nan)
    p,t,b=[np.insert(value,gaps,np.nan,axis=0) for value in (p,t,b)]
    figure,axes=plt.subplots(4,1,figsize=(11,8),sharex=True,constrained_layout=True)
    for column,axis in enumerate(axes[:3]):
        axis.plot(times,t[:,column]*1000,label='Target',color='black',linewidth=1.2)
        axis.plot(times,p[:,column]*1000,label='ACT prediction',linewidth=1)
        axis.plot(times,b[:,column]*1000,label='Hold current',linestyle='--',linewidth=.8)
        axis.set(ylabel='XYZ'[column]+' (mm)');axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    axes[3].step(times,t[:,9],where='mid',label='Target',color='black')
    axes[3].plot(times,np.clip(p[:,9],0,1),label='ACT grasp score')
    axes[3].step(times,b[:,9],where='mid',label='Hold current',linestyle='--')
    axes[3].set(ylabel='Gripper score',xlabel='Future timestamp (s)',ylim=(-.05,1.05));axes[3].legend(fontsize=8)
    figure.suptitle('Highest position-error held-out episode: '+worst['episode']+'\nNext-frame prediction; gaps in valid windows retain their timestamps')
    figure.savefig(run/'heldout_worst_episode.png',dpi=160);plt.close(figure)
    json_write(run/'heldout_episode_metrics.json',dict(status='passed',best_epoch=recorded['best_epoch'],episodes=results,
        windows=count,future_predictions=count*config['horizon'],test_inference_repeated=False,
        predicted_frames_match_saved_targets=True,coordinate_frame='desk_marker',label_close_threshold=.90,
        inference_checkpoint_sha256=sha256(run/'best.pt')))
    print(json.dumps(dict(status='passed',episodes=len(results),windows=count,test=recorded['test']['all'],
                         hold_current=recorded['hold_current_test']['all']),indent=2))


if __name__=='__main__':main()
