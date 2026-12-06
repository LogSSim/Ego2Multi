"""Verify all 100 frozen red-block placements on each calibrated native arm."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import numpy as np
from native_red import NativeRedRig, red_plan
from probe_native_red import locate
from setting49 import RED_DATA, RED_OUT, RED_BANK, RED_OLD, RED_NEW, MENAGERIE
from matched_humanego_replay import read, write, digest

OUT=Path('/opt/ego2multi/workspace/others/humanego/paired_settings_20261202/replay/red')
NATIVE=RED_DATA/'native_four_20261201/models'
CAL=RED_OUT/'native_four_20261201/control'
def run(job):
    arm, case = job
    dest=OUT/arm/(case['id']+'.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file():
        return read(dest)
    cache=read(NATIVE/'resets.json')['robots'][arm][case['id']]
    rig=NativeRedRig(locate(RED_OLD,RED_NEW,case['source_episode']),arm,MENAGERIE,read(CAL/'geometry.json')['offset_m'],
                     model_path=Path(cache['model']),reset_q=np.array(read(CAL/(arm+'.json'))['reset_joints']))
    try:
        rig.set_scene(case['red_spawn_xy_m'],case['bowl_spawn_xy_m'])
        trial=red_plan(rig,case['index'])
        score=trial.report(rig)
        np.testing.assert_allclose(trial.settled,cache['red'],rtol=0,atol=1e-9)
        assert not trial.data.warning.number.any()
        trace=dest.with_suffix('.npz')
        np.savez_compressed(trace,commands=trial.actions,qpos=trial.pose_trace)
        row=dict(robot=arm,id=case['id'],success=bool(score['success']),lift_mm=score['max_lift_mm'],
                 stable_seconds=score['stable_release_s'],trace_sha256=digest(trace))
        write(dest,row)
        return row
    finally:
        rig.close()

if __name__=='__main__':
    bank=read(RED_BANK)
    arms=('xarm7','aloha2','panda','ur5e')
    jobs=[(arm,c) for c in bank['placements'] for arm in arms]
    rows=[]
    with ProcessPoolExecutor(24) as pool:
        work=[pool.submit(run,j) for j in jobs]
        for f in as_completed(work):
            rows.append(f.result())
            if len(rows)%40==0:print('completed',len(rows),flush=True)
    result={arm:sum(r['success'] for r in rows if r['robot']==arm) for arm in arms}
    assert all(sum(x['robot']==arm for x in rows)==100 for arm in arms)
    write(OUT/'summary.json',dict(placements_sha256=digest(RED_BANK),successes_of_100=result,passed=all(v>=85 for v in result.values()),records=rows))
    print(result)
