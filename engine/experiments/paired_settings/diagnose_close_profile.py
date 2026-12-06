"""Compare the height and timing of the recorded closing actions in training and deployment."""
from pathlib import Path
import numpy as np
from settings import ARMS,OUT,base,read,write
DIAG=OUT/'lemon_stack_diagnosis_20261203'


def profile(trace,episode=None):
    with np.load(trace) as f:
        c=f['commands'];q=f['qpos']
        start=np.flatnonzero(c[:,-1]>.5)
        if not len(start):return
        k=int(start[0]);release=np.flatnonzero(c[k:,-1]<.5);stop=k+int(release[0]) if len(release) else len(c)
        v=(c[k,:3]-q[k,:3])*1000
        if episode is not None and episode.get('settled_xyz_m') is not None:
            np.testing.assert_allclose(q[0,:3],episode['settled_xyz_m'],atol=1e-8,rtol=0)
        return dict(close_z_mm=float(v[2]),close_xy_mm=float(np.linalg.norm(v[:2])),
                    commanded_first_grip_rise_mm=float((c[k:stop,2].max()-c[k,2])*1000),
                    actual_first_grip_rise_mm=float((q[k:stop+1,2].max()-q[k,2])*1000),
                    close_time_s=k/15,first_grip_duration_s=(stop-k)/15)


def summary(rows):
    rows=[r for r in rows if r]
    return dict(n=len(rows),**{k:round(float(np.median([r[k] for r in rows])),3) for k in rows[0]})


def main():
    out={}
    for setting in ('free','four'):
        data=base('lemon',setting);replays=read(data/'replays.json');groups={}
        for r in replays:
            if r['role']!='train':continue
            groups.setdefault(r['robot'],[]).append(profile(data/'physics'/(r['id']+'.npz')))
        for a,rows in groups.items():out['/'.join(('training',setting,a))]=summary(rows)
        out['/'.join(('training',setting,'all'))]=summary(sum(groups.values(),[]))
        raw=[]
        for a in ARMS:
            d=OUT/'evaluation/lemon'/setting/a/'ours/fixed/000-100';rr=read(d/'trials.json')
            part=[profile(d/f'trace_{i:02}.npz',r) for i,r in enumerate(rr)]
            out['/'.join(('policy',setting,a))]=summary(part);raw+=part
        out['/'.join(('policy',setting,'all'))]=summary(raw)
    write(DIAG/'lemon_action_profiles.json',out)
if __name__=='__main__':main()

