"""Freeze the published native reset as constants and verify it at all 100 original object placements."""
import sys
import numpy as np

from settings import ARMS, BANK_LEMON, CAL, DATA, SCENE, read, sha, write
from setting49 import MENAGERIE
from native_lemon49 import apply_native_grip, evaluation_reference
from eval_camera_mix import LEMON_SEED
from eval_embodiment import make_env
from eval_rollout import Trial


def main(robot):
    starts=read(BANK_LEMON)['positions_m']
    ref=evaluation_reference(robot)
    home=ref[0]
    record=None
    verified={}
    for mode in ('humanego','single_axis','dual_axis'):
        source=make_env(SCENE,CAL,MENAGERIE,robot,None,mode)
        frozen=make_env(SCENE,CAL,MENAGERIE,robot,None,mode)
        try:
            for env in (source,frozen):apply_native_grip(env,robot)
            source.controller.reference=ref[8::8]
            frozen.controller.reference=()
            for index,xy in enumerate(starts):
                a=Trial(source,index,np.array(xy),home,LEMON_SEED)
                if record is None:record=source.controller.reset_q.copy()
                np.testing.assert_array_equal(source.controller.reset_q,record)
                frozen.controller.reset_q=record.copy()
                b=Trial(frozen,index,np.array(xy),home,LEMON_SEED)
                np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
                np.testing.assert_array_equal(a.data.qvel,b.data.qvel)
                np.testing.assert_array_equal(a.data.ctrl,b.data.ctrl)
                for env,tr in ((source,a),(frozen,b)):env.controller.commanded_joints.pop(id(tr.data),None)
            verified[mode]=len(starts)
        finally:source.close();frozen.close()
    assert robot in ARMS and len(starts)==100
    write(DATA/'lemon/frozen_resets'/(robot+'.json'),dict(robot=robot,initial_tcp=home.tolist(),arm_joints=record.tolist(),
        verified_placements_by_method=verified,placements_sha256=sha(BANK_LEMON),origin='published fixed benchmark initial configuration'))
    print(robot,verified,flush=True)

if __name__=='__main__':main(sys.argv[1])

