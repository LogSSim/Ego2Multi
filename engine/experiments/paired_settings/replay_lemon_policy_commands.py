"""Apply the identical recorded free-policy commands to each calibrated arm at the same 100 starts."""
import sys,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from settings import ARMS,BANK_LEMON,DATA,OUT,read,write,base,sha
from eval_camera_mix import LEMON_SEED
from eval_rollout import Trial
from native_lemon49 import apply_native_grip
from lemon_data import rig_for
DIAG=OUT/'lemon_stack_diagnosis_20261203'


def main(robot):
    assert robot=='free_gripper' or robot in ARMS
    source=DIAG/'lemon_free_execution/ours/fixed'
    while not (source/'diagnostic.json').exists():time.sleep(10)
    rows=read(source/'trials.json');starts=read(BANK_LEMON)['positions_m']
    reset=read(DATA/'lemon/frozen_resets'/((ARMS[0] if robot=='free_gripper' else robot)+'.json'))
    home=np.asarray(reset['initial_tcp'])
    env=rig_for(robot);out=DIAG/'lemon_command_replay'/(robot+'.json');output=[]
    try:
        if robot!='free_gripper':
            env.controller.reference=();env.controller.reset_q=np.asarray(reset['arm_joints'])
            apply_native_grip(env,robot)
        for i,(row,xy) in enumerate(zip(rows,starts,strict=True)):
            np.testing.assert_array_equal(row['initial_xy_m'],xy)
            path=source/f'trace_{i:02}.npz'
            tr=Trial(env,i,np.asarray(xy),home,LEMON_SEED)
            with np.load(path) as f:
                commands=f['commands'];qpos=f['qpos']
                if robot=='free_gripper':np.testing.assert_allclose(tr.pose_trace[0],qpos[0],atol=1e-10,rtol=0)
                for target in commands:
                    tr.advance(env,target[:3],Rotation.from_quat(target[3:7]).as_matrix(),target[-1])
                rr=tr.report(env)
                output.append(dict(trial=i,source_success=row['success'],success=rr['success'],source_lifted=row['lifted'],lifted=rr['lifted'],
                                   two_finger=rr['two_finger_contact'],close_offset_mm=rr['tcp_minus_lemon_at_first_close_mm'],
                                   max_lift_mm=rr['max_lift_mm'],actions=len(commands),source_trace_sha256=sha(path),
                                   max_qpos_difference=float(np.abs(np.asarray(tr.pose_trace)-qpos).max()) if robot=='free_gripper' else None))
            if robot!='free_gripper':env.controller.commanded_joints.pop(id(tr.data),None)
        assert len(output)==100
    finally:env.close()
    write(out,dict(robot=robot,source='frozen free Marker-ICT dual, fixed marker',placements_sha256=sha(BANK_LEMON),records=output,
               successes=sum(r['success'] for r in output),lifted=sum(r['lifted'] for r in output),
               source_successes=sum(r['source_success'] for r in output),
               agreement=sum(r['source_success']==r['success'] for r in output),
               source_success_retained=sum(r['success'] and r['source_success'] for r in output)))
    print(robot,'done',flush=True)


if __name__=='__main__':
    main(sys.argv[1])

