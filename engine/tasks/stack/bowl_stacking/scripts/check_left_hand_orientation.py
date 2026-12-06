#!/usr/bin/env python3
"""Check left MANO/gripper orientation against reflected anatomical vectors."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from extract_wilor_four_anchor_v3 import compose_joint_frames

ROOT=Path(__file__).resolve().parents[1]

def frame(x,y):
    x=x/np.linalg.norm(x)
    y=y-x*np.dot(x,y)
    y=y/np.linalg.norm(y)
    z=np.cross(x,y)
    return np.column_stack([x,np.cross(z,x),z])

def main():
    payload=json.loads((ROOT/'scripts/wilor_v3_orientation_basis.json').read_text())
    joints=np.asarray(payload['rest_joints_mano_m'])
    # Derive the physical neutral basis directly from mirrored anatomical points.
    mirrored=joints*np.array([-1,1,1])
    basis=frame(mirrored[1]-mirrored[14],(mirrored[1]+mirrored[14])/2-mirrored[0])
    right=frame(joints[1]-joints[14],(joints[1]+joints[14])/2-joints[0])
    rng=np.random.default_rng(20261019)
    n=128
    roots=Rotation.random(n,random_state=rng).as_matrix()
    locals=Rotation.random(n*15,random_state=rng).as_matrix().reshape(n,15,3,3)
    source=dict(operation_hand=np.array('left'),output_present=np.c_[np.ones(n,bool),np.zeros(n,bool)],
        mano_global_orient=np.full((n,2,1,3,3),np.nan),mano_hand_pose=np.full((n,2,15,3,3),np.nan))
    source['mano_global_orient'][:,0,0]=roots
    source['mano_hand_pose'][:,0]=locals
    result,valid,diagnostics=compose_joint_frames(source,basis)
    expected=np.full_like(result,np.nan)
    for i in np.flatnonzero(valid):
        physical=[]
        for chain in [(12,13,14),(0,1,2)]:
            r=roots[i].copy()
            for j in chain:r=r@locals[i,j]
            # Reflect each anatomical axis as a vector; recover proper Z by cross product.
            axes=r@right
            physical.append(frame(axes[:,0]*[-1,1,1],axes[:,1]*[-1,1,1]))
        q=Rotation.from_matrix(physical).as_quat()
        if q[0]@q[1]<0:q[1]*=-1
        expected[i]=Rotation.from_quat((q[0]+q[1])/np.linalg.norm(q[0]+q[1])).as_matrix()
    np.testing.assert_allclose(result,expected,rtol=0,atol=4e-13)
    # Neutral local links must reproduce a geometric frame derived from actual left points.
    source['mano_hand_pose'][:,0]=np.eye(3)
    result,valid,_=compose_joint_frames(source,basis)
    neutral=[]
    for r in roots:
        p=(joints@r.T)*[-1,1,1]
        neutral.append(frame(p[1]-p[14],(p[1]+p[14])/2-p[0]))
    np.testing.assert_allclose(result,neutral,rtol=0,atol=4e-13)
    source['output_present'][:]=False
    result,valid,_=compose_joint_frames(source,basis)
    assert not valid.any() and np.isnan(result).all()
    report=dict(status='passed',random_noncommuting_cases=n,neutral_anatomical_vector_cases=n,
        reflected_axes_cross_product_definition=True,independent_quaternion_midpoint=True,
        unused_right_slot_nan=True,all_missing_outputs_invalid=True,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__).resolve(),ROOT/'scripts/extract_wilor_four_anchor_v3.py',ROOT/'scripts/hand_selection.py',ROOT/'scripts/wilor_v3_orientation_basis.json']},
        limitation='Mathematical convention check; does not measure physical hand or robot pose accuracy')
    destination=ROOT/'our_data/20261019/handedness_review/left_synthetic_geometry_qa.json'
    destination.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
