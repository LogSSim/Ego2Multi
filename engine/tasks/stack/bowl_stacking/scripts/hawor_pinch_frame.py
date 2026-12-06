"""Construct the 1118 right-handed pinch frame from standard21 hand joints."""

import numpy as np


def frames_from_joints(joints, valid, pinch=True, min_gap_m=.015, min_lever_m=.015):
    """Keep missing joints and degenerate pinches explicitly invalid."""
    j = np.asarray(joints,float)
    rot = np.full((len(j),3,3),np.nan)
    good = np.asarray(valid,bool).copy() & np.isfinite(j[:,[0,2,4,5,8]]).all((1,2))
    x0 = j[:,8]-j[:,4] if pinch else j[:,5]-j[:,2]
    arm = (j[:,4]+j[:,8]-j[:,2]-j[:,5])/2 if pinch else (j[:,2]+j[:,5])/2-j[:,0]
    gap = np.linalg.norm(x0,axis=1)
    good &= gap>=min_gap_m
    x = x0/np.maximum(gap[:,None],1e-12)
    y0 = arm-(arm*x).sum(1)[:,None]*x
    lever = np.linalg.norm(y0,axis=1)
    good &= lever>=min_lever_m
    y = y0/np.maximum(lever[:,None],1e-12)
    z = np.cross(x,y)
    y = np.cross(z,x)
    rot[good] = np.stack([x,y,z],axis=-1)[good]
    return rot,good,dict(gap_m=gap,approach_lever_m=lever)
