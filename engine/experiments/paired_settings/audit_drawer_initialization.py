"""Measure the one-frame and ten-frame reset estimators on every twentieth held-out placement."""
from types import SimpleNamespace
import sys
import cv2
import numpy as np

from conditions import training_knob_center
from evaluate import Reset
from native_drawer_data import DSET, DRAWER
from settings import ARMS, CONDITIONS, OUT, read, write


def main(robot):
    cv2.setNumThreads(1)
    bank = read(DSET/'placements.json')
    calibration = read(OUT/'replay/drawer/calibration.json')[robot]
    folder = OUT/'audit/drawer_initialization'/robot
    counts = {}
    for condition in CONDITIONS:
        args = SimpleNamespace(out=folder/'resets'/condition, dims=np.array(bank['dimensions']),
                               native_arm=robot,native_parameters=calibration,condition=condition,method='humanego')
        if condition in ('fixed_screen','fixed_black'):
            args.occluder_center = training_knob_center(bank,DRAWER/'measurements')
        checked=unreachable=validity_changes=0
        max_depth=0.;max_center=0.
        rows=bank['test'][::20]
        for row in rows:
            measured=read(DRAWER/'measurements'/(row['source']+'.json'))
            try:
                reset=Reset(row,measured,args)
            except ValueError as exc:
                if 'Could not reach a collision-free initial pose' not in str(exc): raise
                unreachable+=1
                continue
            try:
                rgb,first=reset.front(depth=True)
                rest=[reset.front(depth=True)[1] for _ in range(9)]
                median=np.median(np.stack([first,*rest]),axis=0)
                max_depth=max(max_depth,float(np.nanmax(np.abs(first-median))))
                for a,b in zip(reset.sensors.objects(rgb,first,0),reset.sensors.objects(rgb,median,0),strict=True):
                    if (a is None)!=(b is None):validity_changes+=1
                    if a is not None and b is not None:max_center=max(max_center,float(np.linalg.norm(a[:3,3]-b[:3,3])))
                checked+=1
            finally:
                reset.sensors.close()
        counts[condition]=dict(tested=checked,unreachable=unreachable,validity_changes=validity_changes,
                               max_depth_difference_m=max_depth,max_object_center_difference_m=max_center)
        assert checked+unreachable==len(rows)
        write(folder/'summary.json',counts)
    print(robot,counts,flush=True)

if __name__=='__main__':
    main(sys.argv[1])

