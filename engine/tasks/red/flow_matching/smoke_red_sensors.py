import argparse
from pathlib import Path

import cv2
import numpy as np

from camera_rig import moved_board
from red_observations import RedRig, camera_setup, hand_state


def main():
    parser = argparse.ArgumentParser()
    for name in ("scene", "calibration", "reference-scene", "out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(args.scene/"trace.npz") as data:
        qpos, commands = data["qpos"], data["commands"]
    args.out.mkdir(parents=True,exist_ok=True)
    for retarget in (False,True):
        print("retarget", retarget,flush=True)
        env = RedRig(args.scene,camera_setup(args.calibration,args.reference_scene,retarget))
        try:
            env.set_qpos(qpos[0])
            for actual in (np.eye(4),moved_board(58432,1)):
                env.set_board(actual)
                board, ids = env.calibrate()
                print("tag", ids, "translation error mm",
                      None if board is None else np.linalg.norm(actual[:3,3]-board[:3,3])*1000)
            for j in [0,40,80,120,len(commands)-1]:
                env.set_qpos(qpos[j])
                hand = env.hand_pose(env.data)
                grasp = int(commands[j-1,-1]) if j else 0
                fp, fh, rp, z, rh = env.capture()
                for layout, pair in enumerate(((fp,None,None),(fp,rp,z))):
                    poses,v,vis = env.objects(*pair,hand,grasp)
                    truth = np.stack([env.data.body(obj).xpos for obj in ("bowl_body","red_body")])
                    print(j,layout,v.tolist(),vis, "center error mm",np.round(
                        1000*(poses[:,:3,3]-truth),1).tolist())
                state = hand_state(hand,grasp)
                image = np.concatenate([env.clean(fp,fh,0,state),env.clean(rp,rh,1,state)],axis=1)
                cv2.imwrite(str(args.out/f"{args.scene.name[17:23]}_{retarget}_{j:03d}.jpg"),
                            cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        finally:
            env.close()


if __name__=="__main__":
    main()
