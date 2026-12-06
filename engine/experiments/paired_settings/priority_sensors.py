"""Pose observations from independent calibrated depth views."""
import cv2
import numpy as np
from pose_source import front_first, SOURCE_IDS
from settings import RULE

def depth_image(renderer):
    renderer.enable_depth_rendering()
    try:
        return renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()

def red_view(rgb,z,camera,k,edge,height):
    from red_observations import aligned_depth_center, pixels_of, segment, unproject
    if rgb is None:
        return (None,None)
    cube=aligned_depth_center(rgb,z,camera,k,edge)
    good=(segment(rgb)[1]>0)&np.isfinite(z)&(z>.12)&(z<2.)
    pixels=pixels_of(good,26)
    bowl=None
    if pixels is not None:
        cloud=unproject(pixels,z[good],camera,k)
        # Use the horizontal rim. Its circle defines the center even under partial visibility.
        upper=float(np.quantile(cloud[:,2],.95))
        rim=cloud[(cloud[:,2]>upper-.004)&(cloud[:,2]<upper+.004)]
        if len(rim)>=22 and np.ptp(rim[:,:2],axis=0).min()>.025:
            xy=rim[:,:2]
            center=xy.mean(axis=0)
            d=xy-center
            fit=np.linalg.lstsq(np.column_stack((2*d,np.ones(len(d)))),(d*d).sum(1),rcond=None)[0]
            xy0=center+fit[:2]
            radius=np.linalg.norm(xy-xy0,axis=1)
            if .025<np.median(radius)<.16 and np.std(radius)<.010:
                bowl=np.r_[xy0,upper]
    return bowl,cube

def pick(front,side):
    chosen,sources=front_first(front,side)
    valid=np.array([p is not None for p in chosen])
    src=np.array([SOURCE_IDS[x] for x in sources],dtype='i1')
    seen=np.array([[p is not None for p in view] for view in (front,side)],dtype=bool)
    return chosen,valid,src,seen

def lemon_view(rgb,z,camera,k,radii,prior=None):
    from replay_dataset import observed_state
    from rgb_masks import semantic_masks,largest_component
    fruit,ring=semantic_masks(rgb)
    fruit=largest_component(fruit).astype('u1')
    eroded=cv2.erode(fruit,np.ones((3,3),'u1'))
    if np.count_nonzero(eroded)>=40:
        fruit=eroded
    labels=np.zeros(z.shape,'u1')
    labels[ring>0]=3
    labels[fruit>0]=2
    labels[(~np.isfinite(z))|(z<.12)|(z>2.)]=0
    out,ok,_=observed_state([(rgb,z,labels)],k,[camera],radii,prior)
    return tuple(x if v else None for x,v in zip(out,ok))

def red_planes(env,front,right,front_depth,right_depth):
    return (red_view(front,front_depth,env.cameras[0],env.k[0],env.edge,env.height),
            red_view(right,right_depth,env.cameras[1],env.native_k[1],env.edge,env.height))

def red_observe(env,trial,stats,dual,depth):
    import evaluate_red_flow as flow
    from red_observations import hand_state,paint_patch,new_poses
    if not dual:
        return flow.original_observe(env,trial,stats,dual,depth)
    env.data=trial.data
    hand=env.hand_pose(trial.data)
    state=hand_state(hand,trial.grasp)
    front,z0,hand0=env.view(env.front,'head',True)
    side,z1,hand1=env.view(env.right,'side',True)
    if trial.patch is not None:
        front=paint_patch(front,*trial.patch)
        z0=paint_patch(z0,trial.patch[0],np.nan)
    chosen,visible,src,seen=pick(*red_planes(env,front,side,z0,z1))
    poses,_=new_poses(*chosen)
    front_clean=env.clean(front,hand0,0,state)
    if trial.patch is not None:
        front_clean=paint_patch(front_clean,*trial.patch)
    image=np.stack((front_clean,env.clean(side,hand1,1,state)))
    token,mask,uv=env.tokens(hand,trial.grasp,poses,visible,trial.world_to_board,stats,(0,1))
    error=float(1000*np.linalg.norm(poses[1,:3,3]-trial.fruit.qpos[:3])) if visible[1] else None
    trial.obs_log.append(dict(frame=trial.frames,bowl_visible=bool(visible[0]),cube_visible=bool(visible[1]),cube_visible_front=bool(seen[0,1]),
                              right_depth_valid=bool(seen[1,1]),cube_center_error_mm=error,source_ids=src.tolist(),view_valid=seen.tolist()))
    return image,token,mask,uv
