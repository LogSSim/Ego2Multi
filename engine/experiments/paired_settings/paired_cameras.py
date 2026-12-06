"""Present the standard, first-frame-only HumanEgo camera for each embodiment."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import preprocess
preprocess.__path__.append('/opt/ego2multi/workspace/code/HumanEgo/repo/preprocess')
from settings import read,OLD,PRIOR,CAL,SCENE
import sys
sys.path.insert(0,str(Path('/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/preours/two_head_marker_ict')))
import embodiment_scene
from prepare_paired_humanego import StackCamera

def camera_from_world(config,name):
    task=config['paired_task']
    if task=='red':
        fixed=read(CAL)
        return np.linalg.inv(np.asarray(fixed['T_marker_base'])@fixed['T_base_zed_left'])
    if task=='lemon':
        from red_observations import camera_setup
        return np.linalg.inv(camera_setup(CAL,SCENE/'reconstruction.json')['cameras'][0])
    import h5py
    with h5py.File(Path(config['source'])/(name+'.h5')) as f:
        return np.linalg.inv(f['front_camera'][:])

class BlockCamera(StackCamera):
    def __init__(self,config,name,source):
        if config['paired_task']=='red':
            from red_data import scene_for,rig_for
            from evaluate_red_humanego import Front
            setting=config['setting']
            scene,robot,_=scene_for(setting,Path(config['source']),name)
            self.env=rig_for(setting,scene,robot)
        else:
            from stack_data import make_rig
            from evaluate_stack_humanego import Front
            self.env=make_rig(source.attrs['source_episode'],source.attrs['robot'],sensors=True)
        self.model,self.data=self.env.model,self.env.data
        self.trial=SimpleNamespace(data=self.data,patch=None,rng=None)
        self.front=Front(self.env,self.trial)
        self.camera,self.intrinsic,self.near=self.front.camera_from_world,self.front.K,.20
        self.env.set_board(source['board_true'][:])

class LemonCamera:
    def __init__(self,config,source):
        from lemon_data import rig_for
        from eval_humanego_paper import FrontPerception
        self.env=rig_for(source.attrs['robot'])
        self.model,self.data=self.env.model,self.env.scene.data
        self.trial=SimpleNamespace(data=self.data,rng=None,texture=self.env.table.texture_for(source['board_true'][:]))
        self.front=FrontPerception(self.env,'fixed')
        self.camera,self.intrinsic,self.near=self.front.inv_camera,self.front.K,.20
    def initial_objects(self,patch,seed):
        self.front.screen=(tuple(patch),(0,0,0)) if patch is not None else None
        self.trial.rng=np.random.default_rng(seed)
        return self.front.initial_state(self.trial)
    def hand(self):
        return self.camera@self.env.hand_pose(self.data)
    def movable(self):
        obj=self.data.body('lemon_body')
        pose=np.eye(4);pose[:3,:3]=obj.xmat.reshape(3,3);pose[:3,3]=obj.xpos
        return self.camera@pose
    def render(self,hand,grasp,objects):
        return self.front.render(self.trial,hand,grasp,objects)
    def close(self):
        self.env.close()

def open_camera(config,name,source):
    if config['paired_task']=='lemon':
        return LemonCamera(config,source)
    if config['paired_task']=='drawer':
        from native_drawer_data import human_camera
        return human_camera(config,name,source)
    return BlockCamera(config,name,source)
