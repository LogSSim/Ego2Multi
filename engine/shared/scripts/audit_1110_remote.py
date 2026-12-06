from pathlib import Path
import json
import os
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'our_data/1110_lemon_processed/intake'
REMOTE_SOURCE = '/home/operator/Ego/collect_data/policy_data/1110-lemon'
REMOTE_PYTHON = '/home/operator/Ego/policy/.venv/bin/python'
REMOTE_DEPS = '/home/operator/Ego/Process_Ego/1109_10_demos_humanego/deps'

REMOTE_CODE = r'''
import importlib.util,json,pathlib,platform,sys
import h5py
root=pathlib.Path(sys.argv[1])
episodes=[]
for directory in sorted(root.glob('episode_*')):
    source=directory/'episode.hdf5'
    files=[dict(file=entry.name,bytes=entry.stat().st_size,mtime_ns=entry.stat().st_mtime_ns) for entry in sorted(directory.iterdir()) if entry.is_file()]
    with h5py.File(source,'r') as store:
        metadata=json.loads(store.attrs['metadata_json'])
        count=int(store.attrs['committed_frames'])
        data={key:dict(shape=list(value.shape),dtype=str(value.dtype),compression=value.compression) for key,value in store['data'].items()}
        row=dict(episode=directory.name,bytes=source.stat().st_size,committed_frames=count,schema_version=int(store.attrs['schema_version']),metadata=metadata,data=data,files=files)
        assert metadata['status']=='completed' and metadata.get('error') is None
        assert count==len(store['frames'])==metadata['saved_pairs']
        assert all(value['shape'][0]==count for value in data.values())
        row['first_record']=json.loads(store['frames'][0])
        row['last_record']=json.loads(store['frames'][-1])
        episodes.append(row)
modules={name:bool(importlib.util.find_spec(name)) for name in ['torch','torchvision','numpy','scipy','cv2','h5py','smplx','einops','timm','yacs','omegaconf','pyrender','trimesh','ultralytics','safetensors','transformers','mmcv','mmpose','detectron2','chumpy','lightning','pytorch_lightning','webdataset','tensorboard','hydra']}
import torch,cv2,numpy,scipy
runtime=dict(python=sys.version,executable=sys.executable,torch=torch.__version__,cuda_available=torch.cuda.is_available(),cuda_version=torch.version.cuda,opencv=cv2.__version__,aruco=hasattr(cv2,'aruco'),numpy=numpy.__version__,scipy=scipy.__version__,modules=modules)
print(json.dumps(dict(source_root=str(root),episodes=episodes,total_episodes=len(episodes),total_frames=sum(row['committed_frames'] for row in episodes),total_bytes=sum(entry['bytes'] for row in episodes for entry in row['files']),runtime=runtime)))
'''


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, DISPLAY=':99', SSH_ASKPASS='/tmp/askpass_humanego.sh', SSH_ASKPASS_REQUIRE='force')
    command = ['ssh', '-o', 'ConnectTimeout=12', 'operator@example.invalid',
               'PYTHONPATH=' + shlex.quote(REMOTE_DEPS) + ' ' + shlex.quote(REMOTE_PYTHON) + ' - ' + shlex.quote(REMOTE_SOURCE)]
    result = subprocess.run(command, input=REMOTE_CODE, text=True, capture_output=True, env=env, start_new_session=True, check=True)
    value = json.loads(result.stdout)
    (OUTPUT / 'remote_inventory_full.json').write_text(json.dumps(value, indent=2) + '\n')
    inventory = dict(source_root=REMOTE_SOURCE, source_host='example.invalid',
                     episodes=[{key: row[key] for key in ['episode', 'bytes', 'committed_frames']} for row in value['episodes']],
                     total_frames=value['total_frames'], total_episodes=value['total_episodes'], total_bytes=value['total_bytes'])
    (OUTPUT / 'inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(json.dumps({key: value[key] for key in ['total_episodes', 'total_frames', 'total_bytes', 'runtime']}, indent=2))


if __name__ == '__main__':
    main()
