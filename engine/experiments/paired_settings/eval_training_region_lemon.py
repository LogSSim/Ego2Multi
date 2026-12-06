"""Evaluate one matched checkpoint on all original starts with the physically repositioned hoop."""
import sys
from types import SimpleNamespace

import cv2
import torch
from settings import DATA,OUT,read,sha,write
import eval_pair

ROOT=OUT/'lemon_stack_diagnosis_20261203/training_region/lemon'
def main(s,m,a,c):
    bank=ROOT/'lemon100.json';ref=read(ROOT/'reference.json')
    assert ref['passed'] and sha(bank)==ref['placements_sha256']
    eval_pair.SCENE=ROOT/'scene'
    if m=='humanego':
        import preprocess
        from settings import CODE
        preprocess.__path__.append(str(CODE.parent/'repo/preprocess'))
    cv2.setNumThreads(1);torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest' if m=='humanego' else 'high');torch.manual_seed(0)
    d=ROOT/'replacements'/s/a/m/c;d.mkdir(parents=True,exist_ok=True)
    ck=eval_pair.weight('lemon',s,m)
    args=SimpleNamespace(task='lemon',setting=s,method=m,robot=a,condition=c,first=0,stop=100,out=d,checkpoint=ck)
    eval_pair.lemon(args)
    sm=read(d/'summary.json');rows=read(d/'trials.json')
    assert len(rows)==100 and sm['successes']==sum(r['success'] for r in rows)
    sm.update(placements_sha256=sha(bank),parent_placements_sha256=read(bank)['original_spawn_bank_sha256'],
              ring_center_m=read(bank)['ring_xy_m'],scene_sha256=read(bank)['scene_xml_sha256'])
    write(d/'summary.json',sm)
    write(d/'diagnostic.json',dict(setting=s,view=m,robot=a,condition=c,count=100,successes=sm['successes'],
          placements_sha256=sha(bank),checkpoint_sha256=sha(ck)))
if __name__=='__main__':main(*sys.argv[1:])
