"""Run the original red policies on changed region-matched episodes, preserving placement-specific RNG."""
import sys
from types import SimpleNamespace
import cv2,torch
from settings import CODE,OUT,CAL,SCENE,base,read,write,sha
from setting49 import RED_DATA,RED_OUT,RED_OLD,RED_NEW,MENAGERIE
import embodiment_scene,native_red
from paired_red_engine import SR100,run
from eval_pair import weight

def main(s,m,a,c):
    box=OUT/'lemon_stack_diagnosis_20261203/training_region/red'
    bank=box/'red100.json';assert read(box/'ready.json')['placements_sha256']==sha(bank)
    if m=='humanego':
        import preprocess
        preprocess.__path__.append(str(CODE.parent/'repo/preprocess'))
    sys.path.insert(0,str(SR100))
    import red100_placements
    import evaluate_red_flow as flow
    ids=set(read(bank)['changed_indices']);original=red100_placements.trial_plan
    def subset(*args):
        return [r for r in original(*args) if r[0] in ids]
    flow.trial_plan=subset
    if m=='humanego':
        import evaluate_red_humanego as paper
        paper.trial_plan=subset
    path=box/'replacements'/s/a/m/c;path.mkdir(parents=True,exist_ok=True)
    ckpt=weight('red',s,m)
    args=SimpleNamespace(setting=s,method=m,robot=a,condition=c,placements=bank,old=RED_OLD,new=RED_NEW,
        geometry=RED_OUT/'native_four_20261201/control/geometry.json',models=box/'models',native_manifest=base('red',s)/'marker/manifest.json',
        manifest=RED_DATA/'replays_scale_matched/manifest.json',menagerie=MENAGERIE,calibration=CAL,reference_scene=SCENE/'reconstruction.json',
        layout='fix_right' if m=='ours' else 'fix',disable_right_depth=False,preflight=False,trial_start=0,trial_stop=100,
        out=path,checkpoint=ckpt)
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.manual_seed(0)
    run(args);rows=read(path/'trials.json')
    assert [r['episode'] for r in rows]==[r['id'] for r in read(bank)['placements'] if r['index'] in ids]
    write(path/'diagnostic.json',dict(setting=s,view=m,robot=a,condition=c,count=len(rows),successes=sum(r['success'] for r in rows),
                                      placements_sha256=sha(bank),checkpoint_sha256=sha(ckpt)))
if __name__=='__main__':main(*sys.argv[1:])

