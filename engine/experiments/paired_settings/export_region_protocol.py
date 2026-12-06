"""Export exact scene and training provenance for the matched, held-out comparison."""
from settings import ARMS,CONDITIONS,METHODS,OUT,read,sha,write
from audit_training_region import BOX,DEST,OLD
from audit_region_final import FINAL,LEMON
def main():
    src=read(BOX/'training_geometry.json');red=read(BOX/'red/training_geometry.json')
    ring=read(DEST/'ring_geometry.json');newring=read(LEMON/'lemon100.json')
    bounds={'lemon':{'fruit':src['lemon'],'hoop_center_from_49_recordings':ring,'frozen_hoop_center_m':newring['ring_xy_m'],
               'hoop_translation_m':newring['translation_m'],'stable_source_count':49},'stack':{'red':src['red'],'green':src['green']},'red':red}
    tests={}
    for t,b,n in [('red',BOX/'red','red100.json'),('stack',BOX,'stack100.json'),('lemon',LEMON,'lemon100.json')]:
        v=read(b/n);ref=read(b/'reference.json')
        tests[t]={'new_indices':list(range(100)) if t=='lemon' else v['changed_indices'],'bank_sha256':sha(b/n),
                  'parent_bank_sha256':v.get('parent_bank_sha256',v.get('original_spawn_bank_sha256')),
                  'replay_per_100':ref['per_100'],'reference_sha256':sha(b/'reference.json')}
    drawer=read(OUT/'replay/drawer/test.json')
    tests['drawer']={'new_indices':[],'replay_per_100':drawer['successes'],'reference_sha256':sha(OUT/'replay/drawer/test.json')}
    write(FINAL/'settings.json',dict(robots=list(ARMS),conditions=list(CONDITIONS),methods=list(METHODS),per_robot_trials=100,
        training_gate_pct=85,simulation='MuJoCo 3.17.0 rigid fruit',placement_method='AABB of physical training-source centers in desk-marker coordinates',
        bounds=bounds,tests=tests,training=read(OLD/'training.json'),
        pose_rule='Independently for each object at each update: valid front RGB-D, otherwise valid side RGB-D, otherwise missing. Three-channel RGB images enter the vision backbone.',
        vision_masks_px={'small':[34,24],'large':[68,48],'front_resolution':[320,180]},
        settings={'free':'Frozen checkpoint trained with a free gripper, tested on four unseen arm embodiments.','four':'Frozen checkpoint trained jointly on all four test embodiments, equally represented within each split.'},
        real_capture_splits={'lemon':[49,1,0],'red':[40,5,5],'stack':[44,2,3],'drawer':[15,1,1]}))
if __name__=='__main__':main()
