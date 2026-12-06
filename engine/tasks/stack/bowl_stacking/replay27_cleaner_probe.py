import sys

import h5py

from prepare_stack_bowls_replay27 import SOURCE,OUTPUT,RGB_CONFIG,CleanImageEngine,load

name=load(OUTPUT/'selection.json')['split']['train'][0]
with h5py.File(SOURCE/'observations'/f'{name}.h5','r') as source:
    rgb=source['rgb_raw'][80]
engine=CleanImageEngine.from_default(config=RGB_CONFIG,cache_dir=SOURCE/'perception/hub',threads=2)
print('initialized',engine.contract['runtime'],flush=True)
if len(sys.argv)>1:
    engine.inpainter.set_providers(['CPUExecutionProvider'])
    print('using',engine.inpainter.get_providers(),flush=True)
mask,_=engine.segment(rgb,'human')
print('segmented',int((mask>0).sum()),flush=True)
protected,_=engine.segment(rgb,'human',protect_objects=True,reuse_image_embedding=bool(mask.any()))
print('protected',flush=True)
image,_=engine.inpaint(rgb,mask,protected)
print('inpainted',image.shape,flush=True)
