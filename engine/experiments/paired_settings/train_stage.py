"""Prepare matched policy windows or fit a fresh checkpoint for one task and setting."""
from pathlib import Path
import sys
from settings import CODE,META,OLD,OUT,base,read,write,ARMS
def main():
    task,setting,stage=sys.argv[1:4]
    folder=base(task,setting)
    model=OUT/task/setting
    if stage=='pack':
        import preprocess
        preprocess.__path__.append(str(CODE.parent/'repo/preprocess'))
        import prepare_paired_humanego as pack
        src=folder/'marker'
        if task=='red':
            from red_data import source
            src=source(setting)
        cfg=dict(read(OLD/'stack_blocks/humanego_recipe.json'),task='paired',paired_task=task,setting=setting,
                 batch_size=32 if task=='drawer' else 64,source=str(src),packed_data=str(folder/'paper'))
        write(folder/'paper_recipe.json',cfg)
        pack.prepare(cfg,int(sys.argv[4]) if len(sys.argv)>4 else 8)
    elif stage=='paper':
        from matched_humanego_replay import train
        train(read(folder/'paper_recipe.json'),48,model/'paper')
    else:
        import train_embodiment_camera as train
        if setting=='free':
            train.ARM_NAMES=('free_gripper',)
            train.EMBODIMENT_CONDITIONING='free_gripper_one_hot_v1'
        else:
            assert train.ARM_NAMES==ARMS
        sys.argv=['train','--data',str(folder/'marker'),'--out',str(model/'marker'),'--epochs','48','--batch','32' if task=='drawer' else '64','--scratch-metadata',str(META)]
        train.main()

if __name__=='__main__': main()
