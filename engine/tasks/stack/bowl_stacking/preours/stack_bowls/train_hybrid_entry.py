"""Use the original RGB/RGB-D trainer with the stack bowls marker baseline."""
import argparse
from pathlib import Path
import sys

from geometry import ROOT

sys.path[:0]=[str(ROOT/'preours/two_head_marker_ict'),str(ROOT/'preprocess')]
import train_hybrid

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('init',type=Path)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--profile',choices=('ours_rgb','ours_rgbd'),required=True)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--batch',type=int,default=64)
    args=p.parse_args()
    train_hybrid.INIT=args.init
    args.out.mkdir(parents=True,exist_ok=True)
    train_hybrid.main(args)
