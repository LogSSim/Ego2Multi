"""Isolate LaMa CUDA from PyTorch's segmentation process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

WIDTH,HEIGHT=320,180
PIXELS=WIDTH*HEIGHT


class LaMaProcess:
    def __init__(self, cache):
        self.child=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"--cache",str(cache)],
                                    stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        line=self.child.stdout.readline()
        if not line:
            raise RuntimeError(f"LaMa worker exited before readiness: {self.child.wait()}")
        self.info=json.loads(line)
        if "CUDAExecutionProvider" not in self.info["providers"]:
            raise RuntimeError("LaMa worker could not initialize CUDA")

    def get_providers(self):
        return self.info["providers"]

    def inpaint(self,rgb,mask,protection):
        if rgb.shape!=(HEIGHT,WIDTH,3) or mask.shape!=rgb.shape[:2] or protection.shape!=mask.shape:
            raise ValueError("LaMa image or masks have an unexpected shape")
        self.child.stdin.write(rgb.tobytes()+mask.tobytes()+protection.tobytes())
        self.child.stdin.flush()
        out=self.child.stdout.read(4*PIXELS)
        if len(out)!=4*PIXELS:
            raise RuntimeError(f"LaMa worker exited while processing an RGB frame: {self.child.wait()}")
        values=np.frombuffer(out,np.uint8)
        return values[:3*PIXELS].reshape(HEIGHT,WIDTH,3),values[3*PIXELS:].reshape(HEIGHT,WIDTH)

    def close(self):
        if self.child.stdin and not self.child.stdin.closed:
            self.child.stdin.close()
        try:
            self.child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.child.terminate()
            self.child.wait(timeout=10)
        if self.child.stdout and not self.child.stdout.closed:
            self.child.stdout.close()


def serve(cache):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from clean_observations import CONFIG
    from preprocess.EmbodimentCleanRGB import CleanImageEngine, sha256

    file=hf_hub_download(CONFIG.lama_repo_id,CONFIG.lama_filename,cache_dir=str(cache),local_files_only=True)
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    providers=[("CUDAExecutionProvider",dict(device_id=0,cudnn_conv_algo_search="HEURISTIC",
                                             gpu_mem_limit=4*1024**3,use_tf32=0)),"CPUExecutionProvider"]
    engine=object.__new__(CleanImageEngine)
    engine.config=CONFIG
    engine.inpainter=ort.InferenceSession(file,sess_options=options,providers=providers)
    engine.inpainter.disable_fallback()
    active=engine.inpainter.get_providers()
    if "CUDAExecutionProvider" not in active:
        raise RuntimeError("LaMa CUDA is unavailable")
    print(json.dumps(dict(providers=active,model_sha256=sha256(file))),flush=True)
    src,dst=sys.stdin.buffer,sys.stdout.buffer
    while True:
        packet=src.read(5*PIXELS)
        if not packet:
            break
        if len(packet)!=5*PIXELS:
            raise ValueError("Short LaMa image packet")
        raw=np.frombuffer(packet,np.uint8)
        rgb=raw[:3*PIXELS].reshape(HEIGHT,WIDTH,3)
        mask=raw[3*PIXELS:4*PIXELS].reshape(HEIGHT,WIDTH)
        protection=raw[4*PIXELS:].reshape(HEIGHT,WIDTH)
        clean,expanded=engine.inpaint(rgb,mask,protection)
        dst.write(clean.tobytes()+expanded.tobytes())
        dst.flush()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,required=True)
    args=parser.parse_args()
    serve(args.cache)
