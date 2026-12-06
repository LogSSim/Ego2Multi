"""Replay the unchanged inference graph only after bit-exact comparisons on actual policy inputs."""
import os
from pathlib import Path
import torch
from settings import OUT
def attach(model,force=False):
    if not (force or os.getenv('HUMANEGO_TEST_GRAPH')=='1' or (OUT/'enable_graph').is_file()):return
    eager=model.forward;cache={}
    def same(expected,actual):
        return all((not isinstance(v,torch.Tensor)) or torch.allclose(v,actual[k],atol=0,rtol=0,equal_nan=True) for k,v in expected.items())
    def forward(**args):
        signature=tuple((k,tuple(x.shape),x.dtype,tuple(x.stride())) if isinstance(x,torch.Tensor) else (k,x) for k,x in args.items())
        if signature not in cache:
            ref=eager(**args)
            try:
                static={k:x.clone(memory_format=torch.preserve_format) if isinstance(x,torch.Tensor) else x for k,x in args.items()}
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):eager(**static)
                torch.cuda.current_stream().wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):values=eager(**static)
                graph.replay()
                if not same(ref,values):raise ValueError('Captured output differs from reference')
                cache[signature]=[static,graph,values,1]
                print('graph capture exact',[(k,tuple(v.shape)) for k,v in args.items() if isinstance(v,torch.Tensor)],flush=True)
            except (RuntimeError,ValueError) as exc:
                cache[signature]=None
                print('using ordinary forward',str(exc),flush=True)
            return ref
        pack=cache[signature]
        if pack is None:return eager(**args)
        static,graph,values,checks=pack
        for k,v in args.items():
            if isinstance(v,torch.Tensor):static[k].copy_(v)
        graph.replay()
        if checks<3:
            ref=eager(**args)
            if not same(ref,values):
                cache[signature]=None
                print('using ordinary forward after distinct input',flush=True)
                return ref
            pack[3]+=1
        return values
    model.forward=forward
