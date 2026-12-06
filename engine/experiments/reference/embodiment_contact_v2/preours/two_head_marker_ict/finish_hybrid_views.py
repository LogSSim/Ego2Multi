"""Apply the frozen 1118 LaMa to compact pairs and merge lossless pixel deltas."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def pack(source, out, name):
    import h5py
    path = out/(name+".npz")
    with h5py.File(source/(name+".h5")) as f:
        raw = f["compact_rgb"][:]
        # Static synthetic background is identical across successive frames.
        raw[1:] = np.bitwise_xor(raw[1:], raw[:-1])
        rows = f["rows"][:]
        with path.with_suffix(".partial").open("wb") as stream:
            np.savez_compressed(stream, rgb_temporal_xor=raw, body=f["body_masks"][:], K=f["K"][:],
                                hand=f["T_marker_grasp"][:][rows], grasp=f["grasp_state"][:][rows],
                                cameras=f["T_marker_cameras"][:], rows=rows)
    path.with_suffix(".partial").replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_lama(model):
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root/"preprocess"), str(root/"preours/ego_scene_v1")]
    import onnxruntime as ort
    from EmbodimentCleanRGB import CleanImageEngine, CleanRGBConfig
    if sha(model) != "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6":
        raise ValueError("Different LaMa weights from the original HEAD pipeline")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
    eng = CleanImageEngine.__new__(CleanImageEngine)
    eng.config = CleanRGBConfig()
    eng.inpainter = ort.InferenceSession(str(model), sess_options=opts, providers=[
        ("CUDAExecutionProvider", {"device_id":0,"use_tf32":0,"gpu_mem_limit":3*1024**3,"cudnn_conv_algo_search":"HEURISTIC"}),
        "CPUExecutionProvider"])
    if "CUDAExecutionProvider" not in eng.inpainter.get_providers():
        raise RuntimeError("LaMa needs the CUDA provider")
    eng.inpainter.disable_fallback()
    return eng


def inpaint(source, out, names, model):
    import cv2
    eng = load_lama(model)
    from hybrid_views import clean_view
    cv2.setNumThreads(1)
    for name in names:
        packet = source/(name+".npz")
        dest = out/(name+".npz")
        if dest.exists():
            with np.load(dest) as existing:
                if str(existing["packet_sha256"]) != sha(packet):
                    raise ValueError(f"Stale inpainting result for {name}")
            continue
        with np.load(packet) as f:
            rgb = np.bitwise_xor.accumulate(f["rgb_temporal_xor"], axis=0)
            masks, K, hand, grasp, cams = (f[k] for k in ("body","K","hand","grasp","cameras"))
            delta = np.empty_like(rgb)
            for j in range(len(rgb)):
                for v in range(2):
                    clean, _, _ = clean_view(rgb[j,v], None, masks[j,v], hand[j], grasp[j], cams[j,v], K[v], eng)
                    delta[j,v] = np.bitwise_xor(clean, rgb[j,v])
            with dest.with_suffix(".partial").open("wb") as stream:
                np.savez_compressed(stream, rgb_xor=delta, rows=f["rows"], packet_sha256=sha(packet))
        dest.with_suffix(".partial").replace(dest)
        print(f"1118 LaMa complete {name}", flush=True)


def merge(source, out, name, deltas, packets):
    import h5py
    dest = out/(name+".h5")
    with h5py.File(source/(name+".h5")) as f, np.load(deltas/(name+".npz")) as correction:
        if str(correction["packet_sha256"]) != sha(packets/(name+".npz")):
            raise ValueError(f"Wrong source packet for {name}")
        np.testing.assert_array_equal(f["rows"][:], correction["rows"])
        clean = np.bitwise_xor(f["compact_rgb"][:], correction["rgb_xor"])
        with h5py.File(dest.with_suffix(".partial"), "w") as g:
            for k in f:
                if k not in {"body_masks", "compact_rgb"}:
                    f.copy(k, g)
            g.create_dataset("rgb", data=clean, chunks=(1,2,180,320,3), compression="lzf")
            g.attrs.update(f.attrs)
            g.attrs["packet_sha256"] = str(correction["packet_sha256"])
            g.attrs["visual_delta_sha256"] = sha(deltas/(name+".npz"))
        dest.with_suffix(".partial").replace(dest)
        with np.load(source/"heldout_source.npz") as fixture:
            if str(fixture["episode"]) == name:
                value = {k:fixture[k] for k in fixture.files if k != "rgb_prepared"}
                np.savez_compressed(out/"heldout_source.npz", **value, rgb_prepared=clean[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("pack", "inpaint", "merge"))
    for k in ("source","out","model","deltas","packets"):
        p.add_argument("--"+k, type=Path, required=k in ("source","out"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--episode", action="append")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pattern = "episode*.npz" if args.action == "inpaint" else "episode*.h5"
    names = args.episode or [x.stem for x in sorted(args.source.glob(pattern))]
    if not names or (not args.episode and len(names) != 50):
        raise ValueError(f"Expected 50 recordings, got {len(names)}")
    if args.action == "inpaint":
        inpaint(args.source, args.out, names, args.model)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        if args.action == "pack":
            jobs = [pool.submit(pack, args.source, args.out, name) for name in names]
        else:
            jobs = [pool.submit(merge, args.source, args.out, name, args.deltas, args.packets) for name in names]
        for job in jobs:
            job.result()
    if args.action == "merge" and not args.episode:
        manifest = json.loads((args.source/"manifest.json").read_text())
        manifest["shard_sha256"] = {name: sha(args.out/(name+".h5")) for name in names}
        path = args.out/"manifest.json"
        path.with_suffix(".partial").write_text(json.dumps(manifest, indent=2)+"\n")
        path.with_suffix(".partial").replace(path)


if __name__ == "__main__":
    main()
