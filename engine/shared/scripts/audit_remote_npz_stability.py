#!/usr/bin/env python3
"""Read-only repeat checks of failure archives and in-memory NumPy codecs."""
from pathlib import Path
import hashlib
import io
import json
import os
import zipfile
import numpy as np
import h5py


def emit(kind, **values):
    print(json.dumps(dict(kind=kind, **values)), flush=True)


root = Path("/home/operator/Ego/Process_Ego/1110_lemon")
processing = root / "repo/our_data/1110_lemon_processed/processing"
bad_path = None
for converted in processing.glob("shard_*/episodes/*/converted/*"):
    if (converted / "conversion_report.json").is_file():
        continue
    files = sorted((converted / "frames").glob("*.npz"))
    if not files:
        continue
    path = files[-1]
    blob = path.read_bytes()
    for attempt in range(3):
        try:
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                bad = archive.testzip()
            error = None
        except Exception as exception:
            bad, error = None, repr(exception)
        emit("last_npz_repeat", path=str(path), attempt=attempt, bytes_sha256=hashlib.sha256(blob).hexdigest(),
             first_bad=bad, error=error)
        if bad or error:
            bad_path = bad_path or path

if bad_path is not None:
    source = Path("/home/operator/Ego/collect_data/policy_data/1110-lemon") / bad_path.parents[1].name / "episode.hdf5"
    row = int(bad_path.stem)
    emit("numpy_runtime", numpy=np.__version__, h5py=h5py.__version__, source=str(source), row=row)
    with h5py.File(source, "r") as store:
        arrays = {key: dataset[row] for key, dataset in store["data"].items()}
        expected = {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in arrays.items()}
        for attempt in range(100):
            if attempt == 0:
                allowed_cores = os.sched_getaffinity(0)
            core = [None, 0, 8, 16, 24][attempt // 20]
            os.sched_setaffinity(0, allowed_cores if core is None else {core})
            repeated = {key: hashlib.sha256(dataset[row].tobytes()).hexdigest() for key, dataset in store["data"].items()}
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            payload = buffer.getvalue()
            try:
                with np.load(io.BytesIO(payload), allow_pickle=False) as restored:
                    observed = {key: hashlib.sha256(restored[key].tobytes()).hexdigest() for key in arrays}
                error = None
            except Exception as exception:
                observed, error = {}, repr(exception)
            emit("memory_numpy", attempt=attempt, core=core, hdf5_reread_equal=repeated == expected,
                 buffer_hash=hashlib.sha256(payload).hexdigest(), roundtrip_equal=observed == expected,
                 input_unchanged={key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in arrays.items()} == expected,
                 error=error)
