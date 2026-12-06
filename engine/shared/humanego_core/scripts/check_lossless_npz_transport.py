#!/usr/bin/env python3
"""Meaningful exact-byte roundtrip and rejection checks for NPZ transport."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from lossless_npz_transport import UnsupportedNPZ, encode_transform, decode_transform, _payloads


def make_npz(compressed=False, **arrays):
    out = io.BytesIO()
    (np.savez_compressed if compressed else np.savez)(out, **arrays)
    return out.getvalue()


def test():
    rng = np.random.default_rng(20261014)
    rgb = rng.integers(0, 256, (17, 29, 3), dtype=np.uint8)
    depth16 = rng.integers(0, 65536, (17, 29), dtype=np.uint16)
    floatbits = rng.integers(0, 2**32, (17, 29), dtype=np.uint32)
    floatbits[0, :10] = [0x7fc00000, 0x7fc00001, 0x7fa00001, 0xffc12345, 0x7f800000, 0xff800000, 0x00000000, 0x80000000, 0x00000001, 0x7f7fffff]
    checks = []
    cases = {'random_rgb_depth16_float32_special_bits': make_npz(rgb=rgb, depth_raw=depth16, depth_m=floatbits.view(np.float32)),
             'width_one': make_npz(rgb=rgb[:, :1], depth=depth16[:, :1]),
             'zero_width': make_npz(rgb=rgb[:, :0], depth=depth16[:, :0]),
             'one_row': make_npz(rgb=rgb[:1], depth=floatbits[:1].view(np.float32)),
             'signed_bits': make_npz(image=rgb.view(np.int8), depth=depth16.view(np.int16))}
    for name, raw in cases.items():
        encoded = encode_transform(raw); restored = decode_transform(encoded)
        assert len(encoded) == len(raw) and restored == raw
        mask = np.zeros(len(raw), dtype=bool)
        for payload in _payloads(raw): mask[payload.offset:payload.offset + payload.size] = True
        a = np.frombuffer(raw, np.uint8); b = np.frombuffer(encoded, np.uint8)
        assert np.array_equal(a[~mask], b[~mask])
        with zipfile.ZipFile(io.BytesIO(restored)) as archive: assert archive.testzip() is None
        checks.append({'case': name, 'bytes': len(raw), 'original_sha256': hashlib.sha256(raw).hexdigest(), 'roundtrip_exact': True,
                       'all_headers_crc_directory_and_nonpayload_unchanged': True})
    rejects = {'big_endian_uint16': make_npz(depth=depth16.astype('>u2')),
               'big_endian_float32': make_npz(depth=floatbits.view(np.float32).astype('>f4')),
               'fortran': make_npz(depth=np.asfortranarray(depth16)),
               'compressed_zip': make_npz(compressed=True, rgb=rgb),
               'object_array': make_npz(depth=np.array([[None]], dtype=object)),
               'float64': make_npz(depth=np.ones((2, 2), dtype=np.float64)),
               'scalar': make_npz(depth=np.array(1, dtype=np.uint16)),
               'truncated_zip': cases['random_rgb_depth16_float32_special_bits'][:-20]}
    for name, raw in rejects.items():
        for fn in (encode_transform, decode_transform):
            try: fn(raw)
            except UnsupportedNPZ: pass
            else: raise AssertionError(f'{name} accepted by {fn.__name__}')
        checks.append({'case': name, 'encode_and_decode_rejected': True})
    plainzip = io.BytesIO()
    with zipfile.ZipFile(plainzip, 'w') as archive: archive.writestr('metadata.json', '{"ok":true}')
    for name, raw in {'json': b'{"ok":true}', 'empty': b'', 'non_npz_zip': plainzip.getvalue()}.items():
        assert encode_transform(raw) is raw and decode_transform(raw) is raw
        checks.append({'case': name, 'passthrough_exact': True})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(); checks = test()
    for path in args.source:
        source = path.read_bytes(); encoded = encode_transform(source); restored = decode_transform(encoded)
        assert source == restored
        with zipfile.ZipFile(io.BytesIO(restored)) as archive: assert archive.testzip() is None
        checks.append({'case': str(path), 'bytes': len(source), 'roundtrip_exact': True, 'original_sha256': hashlib.sha256(source).hexdigest()})
    result = {'status': 'passed', 'checks': checks, 'count': len(checks)}
    if args.output: args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
