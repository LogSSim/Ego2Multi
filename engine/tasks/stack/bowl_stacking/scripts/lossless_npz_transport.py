#!/usr/bin/env python3
"""Reversible NPZ byte transform for lossless transport before compression.

Only array payload bytes change. ZIP local headers, NPY headers, central
directory, original CRCs, and all other bytes retain their offsets and values.
The transformed ZIP is a transport representation: decode it before opening
with np.load or checking its original CRCs. No format marker is inserted, so
the caller must explicitly apply encode once and decode once.

Non-ZIP bytes and ZIP archives that are not entirely .npy members pass through.
Unsupported NPZ layouts raise UnsupportedNPZ before modifying any bytes.
"""
from __future__ import annotations
from dataclasses import dataclass
import io
import struct
import sys
import zipfile
import numpy as np


class UnsupportedNPZ(ValueError):
    """The archive is NPZ-like but cannot use this transform safely."""


@dataclass(frozen=True)
class Payload:
    member: str
    offset: int
    size: int
    shape: tuple[int, ...]
    itemsize: int


def _payloads(data: bytes) -> list[Payload] | None:
    if not data.startswith(b'PK\x03\x04'):
        return None
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise UnsupportedNPZ('Invalid or truncated ZIP input') from exc
    with archive:
        infos = archive.infolist()
        if not infos or any(not info.filename.endswith('.npy') or info.is_dir() for info in infos):
            return None
        payloads = []
        occupied = []
        for info in infos:
            if info.compress_type != zipfile.ZIP_STORED:
                raise UnsupportedNPZ(f'{info.filename}: ZIP_STORED is required')
            if info.flag_bits & 1:
                raise UnsupportedNPZ(f'{info.filename}: encrypted ZIP is unsupported')
            if info.header_offset < 0 or info.header_offset + 30 > len(data):
                raise UnsupportedNPZ(f'{info.filename}: invalid local header offset')
            local = info.header_offset
            if data[local:local + 4] != b'PK\x03\x04':
                raise UnsupportedNPZ(f'{info.filename}: invalid local ZIP header')
            method = struct.unpack_from('<H', data, local + 8)[0]
            if method != zipfile.ZIP_STORED:
                raise UnsupportedNPZ(f'{info.filename}: local ZIP compression differs')
            name_length, extra_length = struct.unpack_from('<HH', data, local + 26)
            member_start = local + 30 + name_length + extra_length
            member_end = member_start + info.file_size
            if member_start < 0 or member_end > archive.start_dir or info.compress_size != info.file_size:
                raise UnsupportedNPZ(f'{info.filename}: invalid stored-member extent')
            stream = io.BytesIO(data[member_start:member_end])
            try:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0): reader = np.lib.format.read_array_header_1_0
                elif version == (2, 0): reader = np.lib.format.read_array_header_2_0
                else: raise UnsupportedNPZ(f'{info.filename}: unsupported NPY version {version}')
                shape, fortran_order, dtype = reader(stream)
            except UnsupportedNPZ:
                raise
            except Exception as exc:
                raise UnsupportedNPZ(f'{info.filename}: invalid NPY header') from exc
            if fortran_order:
                raise UnsupportedNPZ(f'{info.filename}: Fortran-order arrays are unsupported')
            if dtype.fields is not None or dtype.subdtype is not None or dtype.kind not in 'uif' or dtype.itemsize not in (1, 2, 4):
                raise UnsupportedNPZ(f'{info.filename}: unsupported dtype {dtype}')
            if dtype.itemsize > 1 and (dtype.byteorder == '>' or (dtype.byteorder == '=' and sys.byteorder != 'little')):
                raise UnsupportedNPZ(f'{info.filename}: big-endian arrays are unsupported')
            if len(shape) not in (2, 3) or (len(shape) == 3 and dtype.itemsize != 1):
                raise UnsupportedNPZ(f'{info.filename}: expected 2D depth or 3D byte color array')
            if any(not isinstance(dim, int) or dim < 0 for dim in shape):
                raise UnsupportedNPZ(f'{info.filename}: invalid array shape')
            size = dtype.itemsize
            for dim in shape: size *= dim
            offset = member_start + stream.tell()
            if offset + size != member_end:
                raise UnsupportedNPZ(f'{info.filename}: NPY payload length mismatch')
            occupied.append((member_start, member_end))
            payloads.append(Payload(info.filename, offset, size, tuple(shape), dtype.itemsize))
        occupied.sort()
        if any(a[1] > b[0] for a, b in zip(occupied, occupied[1:])):
            raise UnsupportedNPZ('Overlapping ZIP members')
        return payloads


def _transform(data: bytes, *, inverse: bool) -> bytes:
    if not isinstance(data, bytes):
        raise TypeError('data must be bytes')
    payloads = _payloads(data)
    if payloads is None:
        return data
    result = bytearray(data)
    for item in payloads:
        start, end = item.offset, item.offset + item.size
        raw = data[start:end]
        dtype = np.dtype(f'<u{item.itemsize}')
        if inverse:
            if item.itemsize > 1:
                raw = np.frombuffer(raw, dtype=np.uint8).reshape(item.itemsize, -1).T.copy().tobytes()
            values = np.frombuffer(raw, dtype=dtype).reshape(item.shape)
            # Unsigned accumulation and cast reproduce modular addition exactly.
            restored = np.cumsum(values, axis=1, dtype=np.uint64).astype(dtype)
            result[start:end] = restored.tobytes()
        else:
            values = np.frombuffer(raw, dtype=dtype).reshape(item.shape)
            predicted = values.copy()
            predicted[:, 1:] = values[:, 1:] - values[:, :-1]
            raw = predicted.tobytes()
            if item.itemsize > 1:
                raw = np.frombuffer(raw, dtype=np.uint8).reshape(-1, item.itemsize).T.copy().tobytes()
            result[start:end] = raw
    return bytes(result)


def encode_transform(data: bytes) -> bytes:
    """Apply horizontal modular prediction and depth byte shuffle once."""
    return _transform(data, inverse=False)


def decode_transform(data: bytes) -> bytes:
    """Invert encode_transform and restore the exact original NPZ bytes."""
    return _transform(data, inverse=True)


__all__ = ['UnsupportedNPZ', 'encode_transform', 'decode_transform']
