#!/usr/bin/env python3
"""Losslessly adapt one completed schema-2 HDF5 capture to frame NPZ files."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile
import zlib

import h5py
import numpy as np


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def signature(path):
    status = Path(path).stat()
    return status.st_size, status.st_mtime_ns


def text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def update_record_digest(hasher, record):
    encoded = record.encode('utf-8')
    hasher.update(len(encoded).to_bytes(8, 'big'))
    hasher.update(encoded)


def validate_store(store):
    if int(store.attrs.get('schema_version', -1)) != 2:
        raise ValueError('Only schema-2 HDF5 captures are supported')
    metadata_text = text(store.attrs['metadata_json'])
    metadata = json.loads(metadata_text)
    if not isinstance(metadata, dict) or metadata.get('status') != 'completed' or metadata.get('error') is not None:
        raise ValueError('Source capture must be completed without an error')
    if metadata.get('schema_version') != 2:
        raise ValueError('Capture metadata must declare schema_version 2')
    if 'hdf5_conversion' in metadata:
        raise ValueError('Source metadata already contains an hdf5_conversion field')
    records, data = store['frames'], store['data']
    if not isinstance(records, h5py.Dataset) or records.ndim != 1 or not isinstance(data, h5py.Group) or not len(data):
        raise ValueError('Source requires a one-dimensional frames dataset and nonempty data group')
    count = int(store.attrs.get('committed_frames', -1))
    if count <= 0 or count != len(records) or count != metadata.get('saved_pairs'):
        raise ValueError('Committed, recorded and metadata frame counts differ or are empty')
    for key, dataset in data.items():
        if not isinstance(dataset, h5py.Dataset) or dataset.ndim < 1 or dataset.shape[0] != count:
            raise ValueError('Frame count differs for data field ' + key)
        if dataset.dtype.hasobject or dataset.dtype.kind in ('O', 'V'):
            raise ValueError('Data fields must be non-object numeric arrays: ' + key)
    return metadata, metadata_text, count


def verified_frame(arrays, destination, passes, attempts, failures):
    original = {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in arrays.items()}
    errors = []
    for attempt in range(1, attempts + 1):
        temporary = destination.with_name(destination.stem + '.partial.npz')
        try:
            np.savez_compressed(temporary, **arrays)
            for verification in range(passes):
                with np.load(temporary, allow_pickle=False) as restored:
                    if set(restored.files) != set(arrays):
                        raise RuntimeError('Converted frame fields differ from source')
                    for key, expected in arrays.items():
                        actual = restored[key]
                        if (actual.shape != expected.shape or actual.dtype != expected.dtype
                                or actual.tobytes() != expected.tobytes()):
                            raise RuntimeError('Lossless frame verification failed: ' + key)
            if any(hashlib.sha256(value.tobytes()).hexdigest() != original[key]
                   for key, value in arrays.items()):
                raise RuntimeError('Input array changed during compression')
            temporary.replace(destination)
            return dict(attempts=attempt, successful_reload_passes=passes, errors=errors)
        except (zipfile.BadZipFile, zlib.error, RuntimeError) as error:
            failures.mkdir(parents=True, exist_ok=True)
            saved = failures / (destination.stem + f'.attempt_{attempt}.npz')
            if temporary.exists():
                temporary.replace(saved)
            errors.append(dict(attempt=attempt, error=repr(error), retained_file=str(saved)))
            write_json(failures / (destination.stem + '.json'), errors)
            if attempt == attempts:
                raise RuntimeError('Frame failed all verified write attempts: ' + str(destination)) from error


def convert(source_episode, output, verification_passes=1, verification_attempts=1, verify_source_hash=False):
    source_episode, output = Path(source_episode).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Choose a new conversion output directory')
    if output == source_episode or source_episode in output.parents:
        raise ValueError('Conversion output must be outside the source episode')
    source = source_episode / 'episode.hdf5'
    original_signature = signature(source)
    source_sha = digest(source)
    if verify_source_hash and digest(source) != source_sha:
        raise RuntimeError('Source HDF5 repeated hash differs before conversion')
    if signature(source) != original_signature:
        raise RuntimeError('Source HDF5 changed while hashing')
    record_hasher = hashlib.sha256()
    frame_reports, output_records = [], []
    with h5py.File(source, 'r') as store:
        metadata, metadata_text, count = validate_store(store)
        output.mkdir(parents=True, exist_ok=False)
        (output / 'frames').mkdir()
        previous_index = None
        for row in range(count):
            record_text = text(store['frames'][row])
            record = json.loads(record_text)
            if not isinstance(record, dict) or not isinstance(record.get('index'), int):
                raise ValueError('Frame records must be objects with integer source indices')
            if previous_index is not None and record['index'] <= previous_index:
                raise ValueError('Source frame indices must increase strictly')
            previous_index = record['index']
            if 'file' in record:
                raise ValueError('Schema-2 source frame record unexpectedly contains file')
            update_record_digest(record_hasher, record_text)
            arrays = {key: dataset[row] for key, dataset in store['data'].items()}
            if verify_source_hash:
                for key, dataset in store['data'].items():
                    if dataset[row].tobytes() != arrays[key].tobytes():
                        raise RuntimeError('Repeated source array read differs: ' + key)
            filename = f'frames/{row:06d}.npz'
            destination = output / filename
            verification = verified_frame(arrays, destination, verification_passes, verification_attempts,
                                          output / 'verification_failures')
            converted_record = dict(record, file=filename)
            output_records.append(json.dumps(converted_record, ensure_ascii=False, allow_nan=False))
            frame_reports.append(dict(row=row, frame_index=record['index'], file=filename,
                bytes=destination.stat().st_size, sha256=digest(destination),
                source_record_sha256=hashlib.sha256(record_text.encode('utf-8')).hexdigest(),
                all_arrays_bitwise_equal=True, verification=verification))
        datasets = {key: dict(shape=list(dataset.shape), dtype=dataset.dtype.str,
                              compression=dataset.compression) for key, dataset in store['data'].items()}
    if signature(source) != original_signature:
        raise RuntimeError('Source HDF5 changed during conversion; partial output retained')
    if verify_source_hash and digest(source) != source_sha:
        raise RuntimeError('Source HDF5 hash differs after conversion; partial output retained')
    conversion = dict(source_format='schema-2 HDF5', source_file=str(source), source_sha256=source_sha,
                      output_format='metadata.json + frames.jsonl + lossless compressed frame NPZ',
                      values_changed=False, videos_copied=False)
    converted_metadata = deepcopy(metadata)
    converted_metadata['hdf5_conversion'] = conversion
    write_json(output / 'metadata.json', converted_metadata)
    (output / 'frames.jsonl').write_text(''.join(record + '\n' for record in output_records))
    report = dict(status='passed', schema_version=1, source_schema_version=2,
        source_episode=str(source_episode), source_file=str(source), source_sha256=source_sha,
        source_bytes=original_signature[0], source_mtime_ns=original_signature[1], source_unchanged=True,
        source_metadata_json_sha256=hashlib.sha256(metadata_text.encode('utf-8')).hexdigest(),
        source_metadata=metadata, source_records_length_prefixed_sha256=record_hasher.hexdigest(),
        output_metadata_sha256=digest(output / 'metadata.json'),
        output_records_sha256=digest(output / 'frames.jsonl'), frames=count, datasets=datasets,
        lossless_frame_verification='all fields dtype, shape and array bytes checked after NPZ reload',
        all_frames_bitwise_equal=True, files=frame_reports,
        verification_passes=verification_passes, verification_attempt_limit=verification_attempts,
        source_arrays_reread=verify_source_hash, source_hash_rechecked=verify_source_hash,
        code_sha256=digest(Path(__file__)), completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / 'conversion_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verification-passes', type=int, default=1)
    parser.add_argument('--verification-attempts', type=int, default=1)
    parser.add_argument('--verify-source-hash', action='store_true')
    args = parser.parse_args()
    if args.verification_passes < 1 or not 1 <= args.verification_attempts <= 3:
        parser.error('Require positive verification passes and 1–3 attempts')
    result = convert(args.source_episode, args.output, args.verification_passes,
                     args.verification_attempts, args.verify_source_hash)
    print(json.dumps({key: result[key] for key in ('status', 'frames', 'source_sha256',
                                                  'source_unchanged', 'all_frames_bitwise_equal')}, indent=2))


if __name__ == '__main__':
    main()
