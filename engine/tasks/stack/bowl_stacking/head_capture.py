"""Stage only the native HEAD observations and verify them across transport."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time

import h5py
import numpy as np

ROLES = ('head_left_rgb', 'head_right_rgb', 'head_depth_m')
VIDEOS = ('head_left_rgb.mp4', 'head_right_rgb.mp4')
SOURCE = Path('/home/operator/Ego/collect_data/policy_data/stack_bowls')


def json_digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def source_info(h5, name):
    metadata = json.loads(h5.attrs['metadata_json'])
    count = int(h5.attrs['committed_frames'])
    if (metadata['status'] != 'completed' or metadata.get('error') is not None
            or metadata['session_id'] != name or metadata['schema_version'] != 2
            or metadata['saved_pairs'] != count or len(h5['frames']) != count):
        raise ValueError(f'Source recording incomplete: {name}')
    camera = metadata['cameras']['head']
    if any(not camera[eye]['rectified'] for eye in ('left', 'right')):
        raise ValueError('Expected rectified HEAD stereo')
    w, h = camera['left']['image_size']
    for key in ROLES:
        item = h5['data'][key]
        shape = (count, h, w) if key.endswith('depth_m') else (count, h, w, 3)
        dtype = np.dtype('<f4' if key.endswith('depth_m') else 'u1')
        if item.shape != shape or item.dtype != dtype:
            raise ValueError(f'Unexpected schema in {name}/{key}: {item.shape} {item.dtype}')
    return metadata, count, (w, h)


def head_metadata(original, source):
    meta = {key: original[key] for key in (
        'schema_version', 'session_id', 'status', 'created_utc', 'saved_pairs',
        'color_order', 'coordinate_system', 'ended_utc', 'elapsed_seconds',
        'error', 'video_fps', 'saved_utc', 'timestamp_note',
    )}
    meta['cameras'] = {'head': original['cameras']['head']}
    meta['settings'] = dict(camera='head', **{key: original['settings'][key] for key in
                            ('zed_resolution', 'fps', 'zed_depth_mode')})
    meta['videos'] = {key.removesuffix('.mp4'): key for key in VIDEOS}
    meta['source_capture'] = str(source)
    return meta


def inventory():
    base = SOURCE.resolve()
    found = []
    for folder in sorted(base.glob('episode_20261130_*')):
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f'Unexpected capture path {folder}')
        source = folder / 'episode.hdf5'
        signature = source.stat()
        with h5py.File(source, 'r') as f:
            meta, count, size = source_info(f, folder.name)
            first = json.loads(f['frames'][0])['head']['image_timestamp_ns']
            last = json.loads(f['frames'][-1])['head']['image_timestamp_ns']
        found.append(dict(name=folder.name, frames=count, camera=meta['cameras']['head'],
                          source_bytes=signature.st_size, source_mtime_ns=signature.st_mtime_ns,
                          first_head_timestamp_ns=first, last_head_timestamp_ns=last))
    print(json.dumps(dict(source=str(base), episodes=found), ensure_ascii=False, indent=2))


def ffmpeg_base():
    return ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin']


def encode_array(field, out, dims):
    is_depth = field.ndim == 3
    pixel = 'bgra' if is_depth else 'rgb24'
    codec = (['-c:v', 'ffv1', '-level', '3', '-coder', '1', '-context', '1',
              '-slicecrc', '1', '-slices', '4'] if is_depth
             else ['-c:v', 'libx264rgb', '-qp', '0', '-preset', 'veryfast', '-pix_fmt', 'rgb24'])
    argv = ffmpeg_base() + [
        '-f', 'rawvideo', '-pixel_format', pixel, '-video_size', f'{dims[0]}x{dims[1]}',
        '-framerate', '15', '-i', 'pipe:0', '-an', '-threads', '2', *codec, str(out)]
    digest = hashlib.sha256()
    with subprocess.Popen(argv, stdin=subprocess.PIPE) as encoder:
        try:
            for idx in range(len(field)):
                frame = field[idx]
                buf = memoryview(frame).cast('B')
                digest.update(buf)
                encoder.stdin.write(buf)
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f'Lossless encoding failed for {field.name}')
    return dict(sha256=digest.hexdigest(), shape=field.shape, dtype=field.dtype.str,
                bytes=int(np.prod(field.shape)) * field.dtype.itemsize, transport_pixel_format=pixel)


def encode(out, row):
    name = row['name']
    path = out/f'{name}.tar'
    if path.exists():
        return path
    folder = SOURCE/name
    source = folder/'episode.hdf5'
    before = source.stat()
    if (before.st_size, before.st_mtime_ns) != (row['source_bytes'], row['source_mtime_ns']):
        raise ValueError(f'Frozen source changed: {source}')
    with tempfile.TemporaryDirectory(prefix=name+'.', dir=out) as directory:
        stage = Path(directory)
        with h5py.File(source, 'r') as f:
            original, count, dims = source_info(f, name)
            meta = head_metadata(original, source)
            records = []
            for index, line in enumerate(f['frames']):
                entry = json.loads(line)
                if entry['index'] != index:
                    raise ValueError(f'Non-contiguous source indices in {name}')
                records.append(dict(index=index, head=entry['head']))
            times = [item['head']['image_timestamp_ns'] for item in records]
            if (count, times[0], times[-1]) != (
                    row['frames'], row['first_head_timestamp_ns'], row['last_head_timestamp_ns']
            ) or np.any(np.diff(times) <= 0):
                raise ValueError(f'Capture timestamps changed or nonmonotonic in {name}')
            fields = {key: encode_array(f['data'][key], stage/(key+'.mkv'), dims) for key in ROLES}
        after = source.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise RuntimeError(f'Capture changed during encoding: {source}')
        originals = {key: file_digest(folder/key) for key in VIDEOS}
        metadata_json = json.dumps(meta, ensure_ascii=False, separators=(',', ':'))
        records_text = '\n'.join(json.dumps(entry, separators=(',', ':')) for entry in records)+'\n'
        manifest = dict(episode=name, source_stat=row, arrays=fields, videos=originals,
                        metadata_sha256=json_digest(metadata_json), records_sha256=json_digest(records_text))
        (stage/'metadata.json').write_text(metadata_json, encoding='utf-8')
        (stage/'frames.jsonl').write_text(records_text, encoding='utf-8')
        (stage/'head_source_sha256.json').write_text(json.dumps(manifest, indent=2)+'\n')
        staged_archive = stage/'bundle.tar'
        with tarfile.open(staged_archive, 'w') as bundle:
            for codec_file in sorted(stage.glob('*.mkv')):
                bundle.add(codec_file, arcname=codec_file.name)
            for key in ('metadata.json', 'frames.jsonl', 'head_source_sha256.json'):
                bundle.add(stage/key, arcname=key)
            for key in VIDEOS:
                bundle.add(folder/key, arcname=key)
        staged_archive.rename(path)
    return path



def exact_depth(out, row):
    name=row['name']
    target=out/f'{name}.depth.zst'
    if target.is_file():
        return target
    source=SOURCE/name/'episode.hdf5'
    info=source.stat()
    if (info.st_size,info.st_mtime_ns)!=(row['source_bytes'],row['source_mtime_ns']):
        raise ValueError(f'Original capture changed: {name}')
    tmp=target.with_suffix('.partial.zst')
    with h5py.File(source,'r') as h5,tmp.open('wb') as compressed:
        field=h5['data/head_depth_m']
        program=subprocess.Popen(['zstd','-q','-T2','-5','-c'],stdin=subprocess.PIPE,stdout=compressed)
        try:
            for j in range(len(field)):
                data=field[j].view('u1').reshape(*field.shape[1:],4)
                planes=np.moveaxis(data,-1,0).copy(order='C')
                planes[:,:,1:]=planes[:,:,1:]-planes[:,:,:-1]
                program.stdin.write(memoryview(planes).cast('B'))
        finally:
            program.stdin.close()
        if program.wait()!=0:
            raise RuntimeError(f'Zstandard encoding failed for {name}')
    if source.stat().st_mtime_ns!=info.st_mtime_ns:
        raise ValueError(f'Original capture changed during encoding: {name}')
    tmp.replace(target)
    return target


def pack_exact(out, row):
    name = row['name']
    target = out/f'{name}.exact.tar'
    if target.is_file():
        return target
    source = out/f'{name}.tar'
    depth = out/f'{name}.depth.zst'
    if not source.is_file() or not depth.is_file():
        raise FileNotFoundError(name)
    temporary = target.with_suffix('.partial.tar')
    with tarfile.open(source,'r:') as original, tarfile.open(temporary,'w') as exact:
        for member in original:
            if member.name == 'head_depth_m.mkv':
                continue
            if not member.isfile():
                raise ValueError(f'Unexpected archive member {member.name}')
            with original.extractfile(member) as data:
                exact.addfile(member,data)
        exact.add(depth,arcname='head_depth_m.zst')
    temporary.replace(target)
    return target


def decode_exact_depth(path,dataset,spec):
    from transfer import ZstdInput
    h,w=dataset.shape[1:]
    digest=hashlib.sha256()
    with path.open('rb') as packed:
        reader=ZstdInput(packed)
        try:
            for i in range(len(dataset)):
                value=reader.read(4*h*w)
                if len(value)!=4*h*w:
                    raise EOFError(f'Depth stream ended before frame {i}')
                encoded=np.frombuffer(value,dtype='u1').reshape(4,h,w)
                restored=np.cumsum(encoded,axis=2,dtype='u1')
                native=np.ascontiguousarray(np.moveaxis(restored,0,-1))
                digest.update(memoryview(native).cast('B'))
                dataset[i]=native.view('<f4').reshape(h,w)
            if reader.read(1):
                raise ValueError('Unexpected extra data in exact depth stream')
        finally:
            reader.close()
    if digest.hexdigest()!=spec['sha256']:
        raise ValueError('Restored float32 depth failed the original byte checksum')

def decode_array(path, dataset, spec):
    frame_bytes = dataset.dtype.itemsize * int(np.prod(dataset.shape[1:]))
    options = ['-threads', '2', '-i', str(path), '-map', '0:v:0', '-an',
               '-pix_fmt', spec['transport_pixel_format'], '-threads', '2', '-f', 'rawvideo', 'pipe:1']
    digest = hashlib.sha256()
    with subprocess.Popen(ffmpeg_base()+options, stdout=subprocess.PIPE) as decoder:
        try:
            for index in range(len(dataset)):
                block = decoder.stdout.read(frame_bytes)
                if len(block) != frame_bytes:
                    raise EOFError(f'Decoder stopped before frame {index} in {path}')
                digest.update(block)
                dataset[index] = np.frombuffer(block, dtype=dataset.dtype).reshape(dataset.shape[1:])
            if decoder.stdout.read(1):
                raise ValueError(f'Transport contains extra frames: {path}')
        finally:
            decoder.stdout.close()
        if decoder.wait() != 0:
            raise RuntimeError(f'Lossless decoding failed for {path}')
    if digest.hexdigest() != spec['sha256']:
        raise RuntimeError(f'Decoded native frames differ from capture: {path}')


def source_array_audit(archive,name,src):
    expected={field:dict(value) for field,value in src['arrays'].items()}
    replacements={}
    if archive.name!=f'{name}.exact.tar.partial':
        return expected,replacements,None
    audit=archive.parent/'verified_repairs'/name/'receipt.json'
    if not audit.is_file():
        return expected,replacements,None
    report=json.loads(audit.read_text())
    identity=src['source_stat']
    if (report['episode']!=name or report['archive_sha256']!=file_digest(archive)
            or report['original_source_frame_count']!=identity['frames']
            or report['original_source_bytes']!=identity['source_bytes']
            or report['original_source_mtime_ns']!=identity['source_mtime_ns']
            or report['original_hdf5_path']!=str(SOURCE/name/'episode.hdf5')):
        raise ValueError('Source re-audit does not identify this HEAD archive')
    for field,review in report['native_arrays'].items():
        spec=expected[field]
        if review['original_archived_sha256']!=spec['sha256']:
            raise ValueError(f'Source re-audit original checksum mismatch: {field}')
        spec['sha256']=review['sha256']
        if 'replacement' in review:
            suffix='.zst' if field=='head_depth_m' else '.mkv'
            if review['replacement']!=field+suffix:
                raise ValueError('Unexpected source re-encoding filename')
            replacement=audit.parent/review['replacement']
            if replacement.stat().st_size!=review['compressed_bytes'] or file_digest(replacement)!=review['compressed_sha256']:
                raise ValueError(f'Independently encoded source field failed checksum: {field}')
            replacements[field]=replacement
    return expected,replacements,report


def restore(archive, output, name, exact_depth_path=None, preview_check=None):
    if output.resolve() != output or not output.is_relative_to('/opt/ego2multi/workspace/data/humanego'):
        raise ValueError('Unexpected data destination')
    if Path(name).name != name or not name.startswith('episode_20261130_'):
        raise ValueError('Unexpected capture name')
    final = output/name
    if (final/'head_verified.json').is_file():
        return json.loads((final/'head_verified.json').read_text())
    if final.exists():
        raise FileExistsError(final)
    allowed = {'metadata.json', 'frames.jsonl', 'head_source_sha256.json', *VIDEOS,
               *(key+'.mkv' for key in ROLES)}
    depth_member = 'head_depth_m.zst'
    with tempfile.TemporaryDirectory(prefix='.'+name+'.', dir=output) as directory:
        stage = Path(directory)
        with tarfile.open(archive, 'r:') as bundle:
            members = bundle.getmembers()
            names = {m.name for m in members}
            if depth_member in names and exact_depth_path is None:
                allowed = (allowed-{'head_depth_m.mkv'})|{depth_member}
            if names != allowed or len(members) != len(allowed):
                raise ValueError(f'Archive fields do not match HEAD-only contract: {archive}')
            for item in members:
                if not item.isfile():
                    raise ValueError(f'Unexpected archive member type: {item.name}')
                if item.name=='head_depth_m.mkv' and exact_depth_path is not None:
                    continue
                with bundle.extractfile(item) as stream, (stage/item.name).open('xb') as target:
                    shutil.copyfileobj(stream, target, 4 << 20)
        src = json.loads((stage/'head_source_sha256.json').read_text())
        if src['episode'] != name or set(src['arrays']) != set(ROLES):
            raise ValueError(f'Archive identity is incorrect: {name}')
        metadata = (stage/'metadata.json').read_text()
        lines = (stage/'frames.jsonl').read_text()
        if src['metadata_sha256'] != json_digest(metadata) or src['records_sha256'] != json_digest(lines):
            raise ValueError('HEAD metadata or timing failed checksum')
        if set(json.loads(metadata)['cameras']) != {'head'}:
            raise ValueError('Unexpected camera in HEAD-only metadata')
        preview_hashes = src['videos']
        if preview_check is not None:
            evidence=json.loads(preview_check.read_text())
            if (evidence['episode']!=name or evidence['archive_sha256']!=file_digest(archive)
                    or set(evidence['source_videos'])!=set(VIDEOS)
                    or evidence['source_videos']!=evidence['archive_videos']):
                raise ValueError('Preview checksum audit does not bind this capture and archive')
            preview_hashes=evidence['source_videos']
        for key in VIDEOS:
            if file_digest(stage/key) != preview_hashes[key]:
                raise ValueError(f'HEAD original preview failed checksum: {key}')
        expected_arrays,replacements,source_audit=source_array_audit(archive,name,src)
        capture = stage/'episode.hdf5'
        with h5py.File(capture, 'w') as f:
            f.attrs.update(schema_version=2, committed_frames=src['source_stat']['frames'], metadata_json=metadata)
            f.create_dataset('frames', data=lines.splitlines(), dtype=h5py.string_dtype('utf-8'))
            group = f.create_group('data')
            for key in ROLES:
                spec = expected_arrays[key]
                dataset = group.create_dataset(key, shape=spec['shape'], dtype=spec['dtype'],
                                               chunks=(1, *spec['shape'][1:]))
                if key=='head_depth_m' and (exact_depth_path or depth_member in allowed):
                    decode_exact_depth(replacements.get(key,exact_depth_path or stage/depth_member),dataset,spec)
                else:
                    decode_array(replacements.get(key,stage/(key+'.mkv')),dataset,spec)
        with h5py.File(capture, 'r') as f:
            _, frames, _ = source_info(f, name)
            for key in ROLES:
                digest = hashlib.sha256()
                for index in range(frames):
                    digest.update(memoryview(f['data'][key][index]).cast('B'))
                if digest.hexdigest() != expected_arrays[key]['sha256']:
                    raise ValueError(f'On-disk HEAD pixels or depth differ: {name}/{key}')
        result = dict(episode=name, frames=frames, status='verified', cameras=['head'],
                      native_arrays_bitwise_equal=True, metadata_and_records_sha256_verified=True,
                      capture_bytes=capture.stat().st_size, transport_bytes=archive.stat().st_size+(exact_depth_path.stat().st_size if exact_depth_path else 0),
                      exact_depth_sidecar=bool(exact_depth_path),
                      exact_depth_in_archive=depth_member in allowed,
                      original_preview_sha256=preview_hashes,
                      independently_audited_preview_sha256=preview_check is not None,
                      source_manifest=src,verified_native_arrays=expected_arrays,
                      independent_source_reaudit=source_audit)
        (stage/'head_verified.json').write_text(json.dumps(result, indent=2)+'\n')
        for key in allowed-set(VIDEOS):
            (stage/key).unlink(missing_ok=True)
        os.rename(stage,final)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('inventory', 'encode', 'depth', 'pack-exact', 'restore'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--inventory', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--exact-depth',type=Path)
    parser.add_argument('--verified-preview-hashes',type=Path)
    parser.add_argument('--episode')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.command == 'inventory':
        inventory()
    elif args.command in ('encode','depth','pack-exact'):
        rows = json.loads(args.inventory.read_text())['episodes']
        args.out.mkdir(parents=True, exist_ok=True)
        if args.episode:
            rows = [row for row in rows if row['name'] == args.episode]
        else:
            rows = rows[:1] + rows[24:25] + rows[-1:] + rows[1:24] + rows[25:-1]
        operation={'encode':encode,'depth':exact_depth,'pack-exact':pack_exact}[args.command]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(operation, args.out, row): row['name'] for row in rows}
            errors = []
            for job in as_completed(jobs):
                try:
                    path = job.result()
                    print(json.dumps(dict(episode=jobs[job], bytes=path.stat().st_size, archive=str(path))),
                          flush=True)
                except Exception as error:
                    errors.append(jobs[job])
                    print(f'{jobs[job]}: {error}', flush=True)
        if errors:
            raise RuntimeError(f'HEAD encoding failed for {errors}')
    else:
        print(json.dumps(restore(args.archive, args.out, args.episode,args.exact_depth,args.verified_preview_hashes)), flush=True)


if __name__ == '__main__':
    main()
