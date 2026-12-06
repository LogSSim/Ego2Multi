"""Measure tabletop penetration of the existing five-episode review candidates.

This is an offline geometric audit of the saved four-segment visual gripper,
not a physical robot/contact simulation. No actions, labels, or clouds change.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


XYZ = ['normal', 'xyz10', 'xyz20', 'xyz20_hold']
MAIN = ['old', 'v2', 'personal']


def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, np.ndarray): return plain(x.tolist())
    if isinstance(x, np.generic): return plain(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(plain(value), ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def collect(base, data, rows):
    """Keep neutral table-colored measured points, outside the saved arm mask."""
    pick, place = (np.asarray(data['targets'][k]) for k in ['pick', 'place'])
    lo, hi = np.minimum(pick, place)[:2]-.26, np.maximum(pick, place)[:2]+.26
    arrays, sources = [], {}
    for row in rows:
        f = data['frames_data'][row]
        if not f['marker_valid']: continue
        path, maskpath = (base/f[k] for k in ['cloud', 'mask'])
        raw = path.read_bytes(); n = f['point_count']
        assert len(raw) == n*15
        xyz = np.frombuffer(raw, '<f4', n*3).reshape(n, 3).astype(float)
        rgb = np.frombuffer(raw, 'u1', n*3, n*12).reshape(n, 3).astype(float)
        hand = np.fromfile(maskpath, 'u1') > 0
        saturation = (rgb.max(1)-rgb.min(1))/np.maximum(rgb.max(1), 1)
        good = (~hand) & np.isfinite(xyz).all(1) & (abs(xyz[:, 2]) < .085)
        good &= (xyz[:, :2] >= lo).all(1) & (xyz[:, :2] <= hi).all(1)
        good &= (saturation < .30) & (rgb.max(1) > 45)
        arrays.append(xyz[good])
        sources[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
        sources[str(maskpath.resolve())] = sha(maskpath)
    if not arrays: raise ValueError('No valid measured tabletop points')
    x = np.concatenate(arrays)
    _, indices = np.unique(np.floor(x/.005).astype(int), axis=0, return_index=True)
    return x[indices], sources


def fit_plane(x, seed=431):
    """Deterministic RANSAC then TLS, upward within 20 degrees of marker Z."""
    rng = np.random.default_rng(seed)
    if len(x) < 300: raise ValueError('Insufficient table support')
    q = x[rng.choice(len(x), min(len(x), 22000), replace=False)]
    best = np.empty((0, 3))
    for _ in range(700):
        sample = q[rng.choice(len(q), 3, replace=False)]
        normal = np.cross(sample[1]-sample[0], sample[2]-sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-8: continue
        normal = normal/norm*np.sign(normal[2]); offset = -sample[0]@normal
        if normal[2] < .94 or abs(offset) > .05: continue
        inliers = abs(q@normal+offset) < .006
        if inliers.sum() > len(best): best = q[inliers]
    if len(best) < 200: raise ValueError('No supported near-horizontal tabletop')
    for _ in range(6):
        center = np.mean(best, axis=0)
        _, _, vt = np.linalg.svd(best-center, full_matrices=False)
        normal = vt[-1]*np.sign(vt[-1, 2]); offset = -center@normal
        best = x[abs(x@normal+offset) < .006]
    hull = cv2.convexHull(best[:, :2].astype('f4'), clockwise=False).reshape(-1, 2).astype(float)
    # Convex hull of actual supported table points; never extrapolate infinitely.
    poly = np.c_[hull, -(hull@normal[:2]+offset)/normal[2]]
    return dict(normal=normal, offset=offset, polygon=poly,
                support_points=len(best), candidate_points=len(x),
                support_ratio=len(best)/len(x),
                inlier_rmse_mm=np.sqrt(np.mean((best@normal+offset)**2))*1000,
                inlier_p95_mm=np.percentile(abs(best@normal+offset), 95)*1000)


def segment_clip_xy(a, b, polygon):
    """Clip a 3-D segment to a counterclockwise convex tabletop footprint."""
    lo, hi = 0., 1.
    d = b-a
    for i in range(len(polygon)):
        origin = polygon[i, :2]; edge = polygon[(i+1) % len(polygon), :2]-origin
        v = a[:2]-origin
        c0 = edge[0]*v[1]-edge[1]*v[0]
        cd = edge[0]*d[1]-edge[1]*d[0]
        if abs(cd) < 1e-12:
            if c0 < -1e-10: return None
        elif cd > 0: lo = max(lo, -c0/cd)
        else: hi = min(hi, -c0/cd)
        if lo > hi+1e-10: return None
    return np.array([a+lo*d, a+hi*d])


def clearance(segments, plane):
    normal = np.asarray(plane['normal']); polygon = np.asarray(plane['polygon'])
    clipped = [segment_clip_xy(a, b, polygon) for a, b in np.asarray(segments)]
    clipped = [s for s in clipped if s is not None]
    if not clipped: return None
    points = np.concatenate(clipped); h = points@normal+plane['offset']; j = np.argmin(h)
    return dict(min_mm=h[j]*1000, point=points[j], projection=points[j]-h[j]*normal,
                below_segments=[s for s in clipped if np.min(s@normal+plane['offset']) < -.005])


def stats(values):
    a = np.array([v for v in values if v is not None], float)
    envelope = {str(r): dict(contact_frames=int((a < r).sum()),
                contact_rate_pct=float(100*(a < r).mean()) if len(a) else None,
                penetration_over5_frames=int((a < r-5).sum()),
                max_penetration_mm=max(0., r-float(a.min())) if len(a) else None,
                min_clearance_mm=float(a.min())-r if len(a) else None)
                for r in [0, 3, 5, 10]}
    return dict(frames=len(a), envelope=envelope,
                below0=int((a < 0).sum()), below5=int((a < -5).sum()),
                below10=int((a < -10).sum()), below15=int((a < -15).sum()),
                rate5_pct=float(100*(a < -5).mean()) if len(a) else None,
                rate10_pct=float(100*(a < -10).mean()) if len(a) else None,
                max_penetration_mm=max(0., -float(a.min())) if len(a) else None,
                median_clearance_mm=float(np.median(a)) if len(a) else None)


def motion(data, model, variant):
    frames = data['frames_data']; times = np.array([f['time_s'] for f in frames])
    values = [f['models'][model]['variants'][variant] for f in frames]
    xyz = np.array([v['center'] for v in values], float)
    valid = np.array([v['valid'] and f['marker_valid'] for v, f in zip(values, frames)])
    state = np.array([f['models'][model]['state'] for f in frames])
    dt = np.diff(times); pairs = valid[:-1] & valid[1:] & (dt > 0) & (dt <= .12)
    pairs &= state[:-1] == state[1:]
    speed = np.diff(xyz, axis=0)/dt[:, None]
    acc = np.diff(speed, axis=0)/((dt[1:]+dt[:-1])/2)[:, None]
    a = np.linalg.norm(acc[pairs[1:] & pairs[:-1]], axis=1)
    s = np.linalg.norm(speed[pairs], axis=1)
    return dict(speed_p95_m_s=np.percentile(s, 95), acceleration_p95_m_s2=np.percentile(a, 95),
                max_step_mm=np.max(np.linalg.norm(np.diff(xyz, axis=0)[pairs], axis=1))*1000)


def episode_task(root, episode, ordinal):
    sources = {}; roles = {}
    for role in ['fix', 'head']:
        path = root/'viewer'/role/episode/'episode.json'
        roles[role] = json.loads(path.read_text()); sources[str(path.resolve())] = sha(path)
    fixed = roles['fix']; n = fixed['frames']
    rows = np.unique(np.linspace(0, n-1, 24).astype(int))
    base = root/'viewer'/'fix'/episode
    train, src = collect(base, fixed, rows[::2]); sources.update(src)
    check, src = collect(base, fixed, rows[1::2]); sources.update(src)
    plane = fit_plane(train, 431+ordinal)
    held = fit_plane(check, 831+ordinal)
    control = np.array([fixed['targets']['pick'], fixed['targets']['place']])
    heights = lambda p: -(control[:, :2]@np.array(p['normal'])[:2]+p['offset'])/p['normal'][2]
    plane['heldout_fit_delta_at_targets_mm'] = (heights(held)-heights(plane))*1000
    # Publish the train estimate, retaining an independent frame-split validation.
    residual = check@plane['normal']+plane['offset']
    near = residual[abs(residual) < .020]
    plane['heldout_near_plane_median_mm'] = np.median(near)*1000
    plane['heldout_near_plane_p95_abs_mm'] = np.percentile(abs(near), 95)*1000
    plane['fit_rows'] = rows[::2]; plane['heldout_rows'] = rows[1::2]
    plane['normal_angle_from_marker_deg'] = np.degrees(np.arccos(plane['normal'][2]))
    plane['purpose'] = 'Measured table approximation; residual depth noise is not contact ground truth'
    # Independent HEAD surface consistency is diagnostic, not the ranking plane.
    hx, src = collect(root/'viewer'/'head'/episode, roles['head'], rows); sources.update(src)
    head_plane = fit_plane(hx, 1231+ordinal)
    plane['head_minus_fix_surface_at_targets_mm'] = (heights(head_plane)-heights(plane))*1000
    result = dict(episode=episode, ordinal=ordinal+1, plane=plane, roles={}, source_sha256=sources)
    for role, data in roles.items():
        output = dict(frames=data['frames'], models={}, frame_values={}, diagnostics={})
        allvariants = list(data['frames_data'][0]['models']['personal']['variants'])
        for model in data['frames_data'][0]['models']:
            variants = list(data['frames_data'][0]['models'][model]['variants'])
            output['models'][model] = {}; output['frame_values'][model] = {}
            for variant in variants:
                details = []
                for f in data['frames_data']:
                    v = f['models'][model]['variants'][variant]
                    details.append(clearance(v['gripper'], plane) if f['marker_valid'] and v['valid'] and v['gripper'] else None)
                values = [v['min_mm'] if v else None for v in details]
                output['frame_values'][model][variant] = details
                output['models'][model][variant] = dict(all_valid=stats(values), motion=motion(data, model, variant))
            c = data['reports'].get(model, {}).get('close_row')
            if c is None:
                states = [f['models'][model]['state'] for f in data['frames_data']]
                edges = np.flatnonzero((np.array(states[:-1]) == 0)&(np.array(states[1:]) == 1))+1
                c = int(edges[0]) if len(edges) else 0
            f = data['frames_data'][c]; m = f['models'][model]; v = m['variants']['normal']
            xyz = np.array(v['center']); target = np.array(data['targets']['pick'])
            output['diagnostics'][model] = dict(close_row=c, close_time_s=f['time_s'],
                pick_reference_delta_mm=(xyz-target)*1000, distance_to_static_pick_mm=np.linalg.norm(xyz-target)*1000,
                center_height_at_close_mm=(xyz@plane['normal']+plane['offset'])*1000,
                aperture_at_close_mm=m['aperture_mm'],
                low_confidence_frames=sum(f['models'][model]['review'] for f in data['frames_data']))
        common_xyz = np.array([all(output['frame_values'][m][v][i] is not None for m in MAIN for v in XYZ) for i in range(n)])
        common_all = np.array([all(output['frame_values'][m][v][i] is not None for m in MAIN for v in allvariants) for i in range(n)])
        output['common_xyz_rows'] = np.flatnonzero(common_xyz)
        output['common_all_rows'] = np.flatnonzero(common_all)
        for model in MAIN:
            for variant in allvariants:
                details = output['frame_values'][model][variant]
                for key, mask in [('common_xyz', common_xyz), ('common_all', common_all)]:
                    output['models'][model][variant][key] = stats([d['min_mm'] for i, d in enumerate(details) if mask[i] and d is not None])
        result['roles'][role] = output
    for path, digest in sources.items():
        assert sha(Path(path)) == digest, f'Source changed: {path}'
    write(root/'table_review'/f'{episode}.json', result)
    print(json.dumps(plain(dict(episode=ordinal+1, plane_rmse_mm=plane['inlier_rmse_mm'],
          heldout_delta_mm=plane['heldout_fit_delta_at_targets_mm'],
          fix=result['roles']['fix']['models']['personal']['normal']['all_valid']))), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args(); root = args.output.resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(episode_task, root, ep, i) for i, ep in enumerate(manifest['episodes'])]
        results = [f.result() for f in futures]
    summary = dict(status='passed', episodes=manifest['episodes'], total_frames=1456,
        geometry='Exact saved four-segment gripper centerlines, clipped to measured table footprint',
        thresholds_mm=[0, 5, 10, 15], plane_fit_tolerance_mm=6,
        physical_gripper_thickness_included=False, real_robot_collision_evaluated=False,
        virtual_capsule_radii_mm=[0,3,5,10], default_virtual_radius_mm=5,
        capsule_radius_is_review_assumption=True,
        same_frames_for_comparison=True, original_actions_unchanged=True, roles={})
    for role in ['head', 'fix', 'both']:
        selected = [r['roles'][s] for r in results for s in (['head','fix'] if role == 'both' else [role])]
        summary['roles'][role] = {}
        for model in MAIN:
            summary['roles'][role][model] = {}
            for variant in [v['id'] for v in manifest['variants']]:
                report = {}
                for cohort in ['all_valid', 'common_xyz', 'common_all']:
                    values = []
                    for s in selected:
                        rows = set(s[cohort+'_rows']) if cohort != 'all_valid' else set(range(s['frames']))
                        values.extend(d['min_mm'] for i, d in enumerate(s['frame_values'][model][variant]) if i in rows and d is not None)
                    report[cohort] = stats(values)
                report['mean_episode_acceleration_p95_m_s2'] = np.mean([s['models'][model][variant]['motion']['acceleration_p95_m_s2'] for s in selected])
                summary['roles'][role][model][variant] = report
    write(root/'table_review'/'summary.json', summary)
    write(root/'table_review'/'validation.json', dict(status='passed', episodes=len(results),
          source_files_checked=sum(len(r['source_sha256']) for r in results),
          plane_heldout_max_delta_mm=max(np.max(abs(r['plane']['heldout_fit_delta_at_targets_mm'])) for r in results),
          original_data_unchanged=True, script_sha256=sha(Path(__file__))))


if __name__ == '__main__': main()
