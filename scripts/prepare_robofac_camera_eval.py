#!/usr/bin/env python3
"""Cache source-verified camera evidence, then pin identical full-eval pairs.

May run while rebuild_robofac_verified_pairing.py runs. Never reads numbered
legacy videos. Unknown views are excluded, not replaced or matched transitively.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from robometer.data.robofac_camera_matching import CameraCheckConfig, compare_features, video_features
from robometer.data.robofac_camera_views import verified_robofac_camera_view, robofac_camera_registry_fingerprint
from scripts.rebuild_robofac_verified_pairing import atomic_json, sha256, source_identity, validate_rows
from scripts.repair_robofac_pairing import _discover_source_records


def environment(row):
    parts = row['source_path'].split('/')
    if parts[0] != 'simulation_data':
        return None  # No certified real-world view metadata.
    return parts[2] if parts[1] == 'success_data' else parts[1]


def feature_path(directory, provenance, config):
    key = hashlib.sha256((provenance['video_sha256'] + config.fingerprint()).encode()).hexdigest()
    return directory / (key + '.npz')


def extract(job):
    provenance_path, cache_dir, source_dir = map(Path, job)
    config = CameraCheckConfig()
    provenance = json.loads(provenance_path.read_text())
    video = provenance_path.with_suffix('.mp4')
    if source_identity(source_dir, provenance['source_path'])[1] != provenance['source_sha256']:
        raise ValueError(f'Official source checksum mismatch: {video}')
    if sha256(video) != provenance['video_sha256']:
        raise ValueError(f'Encoded video checksum mismatch: {video}')
    path = feature_path(cache_dir, provenance, config)
    if not path.exists():
        features = video_features(str(video), config)
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **features)
        os.replace(temporary, path)
    return provenance['source_path']


def choose_context(query, candidates, features, config):
    """Direct pair evidence only; manual annotation is checksum-bound."""
    qview = verified_robofac_camera_view(query)
    for context in candidates:
        if query['id'] == context['id'] or query['source_sha256'] == context['source_sha256']:
            continue
        if query['task'] != context['task'] or environment(query) is None or environment(query) != environment(context):
            continue
        if context['quality_label'] != 'successful':
            continue
        cview = verified_robofac_camera_view(context)
        if qview is not None and cview is not None:
            if qview != cview:
                continue  # Reviewed disagreement is never overridden by an automatic check.
            return context, dict(accepted=True, reason='source_bound_manual_review', camera_group=qview)
        evidence = compare_features(features[query['id']], features[context['id']], config)
        if evidence['accepted']:
            return context, evidence
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild-root', type=Path, required=True)
    parser.add_argument('--input-parquet', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--allow-subset', action='store_true', help='Explicit pilot only, never a full evaluation')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = args.output_dir / 'camera_features'
    cache.mkdir(exist_ok=True)
    config = CameraCheckConfig()
    rows = pq.read_table(args.input_parquet).to_pylist()
    validate_rows(rows, _discover_source_records(args.source_dir))
    wanted = {r['source_path'] for r in rows if environment(r) is not None}
    seen = set()
    manifest_path = args.rebuild_root / 'verified_pairing_manifest.json'
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        while True:
            jobs = []
            for path in sorted((args.rebuild_root / 'robofac/verified_videos').glob('*.json')):
                provenance = json.loads(path.read_text())
                if provenance['source_path'] in wanted and provenance['source_path'] not in seen:
                    jobs.append((str(path), str(cache), str(args.source_dir)))
            for source in pool.map(extract, jobs, chunksize=4):
                seen.add(source)
            atomic_json(args.output_dir / 'status.json', dict(
                phase='extracting_camera_evidence_waiting_for_source_rebuild',
                source_verified_features=len(seen), expected_simulation_videos=len(wanted),
                expected_total=len(rows), updated_at=time.time()))
            print(f'Camera evidence: {len(seen)}/{len(wanted)} simulation videos', flush=True)
            if manifest_path.exists():
                source_manifest = json.loads(manifest_path.read_text())
                if not source_manifest.get('complete') or (not args.allow_subset and not source_manifest.get('full_dataset')):
                    raise ValueError('Source rebuild is not a complete full dataset')
                break
            if not args.wait:
                raise RuntimeError('Source rebuild not complete; use --wait')
            time.sleep(30)

    verified_parquet = args.rebuild_root / 'robofac/train-00000-of-00001.parquet'
    verified_rows = pq.read_table(verified_parquet).to_pylist()
    if len(verified_rows) != len(rows) or source_manifest['num_trajectories'] != len(rows):
        raise ValueError('Dataset cardinality changed')
    validate_rows(verified_rows, _discover_source_records(args.source_dir))
    provenance_by_source = {r['source_path']: r for r in source_manifest['trajectories']}
    features, groups = {}, defaultdict(list)
    for row in verified_rows:
        provenance = provenance_by_source[row['source_path']]
        if row['id'] != provenance['id'] or row['source_sha256'] != provenance['source_sha256']:
            raise ValueError('Metadata/provenance disagreement')
        row['video_sha256'] = provenance['video_sha256']
        row['raw_num_frames'] = len(provenance['sampled_frame_indices'])
        if environment(row) is not None:
            path = feature_path(cache, provenance, config)
            if not path.exists():  # Manifest may appear after the last directory scan.
                extract((str(Path(row['frames']).with_suffix('.json')), str(cache), str(args.source_dir)))
            with np.load(path, allow_pickle=False) as data:
                features[row['id']] = {key: data[key] for key in ('points', 'descriptors')}
            if row['quality_label'] == 'successful':
                groups[(row['task'], environment(row))].append(row)
    for candidates in groups.values():
        candidates.sort(key=lambda r: hashlib.sha256(('42:' + r['id']).encode()).hexdigest())
    pairs, excluded = [], []
    for index, row in enumerate(verified_rows):
        candidates = groups.get((row['task'], environment(row)), [])
        context, evidence = choose_context(row, candidates, features, config) if candidates else (None, None)
        if context is None:
            excluded.append(dict(id=row['id'], task=row['task'], quality_label=row['quality_label'],
                                 reason='no_successful_same_environment_context' if not candidates else 'no_distinct_certified_same_view_context'))
        else:
            pairs.append(dict(query_id=row['id'], context_id=context['id'], task=row['task'],
                              quality_label=row['quality_label'], environment=environment(row), evidence=evidence))
        if index % 100 == 0:
            atomic_json(args.output_dir / 'status.json', dict(phase='matching', inspected=index+1,
                        total=len(rows), accepted=len(pairs), updated_at=time.time()))
    if not pairs:
        raise RuntimeError('No eligible pairs')
    output = dict(complete=True, full_dataset=not args.allow_subset,
                  method='direct_stationary_background_geometry_or_source_bound_manual_review',
                  caveat='Visual same-view evidence, not calibrated camera extrinsics; conservative exclusions.',
                  config=asdict(config), fingerprint=config.fingerprint(),
                  manual_registry_fingerprint=robofac_camera_registry_fingerprint(),
                  verified_parquet=str(verified_parquet.resolve()), parquet_sha256=sha256(verified_parquet),
                  source_manifest=str(manifest_path.resolve()), source_manifest_sha256=sha256(manifest_path),
                  total_trajectories=len(rows), pairs=pairs, excluded=excluded,
                  eligible_by_quality=dict(Counter(r['quality_label'] for r in pairs)),
                  eligible_tasks=len({r['task'] for r in pairs}),
                  excluded_reasons=dict(Counter(r['reason'] for r in excluded)))
    atomic_json(args.output_dir / 'pairs.json', output)
    atomic_json(args.output_dir / 'status.json', dict(phase='pair_manifest_ready', eligible=len(pairs),
                excluded=len(excluded), total=len(rows), updated_at=time.time()))
    print(f'Pinned {len(pairs)} queries; excluded {len(excluded)}. No query replacements.', flush=True)


if __name__ == '__main__':
    main()
