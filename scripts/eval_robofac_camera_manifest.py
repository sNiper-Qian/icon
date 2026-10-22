#!/usr/bin/env python3
"""Evaluate one checkpoint on a frozen, source-verified RoboFAC pair manifest.

Policy ranking: all eligible qualities, one whole-trajectory input per query.
Reward alignment: successful queries, every prefix, same context for each prefix.
The model/collator retain their checkpoint conditioning configuration unchanged.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from scripts.rebuild_robofac_verified_pairing import atomic_json, sha256
from scripts.prepare_robofac_camera_eval import environment


def validate_pair_manifest(manifest, allow_subset=False):
    if not manifest.get('complete') or (not allow_subset and not manifest.get('full_dataset')):
        raise ValueError('Expected complete full-dataset pair manifest')
    if sha256(Path(manifest['verified_parquet'])) != manifest['parquet_sha256']:
        raise ValueError('Verified metadata changed after pair selection')
    if sha256(Path(manifest['source_manifest'])) != manifest['source_manifest_sha256']:
        raise ValueError('Source provenance changed after pair selection')
    source = json.loads(Path(manifest['source_manifest']).read_text())
    rows = pq.read_table(manifest['verified_parquet']).to_pylist()
    by_id = {str(r['id']): r for r in rows}
    provenance = {str(r['id']): r for r in source['trajectories']}
    if len(by_id) != len(rows) or len(rows) != manifest['total_trajectories']:
        raise ValueError('Duplicate or missing trajectory IDs')
    query_ids = [p['query_id'] for p in manifest['pairs']]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError('Duplicate selected queries')
    if set(query_ids).intersection(r['id'] for r in manifest['excluded']):
        raise ValueError('Included and excluded queries overlap')
    if set(query_ids).union(r['id'] for r in manifest['excluded']) != set(by_id):
        raise ValueError('Unaccounted trajectories')
    used = set(query_ids) | {p['context_id'] for p in manifest['pairs']}
    for key in used:
        row, prov = by_id[key], provenance[key]
        for field in ('source_path', 'source_sha256', 'frames', 'task', 'quality_label'):
            if row[field] != prov[field]:
                raise ValueError(f'{field} disagrees with provenance for {key}')
        if sha256(Path(row['frames'])) != prov['video_sha256']:
            raise ValueError(f'Video checksum mismatch for {key}')
        row['raw_num_frames'] = len(prov['sampled_frame_indices'])
        row['num_frames'] = row['raw_num_frames']
    for pair in manifest['pairs']:
        q, c = by_id[pair['query_id']], by_id[pair['context_id']]
        if (q['id'] == c['id'] or q['source_sha256'] == c['source_sha256']
                or c['quality_label'] != 'successful' or q['task'] != c['task']
                or q['task'] != pair['task'] or q['quality_label'] != pair['quality_label']
                or environment(q) is None or environment(q) != environment(c)
                or not pair['evidence']['accepted']):
            raise ValueError(f'Invalid certified pair: {pair}')
    return by_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--expected-conditioning', choices=('language', 'language_context'), required=True)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--allow-subset', action='store_true', help='Permit a separately labelled pilot dataset')
    parser.add_argument('--pilot-one-task', action='store_true', help='Smoke test one success and failure from one task; requires --allow-subset')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    manifest = json.loads(args.pairs.read_text())
    by_id = validate_pair_manifest(manifest, args.allow_subset)
    if args.pilot_one_task:
        if not args.allow_subset:
            parser.error('--pilot-one-task requires --allow-subset')
        selected = []
        for task in sorted({p['task'] for p in manifest['pairs']}):
            candidates = [p for p in manifest['pairs'] if p['task'] == task]
            success = next((p for p in candidates if p['quality_label'] == 'successful'), None)
            failure = next((p for p in candidates if p['quality_label'] == 'failure'), None)
            if success and failure:
                selected = [success, failure]
                break
        if not selected:
            raise ValueError('No success/failure task for smoke test')
        manifest = dict(manifest, pairs=selected, full_dataset=False,
                        eligible_by_quality={'successful': 1, 'failure': 1}, eligible_tasks=1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity = dict(checkpoint=str(args.checkpoint.resolve()), pairs_sha256=sha256(args.pairs),
                    conditioning=args.expected_conditioning, protocol='robofac-pinned-pairs-prefix32-query8-v1',
                    pilot_one_task=args.pilot_one_task)
    identity_path = args.output_dir / 'run_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Output directory belongs to a different evaluation')
    atomic_json(identity_path, identity)

    import torch
    from datasets import Dataset
    from robometer.data.dataset_types import ProgressSample
    from robometer.data.datasets.base import evenly_spaced_subsample_indices
    from robometer.data.datasets.raw_cache import _build_index_mappings
    from robometer.data.samplers.base import RBMBaseSampler
    from robometer.evals.baselines.rbm_model import RBMModel
    from robometer.evals.compile_results import run_policy_ranking_eval, run_reward_alignment_eval_per_trajectory
    from scripts.eval_selected_robofac_strict_context import json_value

    torch.manual_seed(42)
    model = RBMModel(checkpoint_path=str(args.checkpoint.resolve()))
    config = copy.deepcopy(model.exp_config.data)
    if config.conditioning_mode != args.expected_conditioning:
        raise ValueError('Checkpoint has unexpected conditioning')
    if args.expected_conditioning == 'language_context':
        if getattr(config, 'include_language_with_context', False) or config.language_condition_dropout_prob != 1.0:
            raise ValueError('Expected context-only checkpoint, not mixed language/context')
    elif config.context_condition_dropout_prob != 1.0:
        raise ValueError('Expected language-only checkpoint')
    if config.max_frames != 8 or config.context_frames != 8:
        raise ValueError('Checkpoint frame caps differ from the intended 8-frame protocol')
    config.dataset_backend = 'raw'
    config.load_embeddings = False
    config.progress_pred_type = 'absolute_wrt_total_frames'
    config.dtw_label_cache_path = None
    config.dtw_pair_cache_require_hit = False
    config.raw_video_frame_cap = 64
    used = {p[k] for p in manifest['pairs'] for k in ('query_id', 'context_id')}
    dataset = Dataset.from_list([by_id[key] for key in sorted(used)])
    mappings = _build_index_mappings(dataset)
    # These are normally added by BaseDataset after combining source indices.
    # This manifest has only simulated robot demonstrations, no human pairs.
    if not all(dataset['is_robot']):
        raise ValueError('Unexpected non-robot trajectory in RoboFAC simulation manifest')
    mappings['paired_human_robot_by_task'] = {}
    mappings['tasks_with_multiple_quality_labels'] = sorted(
        task for task, indices in mappings['task_indices'].items()
        if len({dataset[i]['quality_label'] for i in indices}) > 1)
    sampler = RBMBaseSampler(config, dataset, mappings, verbose=False)
    atomic_json(args.output_dir / 'run_manifest.json', dict(
        **identity, full_dataset=manifest['full_dataset'], query_count=len(manifest['pairs']),
        eligible_by_quality=manifest['eligible_by_quality'], eligible_tasks=manifest['eligible_tasks'],
        excluded=len(manifest['excluded']), add_context_progress_tokens=config.add_context_progress_tokens,
        language_condition_dropout_prob=config.language_condition_dropout_prob,
        context_condition_dropout_prob=config.context_condition_dropout_prob,
        include_language_with_context=config.include_language_with_context,
        max_query_frames=config.max_frames, context_frames=config.context_frames,
        reward_alignment='all prefixes of successful queries only; final output of each prefix',
        policy_ranking='all eligible qualities; last output of whole trajectory',
        label_cache_used=False))

    def target_values(trajectory):
        values = np.asarray(json_value(trajectory.target_progress))
        if config.progress_loss_type.lower() == 'discrete':
            bins = config.progress_discrete_bins
            if values.ndim == 2 and values.shape[-1] == bins:
                # Targets are probability distributions, NOT logits: no softmax.
                return (values @ np.linspace(0.0, 1.0, bins)).tolist()
            return (values.astype(float) / max(bins-1, 1)).tolist()
        return values.tolist()

    for mode in ('policy_ranking', 'reward_alignment'):
        directory = args.output_dir / mode
        directory.mkdir(exist_ok=True)
        journal = directory / 'predictions.jsonl'
        results, completed = [], set()
        if journal.exists():
            for line in journal.read_text().splitlines():
                row = json.loads(line)  # Fail closed on a torn write rather than silently dropping a prediction.
                key = (row['id'], row['metadata']['frame_step'])
                if key in completed:
                    raise ValueError('Duplicate prediction journal keys')
                completed.add(key)
                results.append(row)
        pairs = [p for p in manifest['pairs'] if mode == 'policy_ranking' or p['quality_label'] == 'successful']
        expected = {(p['query_id'], end-1) for p in pairs for end in (
            [by_id[p['query_id']]['raw_num_frames']] if mode == 'policy_ranking'
            else range(1, by_id[p['query_id']]['raw_num_frames']+1))}
        if not completed.issubset(expected):
            raise ValueError('Unexpected prediction journal keys')
        batch, records = [], []
        with journal.open('a') as stream:
            def flush():
                if not batch:
                    return
                predictions = model.compute_batched_progress(batch)
                for sample, record, prediction in zip(batch, records, predictions, strict=True):
                    prediction = np.asarray(prediction, dtype=float)
                    if not np.isfinite(prediction).all() or prediction.ndim != 1 or len(prediction) != len(sample.trajectory.frames):
                        raise ValueError('Invalid progress output shape/values')
                    record.update(progress_pred=prediction.tolist(), target_progress=target_values(sample.trajectory))
                    stream.write(json.dumps(record) + '\n')
                    results.append(record)
                stream.flush()
                os.fsync(stream.fileno())
                batch.clear()
                records.clear()
                atomic_json(args.output_dir / 'status.json', dict(phase=mode, completed=len(results),
                            total=len(expected), updated_at=time.time()))

            for pair in pairs:
                query, context = by_id[pair['query_id']], by_id[pair['context_id']]
                ends = [query['raw_num_frames']] if mode == 'policy_ranking' else range(1, query['raw_num_frames']+1)
                pending = [end for end in ends if (query['id'], end-1) not in completed]
                if not pending:
                    continue
                context_traj = sampler._get_traj_from_data(context, frame_indices=evenly_spaced_subsample_indices(
                    context['raw_num_frames'], config.context_frames), pad_frames=False, truncate_to_max_frames=False)
                for end in pending:
                    trajectory = sampler._get_traj_from_data(query, frame_indices=list(range(end)), pad_frames=True)
                    batch.append(ProgressSample(trajectory=trajectory, context_trajectory=context_traj))
                    records.append(dict(id=query['id'], task=query['task'], quality_label=query['quality_label'],
                                        data_source=query['data_source'], partial_success=query['partial_success'],
                                        source_path=query['source_path'], source_sha256=query['source_sha256'],
                                        video_path=query['frames'], data_gen_strategy=trajectory.data_gen_strategy,
                                        context_trajectory_id=context['id'], context_source_path=context['source_path'],
                                        context_video_path=context['frames'], camera_evidence=pair['evidence'],
                                        metadata=dict(frame_step=end-1), num_frames=end))
                    if len(batch) == args.batch_size:
                        flush()
            flush()
        if len(results) != len(expected):
            raise RuntimeError('Incomplete evaluation; refusing metrics')
        atomic_json(directory / 'robofac_results.json', results)
        array_results = [dict(r, progress_pred=np.asarray(r['progress_pred']), target_progress=np.asarray(r['target_progress'])) for r in results]
        if mode == 'policy_ranking':
            metrics, _, details = run_policy_ranking_eval(array_results, config.progress_pred_type, False, None, data_source='robofac')
            atomic_json(directory / 'task_details.json', json_value(details))
        else:
            metrics, plots, _, _ = run_reward_alignment_eval_per_trajectory(
                array_results, config.progress_pred_type, False, None, 'robofac', True, False)
            import matplotlib.pyplot as plt
            for index, plot in enumerate(plots):
                plot.savefig(directory / f'example_{index:02d}.png', bbox_inches='tight')
                plt.close(plot)
        atomic_json(directory / 'metrics.json', json_value(metrics))
        print(mode, metrics, flush=True)
    atomic_json(args.output_dir / 'status.json', dict(phase='complete', updated_at=time.time()))


if __name__ == '__main__':
    main()
