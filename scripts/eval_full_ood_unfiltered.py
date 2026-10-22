#!/usr/bin/env python3
"""Evaluate every processed RBM OOD trajectory, retaining queries without contexts.

Policy metrics use final outputs of full trajectories; Pearson uses the final
output of every prefix of every successful trajectory. No training code changes.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import yaml


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def data_config(path):
    from robometer.configs.experiment_configs import DataConfig
    raw = yaml.safe_load(Path(path).read_text())['data']
    names = {f.name for f in fields(DataConfig)}
    return DataConfig(**{k: v for k, v in raw.items() if k in names})


def load_dataset(config, name):
    from robometer.data.datasets.custom_eval import CustomEvalDataset
    cfg = copy.deepcopy(config)
    cfg.dataset_type = 'rbm'
    cfg.dataset_backend = 'processed'
    cfg.eval_datasets = [name]
    cfg.require_same_source_and_view = True
    cfg.progress_pred_type = 'absolute_wrt_total_frames'
    cfg.dtw_label_cache_path = None
    cfg.dtw_pair_cache_require_hit = False
    return CustomEvalDataset('policy_ranking', cfg, verbose=False, sampler_kwargs=dict(
        require_context_trajectory=False, num_examples_per_quality_pr=None,
        num_partial_successes=10**9, max_tasks=None, use_frame_steps=False, pad_frames=True,
        random_seed=42))


def coverage(dataset):
    from robometer.data.datasets.base import has_same_source_and_view
    rows = list(dataset.dataset)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate trajectory IDs')
    if len(dataset._combined_indices['robot_trajectories']) != len(rows):
        raise ValueError('Unexpected non-robot OOD rows; refusing to silently omit them')
    successes = set(dataset._combined_indices['quality_indices'].get('successful', []))
    result = []
    for row in rows:
        if not Path(row['frames']).is_file():
            raise FileNotFoundError(row['frames'])
        candidates = [i for i in dataset._combined_indices['task_indices'][row['task']]
                      if i in successes and rows[i]['id'] != row['id']
                      and has_same_source_and_view(row, rows[i])]
        context_id = None
        if candidates:
            key = f"{dataset._index_sampling_seed}\0{row['task']}\0{row['id']}".encode()
            position = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'little') % len(candidates)
            context_id = rows[candidates[position]]['id']
        result.append(dict(id=row['id'], task=row['task'], quality_label=row['quality_label'],
                           data_source=row['data_source'], video_path=row['frames'],
                           num_frames=int(row['num_frames']), partial_success=row.get('partial_success'),
                           eligible_context_id=context_id))
    return sorted(result, key=lambda r: r['id'])


def prepare(args):
    from robometer.data.dataset_category import DATASET_MAP
    cfg = data_config(args.config)
    datasets = {}
    for name in DATASET_MAP['rbm-1m-ood']['eval']:
        datasets[name] = coverage(load_dataset(cfg, name))
    rows = [r for group in datasets.values() for r in group]
    manifest = dict(dataset_group='rbm-1m-ood', backend='processed',
                    processed_root=str(args.processed_root.resolve()), seed=cfg.seed,
                    require_same_source_and_view=True, exclude_missing_context=False,
                    datasets=datasets, trajectories=len(rows),
                    quality_counts=dict(Counter(r['quality_label'] for r in rows)),
                    without_context=sum(r['eligible_context_id'] is None for r in rows),
                    successful_prefixes=sum(r['num_frames'] for r in rows if r['quality_label'] == 'successful'))
    if args.manifest.exists():
        raise FileExistsError(args.manifest)
    atomic_json(args.manifest, manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != 'datasets'}, indent=2), flush=True)


def normalized_targets(trajectory, cfg):
    values = np.asarray(trajectory.target_progress)
    if cfg.progress_loss_type.lower() == 'discrete':
        bins = cfg.progress_discrete_bins
        if values.ndim == 2 and values.shape[-1] == bins:
            return (values @ np.linspace(0.0, 1.0, bins)).tolist()
        return (values.astype(float) / max(bins - 1, 1)).tolist()
    return values.tolist()


def evaluate(args):
    import torch
    from robometer.evals.baselines.rbm_model import RBMModel
    from robometer.evals.compile_results import run_policy_ranking_eval, run_reward_alignment_eval_per_trajectory
    from scripts.eval_selected_robofac_strict_context import json_value
    import matplotlib.pyplot as plt

    manifest = json.loads(args.manifest.read_text())
    if manifest['exclude_missing_context'] or str(args.processed_root.resolve()) != manifest['processed_root']:
        raise ValueError('Unexpected coverage manifest')
    identity = dict(checkpoint=str(args.checkpoint.resolve()),
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    protocol='full-ood-unfiltered-prefix-final-v1', conditioning=args.conditioning)
    identity_path = args.output_dir / 'run_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Output directory belongs to a different run')
    atomic_json(identity_path, identity)
    torch.manual_seed(42)
    model = RBMModel(str(args.checkpoint.resolve()))
    cfg = model.exp_config.data
    if cfg.conditioning_mode != args.conditioning or cfg.max_frames != 8:
        raise ValueError('Unexpected checkpoint conditioning/frame cap')
    if args.conditioning == 'language_context' and not cfg.include_language_with_context:
        raise ValueError('Expected language + context checkpoint')
    if args.conditioning == 'language_context' and (
        cfg.language_condition_dropout_prob != 0 or cfg.context_condition_dropout_prob != 0
    ):
        raise ValueError('Expected no conditioning dropout')
    if model.batch_collator._select_conditions(False) != (True, False):
        raise ValueError('Missing context does not fall back to language')
    expected_conditions = (True, args.conditioning == 'language_context')
    if model.batch_collator._select_conditions(True) != expected_conditions:
        raise ValueError('Unexpected inference conditioning with an available context')
    atomic_json(args.output_dir / 'run_protocol.json', dict(**identity,
        all_queries=manifest['trajectories'], no_eligible_context=manifest['without_context'],
        successful_prefixes=manifest['successful_prefixes'], require_same_source_and_view=True,
        exclude_missing_context=False, missing_context_behavior='language_only',
        include_language_with_context=cfg.include_language_with_context,
        max_query_frames=cfg.max_frames, context_frames=cfg.context_frames,
        add_context_progress_tokens=cfg.add_context_progress_tokens,
        policy_ranking='all qualities; final prediction of each whole trajectory',
        pearson='successful queries only; final prediction of every prefix; last_frame_only=True',
        label_cache_used=False, batch_size=args.batch_size, decode_workers=args.decode_workers))
    all_metrics = {}
    for name, expected_rows in manifest['datasets'].items():
        dataset = load_dataset(cfg, name)
        if coverage(dataset) != expected_rows:
            raise ValueError(f'Coverage/context choices changed since preparation: {name}')
        by_id = {str(r['id']): i for i, r in enumerate(dataset.dataset)}
        for mode in ('policy_ranking', 'reward_alignment'):
            selected = [r for r in expected_rows if mode == 'policy_ranking' or r['quality_label'] == 'successful']
            records, indices = [], []
            for row in selected:
                ends = [row['num_frames']] if mode == 'policy_ranking' else range(1, row['num_frames'] + 1)
                for end in ends:
                    indices.append(dict(traj_idx=by_id[row['id']], id=row['id'],
                                        frame_indices=list(range(end)), num_frames=row['num_frames'],
                                        video_path=row['video_path'], use_frame_steps=True))
                    records.append(dict(row, metadata=dict(frame_step=end - 1)))
            # Bypass only the policy sampler's multi-quality-task gate. Keep the
            # production frame sampling, labels, deterministic context and collator.
            dataset.sampler.sample_indices = indices
            directory = args.output_dir / mode
            directory.mkdir(parents=True, exist_ok=True)
            journal = directory / f'{name}_predictions.jsonl'
            results, completed = [], set()
            if journal.exists():
                for line in journal.read_text().splitlines():
                    row = json.loads(line)
                    key = (row['id'], row['metadata']['frame_step'])
                    if key in completed:
                        raise ValueError('Duplicate journal key')
                    results.append(row)
                    completed.add(key)
            expected = {(r['id'], r['metadata']['frame_step']) for r in records}
            if not completed.issubset(expected):
                raise ValueError('Unexpected journal keys')
            pending = [i for i, r in enumerate(records) if (r['id'], r['metadata']['frame_step']) not in completed]
            with ThreadPoolExecutor(max_workers=args.decode_workers) as pool, journal.open('a') as stream:
                for start in range(0, len(pending), args.batch_size):
                    batch_indices = pending[start:start + args.batch_size]
                    batch = list(pool.map(dataset.__getitem__, batch_indices))
                    for i, sample in zip(batch_indices, batch, strict=True):
                        wanted = records[i]['eligible_context_id'] if args.conditioning == 'language_context' else None
                        actual = sample.context_trajectory.id if sample.context_trajectory is not None else None
                        if actual != wanted or sample.trajectory.id != records[i]['id']:
                            raise ValueError('Query/context differs from the frozen coverage manifest')
                    predictions = model.compute_batched_progress(batch)
                    for i, sample, pred in zip(batch_indices, batch, predictions, strict=True):
                        pred = np.asarray(pred, dtype=float)
                        if pred.ndim != 1 or len(pred) != len(sample.trajectory.frames) or not np.isfinite(pred).all():
                            raise ValueError('Invalid prediction shape/values')
                        context = sample.context_trajectory
                        record = dict(records[i], context_trajectory_id=context.id if context is not None else None,
                                      conditioning_used='language_context' if context is not None else 'language',
                                      progress_pred=pred.tolist(), target_progress=normalized_targets(sample.trajectory, cfg),
                                      data_gen_strategy=sample.trajectory.data_gen_strategy)
                        stream.write(json.dumps(json_value(record)) + '\n')
                        results.append(record)
                    stream.flush()
                    os.fsync(stream.fileno())
                    status = dict(phase='evaluating', dataset=name, mode=mode, completed=len(results),
                                  total=len(records), updated_at=time.time())
                    atomic_json(args.output_dir / 'status.json', status)
                    print(json.dumps(status), flush=True)
            if len(results) != len(expected):
                raise ValueError('Incomplete results; refusing metrics')
            atomic_json(directory / f'{name}_results.json', results)
            arrays = [dict(r, progress_pred=np.asarray(r['progress_pred']), target_progress=np.asarray(r['target_progress'])) for r in results]
            source = expected_rows[0]['data_source']
            if mode == 'policy_ranking':
                metrics, groups, details = run_policy_ranking_eval(arrays, 'absolute_wrt_total_frames', False, None, source)
                atomic_json(directory / f'{name}_task_groups.json', json_value(groups))
                atomic_json(directory / f'{name}_task_details.json', json_value(details))
            elif arrays:
                metrics, plots, _, _ = run_reward_alignment_eval_per_trajectory(
                    arrays, 'absolute_wrt_total_frames', False, None, source, True, False, last_frame_only=True)
                for plot in plots:
                    plt.close(plot)
            else:
                metrics = dict(pearson=None, reason='no_successful_trajectories')
            all_metrics.setdefault(mode, {})[name] = json_value(metrics)
            atomic_json(directory / 'metrics.json', all_metrics[mode])
            print('METRICS', name, mode, json_value(metrics), flush=True)
    atomic_json(args.output_dir / 'all_metrics.json', all_metrics)
    atomic_json(args.output_dir / 'status.json', dict(phase='complete', updated_at=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--processed-root', type=Path, default=Path('/share/cqian/robometer_processed_datasets'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--conditioning', choices=['language_context', 'language'])
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--decode-workers', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.decode_workers < 1:
        parser.error('Batch size and worker count must be positive')
    os.environ['ROBOMETER_PROCESSED_DATASETS_PATH'] = str(args.processed_root.resolve())
    if args.prepare:
        if not args.config:
            parser.error('--prepare requires --config')
        prepare(args)
    else:
        if not args.checkpoint or not args.conditioning or not args.output_dir:
            parser.error('Evaluation requires checkpoint, conditioning, and output directory')
        try:
            evaluate(args)
        except Exception as error:
            atomic_json(args.output_dir / 'status.json', dict(phase='failed', error=str(error), updated_at=time.time()))
            raise


if __name__ == '__main__':
    main()
