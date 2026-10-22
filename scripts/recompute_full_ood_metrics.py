#!/usr/bin/env python3
"""Recompute saved full-OOD prefix metrics using the original real-frame rule.

No inference or video decoding. Original metrics/protocols are backed up, and
policy-ranking metrics and prediction files are left unchanged.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from robometer.evals.compile_results import run_reward_alignment_eval_per_trajectory
from scripts.eval_full_ood_unfiltered import atomic_json
from scripts.summarize_full_ood_comparison import JOBS


RULE = ('successful queries only; last real-frame prediction of every prefix; '
        'index=min(prefix_step, len(predictions)-1); last_frame_only=False')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.root / 'coverage_manifest.json').read_text())
    updates = {}
    digests = {}
    # Validate and calculate both runs before modifying any metric files.
    for model in JOBS:
        root = args.root / model
        if json.loads((root / 'status.json').read_text())['phase'] != 'complete':
            raise ValueError(f'Run is not complete: {model}')
        original = json.loads((root / 'all_metrics.json').read_text())
        metrics = copy.deepcopy(original)
        for dataset, rows in manifest['datasets'].items():
            path = root / 'reward_alignment' / f'{dataset}_results.json'
            raw = path.read_bytes()
            digests[str(path)] = hashlib.sha256(raw).hexdigest()
            results = json.loads(raw)
            expected_rows = {r['id']: r for r in rows if r['quality_label'] == 'successful'}
            expected = {(r['id'], step) for r in expected_rows.values()
                        for step in range(r['num_frames'])}
            actual = {(r['id'], r['metadata']['frame_step']) for r in results}
            if actual != expected or len(actual) != len(results):
                raise ValueError(f'Incomplete/duplicate prefix coverage: {model}/{dataset}')
            for r in results:
                row = expected_rows[r['id']]
                for field in ('task', 'quality_label', 'video_path', 'eligible_context_id'):
                    if r[field] != row[field]:
                        raise ValueError(f'Mismatched {field}: {model}/{dataset}/{r["id"]}')
                context = row['eligible_context_id'] if model == 'context_language_step4500' else None
                if r['context_trajectory_id'] != context:
                    raise ValueError('Unexpected conditioning')
                p, t = np.asarray(r['progress_pred']), np.asarray(r['target_progress'])
                if p.ndim != 1 or p.shape != t.shape or not len(p) or not np.isfinite([p, t]).all():
                    raise ValueError('Invalid saved predictions/targets')
            # The standard compiler handles prefix selection, per-trajectory MSE
            # and Pearson. Suppress only video loading on these in-memory copies.
            arrays = [dict(r, video_path=None, progress_pred=np.asarray(r['progress_pred']),
                           target_progress=np.asarray(r['target_progress'])) for r in results]
            kwargs = dict(progress_pred_type='absolute_wrt_total_frames', is_discrete_mode=False,
                          num_bins=None, data_source=rows[0]['data_source'], use_frame_steps=True,
                          train_success_head=False)
            corrected, plots, _, _ = run_reward_alignment_eval_per_trajectory(
                arrays, last_frame_only=False, **kwargs)
            for plot in plots:
                plt.close(plot)
            if not all(np.isfinite(v) for v in corrected.values()):
                raise ValueError('Non-finite metrics')
            metrics['reward_alignment'][dataset] = corrected
            print(json.dumps(dict(model=model, dataset=dataset, trajectories=len(expected_rows),
                                  before=original['reward_alignment'][dataset], after=corrected)), flush=True)
        if metrics['policy_ranking'] != original['policy_ranking']:
            raise ValueError('Policy metrics unexpectedly changed')
        updates[model] = metrics

    for path, digest in digests.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Predictions changed while calculating: {path}')
    for model, metrics in updates.items():
        root = args.root / model
        backup = root / 'metrics_before_real_frame_recompute'
        for relative in ('all_metrics.json', 'reward_alignment/metrics.json', 'run_protocol.json'):
            destination = backup / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(root / relative, destination)
        atomic_json(root / 'reward_alignment/metrics.json', metrics['reward_alignment'])
        atomic_json(root / 'all_metrics.json', metrics)
        protocol = json.loads((root / 'run_protocol.json').read_text())
        protocol['pearson'] = RULE
        protocol['metric_recomputation'] = dict(last_frame_only=False, predictions_reused=True,
                                               inference_rerun=False, updated_at=time.time(),
                                               previous_metrics=str(backup))
        atomic_json(root / 'run_protocol.json', protocol)
    atomic_json(args.root / 'real_frame_metric_recomputation.json', dict(
        rule=RULE, prediction_sha256=digests, coverage_unchanged=True,
        policy_metrics_unchanged=True, inference_rerun=False, updated_at=time.time()))


if __name__ == '__main__':
    main()
