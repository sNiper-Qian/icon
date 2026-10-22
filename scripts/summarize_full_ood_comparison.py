#!/usr/bin/env python3
"""Wait for the two unfiltered OOD runs, verify coverage, and produce a comparison."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import time

from scripts.eval_full_ood_unfiltered import atomic_json


JOBS = {'context_language_step4500': 'ood_full_context_language_4500',
        'language_step4750': 'ood_full_language_4750'}
NAMES = {
    'ykorkmaz_usc_trossen_rfm_usc_trossen': 'USC Trossen',
    'jesbu1_rfm_new_mit_franka_rfm_rfm_new_mit_franka_rfm': 'MIT Franka',
    'jesbu1_utd_so101_clean_policy_ranking_top_utd_so101_clean_policy_ranking_top': 'UTD SO101 (top)',
    'aliangdw_usc_xarm_policy_ranking_usc_xarm_policy_ranking': 'USC XArm',
    'aliangdw_usc_franka_policy_ranking_usc_franka_policy_ranking': 'USC Franka',
    'jesbu1_usc_koch_p_ranking_rfm_usc_koch_p_ranking_all': 'USC Koch',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    while True:
        statuses = {}
        for name, session in JOBS.items():
            status_path = args.root / name / 'status.json'
            status = json.loads(status_path.read_text()) if status_path.exists() else dict(phase='loading')
            if status['phase'] == 'failed':
                raise RuntimeError(f'{name} failed: {status}')
            if status['phase'] != 'complete':
                alive = subprocess.run(['tmux', 'has-session', '-t', session], capture_output=True).returncode == 0
                if not alive:
                    raise RuntimeError(f'{session} stopped without a complete evaluation')
            statuses[name] = status
        atomic_json(args.root / 'comparison_status.json', dict(phase='waiting', jobs=statuses, updated_at=time.time()))
        if all(s['phase'] == 'complete' for s in statuses.values()):
            break
        time.sleep(20)
    manifest = json.loads((args.root / 'coverage_manifest.json').read_text())
    all_metrics = {name: json.loads((args.root / name / 'all_metrics.json').read_text()) for name in JOBS}
    protocols = {name: json.loads((args.root / name / 'run_protocol.json').read_text()) for name in JOBS}
    pearson_rules = {protocol['pearson'] for protocol in protocols.values()}
    if len(pearson_rules) != 1:
        raise ValueError('Cannot compare checkpoints with different Pearson selection rules')
    pearson_rule = next(iter(pearson_rules))
    comparison = {}
    for dataset, rows in manifest['datasets'].items():
        by_id = {r['id']: r for r in rows}
        observed = {}
        for name in JOBS:
            observed[name] = {}
            for mode in ('policy_ranking', 'reward_alignment'):
                results = json.loads((args.root / name / mode / f'{dataset}_results.json').read_text())
                selected = [r for r in rows if mode == 'policy_ranking' or r['quality_label'] == 'successful']
                expected = {(r['id'], end) for r in selected for end in (
                    [r['num_frames'] - 1] if mode == 'policy_ranking' else range(r['num_frames']))}
                actual = {(r['id'], r['metadata']['frame_step']): r for r in results}
                if set(actual) != expected or len(actual) != len(results):
                    raise ValueError(f'Incomplete or duplicated coverage: {name}/{dataset}/{mode}')
                for row in results:
                    identity = by_id[row['id']]
                    for field in ('task', 'quality_label', 'video_path', 'eligible_context_id'):
                        if row[field] != identity[field]:
                            raise ValueError(f'Unexpected {field} for {row["id"]}')
                    context_id = identity['eligible_context_id'] if name == 'context_language_step4500' else None
                    if row['context_trajectory_id'] != context_id:
                        raise ValueError('Unexpected conditioning context')
                observed[name][mode] = actual
        first, second = observed.values()
        for mode in first:
            for key in first[mode]:
                if first[mode][key]['target_progress'] != second[mode][key]['target_progress']:
                    raise ValueError(f'Different target/frame sampling between checkpoints: {dataset}/{mode}/{key}')
        entry = dict(trajectories=len(rows), without_context=sum(r['eligible_context_id'] is None for r in rows),
                     successful_trajectories=sum(r['quality_label'] == 'successful' for r in rows), models={})
        for name in JOBS:
            metrics = all_metrics[name]
            policy = metrics['policy_ranking'][dataset]
            reward = metrics['reward_alignment'][dataset]
            entry['models'][name] = dict(pearson=reward.get('pearson'), kendall=policy.get('kendall_last'),
                min_success_failure_diff=policy.get('min_succ_fail_diff_last'),
                max_success_failure_diff=policy.get('max_succ_fail_diff_last'))
        comparison[dataset] = entry
    macro = {}
    for name in JOBS:
        values = [entry['models'][name] for entry in comparison.values()]
        macro[name] = {}
        for key in ('pearson', 'kendall'):
            valid = [v[key] for v in values if v[key] is not None and math.isfinite(v[key])]
            macro[name][key] = sum(valid) / len(valid) if valid else None
        minima = [v['min_success_failure_diff'] for v in values if v['min_success_failure_diff'] is not None]
        maxima = [v['max_success_failure_diff'] for v in values if v['max_success_failure_diff'] is not None]
        macro[name]['min_success_failure_diff'] = min(minima) if minima else None
        macro[name]['max_success_failure_diff'] = max(maxima) if maxima else None
    atomic_json(args.root / 'comparison.json', dict(datasets=comparison, macro_correlation_and_global_gap_extrema=macro,
        identical_query_and_target_coverage=True, include_utd=True, exclude_missing_context=False,
        pearson_rule=pearson_rule))
    lines = ['# Full unfiltered RBM OOD comparison', '',
        f"All {manifest['trajectories']} queries retained across six datasets, including UTD. "
        f"{manifest['without_context']} queries lack a distinct strict context: step 4500 uses language only on those; "
        'otherwise it uses language + context. Step 4750 uses language only on every query.', '',
        f'Pearson: mean per-successful-trajectory correlation. Selection rule: {pearson_rule}. '
        'Kendall: repository policy-ranking metric (quality-combination tau-a, then task mean). '
        'Min/max: extrema of task mean-success minus mean-failure final reward. '
        'Single-quality tasks are scored but cannot contribute ranking metrics. '
        'Query frames capped at eight; all stored prefix endpoints are included. No DTW targets are used.', '',
        '| Dataset | Model | Queries | No context | Pearson | Kendall | Min success−failure | Max success−failure |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    fmt = lambda value: f'{value:.6f}' if value is not None else 'N/A'
    for dataset, entry in comparison.items():
        for name, metrics in entry['models'].items():
            lines.append(f"| {NAMES.get(dataset, dataset)} | {name} | {entry['trajectories']} | {entry['without_context']} | "
                         + ' | '.join(fmt(v) for v in metrics.values()) + ' |')
    lines += ['', '## Macro correlations and global task-gap extrema', '',
              '| Model | Macro Pearson | Macro Kendall | Global min gap | Global max gap |',
              '|---|---:|---:|---:|---:|']
    for name, metrics in macro.items():
        lines.append('| ' + name + ' | ' + ' | '.join(fmt(v) for v in metrics.values()) + ' |')
    (args.root / 'comparison.md').write_text('\n'.join(lines) + '\n')
    atomic_json(args.root / 'comparison_status.json', dict(phase='complete', updated_at=time.time()))
    print(json.dumps(macro, indent=2), flush=True)


if __name__ == '__main__':
    main()
