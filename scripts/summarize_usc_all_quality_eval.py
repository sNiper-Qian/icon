#!/usr/bin/env python3
"""Validate and summarize a completed USC all-quality prefix evaluation."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path, required=True)
    parser.add_argument('--wait-session', help='Wait for this tmux inference job to publish all_metrics.json')
    args = parser.parse_args()
    marker = args.output_dir / 'all_metrics.json'
    while not marker.exists():
        if not args.wait_session:
            raise RuntimeError('Evaluation has not completed')
        alive = subprocess.run(['tmux', 'has-session', '-t', args.wait_session], capture_output=True).returncode == 0
        if not alive and not marker.exists():
            raise RuntimeError('Inference stopped before publishing complete results')
        time.sleep(10)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from robometer.evals.compile_results import run_reward_alignment_eval_per_trajectory

    ranking = json.loads((args.output_dir / 'policy_ranking/metrics.json').read_text())
    summaries = {}
    plot_dir = args.output_dir / 'task_reward_curves'
    plot_dir.mkdir(exist_ok=True)
    colors = {'successful': '#2a9d51', 'suboptimal': '#e9a11d', 'failure': '#d14646'}
    for ds in ('usc_franka', 'usc_xarm'):
        rows = json.loads((args.output_dir / f'policy_ranking/{ds}_results.json').read_text())
        old = json.loads((args.reference_dir / f'policy_ranking/{ds}_results.json').read_text())
        identity = lambda row: (row['id'], row['task'], row['quality_label'], row['metadata']['frame_step'])
        expected = {identity(row) for row in old}
        actual = {identity(row) for row in rows}
        if actual != expected or len(rows) != len(actual):
            raise ValueError(f'{ds}: missing, duplicate, or unexpected query/prefix relative to reference')
        groups = defaultdict(list)
        for row in rows:
            if not np.isfinite(row['progress_pred']).all():
                raise ValueError('Nonfinite progress predictions')
            groups[row['id']].append(row)
        quality_counts = Counter()
        successful = []
        by_task = defaultdict(list)
        for trajectory_id, trajectory in groups.items():
            trajectory.sort(key=lambda r: r['metadata']['frame_step'])
            steps = [r['metadata']['frame_step'] for r in trajectory]
            if steps != list(range(32)):
                raise ValueError(f'{trajectory_id}: expected all 32 prefixes including final frame')
            quality = trajectory[0]['quality_label']
            quality_counts[quality] += 1
            by_task[trajectory[0]['task']].append(trajectory)
            if quality == 'successful':
                successful.extend(dict(r, progress_pred=np.asarray(r['progress_pred']),
                                       target_progress=np.asarray(r['target_progress'])) for r in trajectory)
        metrics, plots, _, _ = run_reward_alignment_eval_per_trajectory(
            successful, 'absolute_wrt_total_frames', False, None, ds, True, False)
        for figure in plots:
            plt.close(figure)
        summaries[ds] = dict(
            trajectories=len(groups), tasks=len(by_task), quality_counts=dict(quality_counts),
            prefix_inferences=len(rows), query_and_prefix_identity_matches_reference=True,
            pearson_success_only=float(metrics['pearson']),
            kendall_last=ranking[f'{ds}/kendall_last'],
            min_success_failure_diff_last=ranking[f'{ds}/min_succ_fail_diff_last'],
            max_success_failure_diff_last=ranking[f'{ds}/max_succ_fail_diff_last'],
        )
        for index, (task, trajectories) in enumerate(sorted(by_task.items()), 1):
            fig, axis = plt.subplots(figsize=(9, 5))
            for trajectory in trajectories:
                row = trajectory[0]
                values = [float(r['progress_pred'][-1]) for r in trajectory]
                axis.plot(range(32), values, color=colors[row['quality_label']], alpha=.8,
                          label=f"{row['quality_label']} {row['id'][:8]}")
            axis.set(title=f'{ds}: {task}', xlabel='Frame index in the processed trajectory',
                     ylabel='Predicted progress at the end of each prefix', ylim=(-.03, 1.03))
            axis.legend(fontsize=8)
            axis.grid(alpha=.2)
            fig.tight_layout()
            fig.savefig(plot_dir / f'{ds}_task_{index:02d}.png', dpi=130)
            plt.close(fig)
    (args.output_dir / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    lines = ['# USC all-quality evaluation: language + context, step 4500', '',
             'Processed backend; strict same-source/view successful contexts. '
             'Eight query frames per prefix and eight full-context frames. '
             'All 32 prefix endpoints are evaluated. Pearson uses successful trajectories only.', '',
             '| Dataset | Tasks | Trajectories | Pearson (success only) | Kendall (last) | Min success−failure | Max success−failure |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for ds, s in summaries.items():
        lines.append(f"| {ds} | {s['tasks']} | {s['trajectories']} | {s['pearson_success_only']:.4f} | "
                     f"{s['kendall_last']:.4f} | {s['min_success_failure_diff_last']:.4f} | {s['max_success_failure_diff_last']:.4f} |")
    (args.output_dir / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
