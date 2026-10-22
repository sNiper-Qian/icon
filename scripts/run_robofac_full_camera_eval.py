#!/usr/bin/env python3
"""Wait for the full source/camera audit, evaluate both pinned checkpoints, report."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.rebuild_robofac_verified_pairing import atomic_json


CHECKPOINTS = {
    'context_step5250': ('language_context', 'logs/rbm_1m_context_processed_alignment_dtw_label_resumed_750/ckpt-avg-5metrics=0.6369_step=5250'),
    'language_step4750': ('language', 'logs/rbm_1m_language_processed_full_parameter/ckpt-avg-5metrics=0.6773_step=4750'),
}


def policy_metric(metrics, name):
    """The direct evaluator writes bare keys; older baseline exports prefix them."""
    if name in metrics:
        return metrics[name]
    return metrics[f'robofac/{name}']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--batch-size', type=int, default=2)
    args = parser.parse_args()
    gpus = args.gpus.split(',')
    if len(gpus) != 2:
        parser.error('Provide two GPU indices')
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    status = args.audit_dir / 'evaluation_status.json'
    pairs = args.audit_dir / 'pairs.json'
    while not pairs.exists():
        atomic_json(status, dict(phase='waiting_for_complete_source_and_camera_audit', updated_at=time.time()))
        print('Waiting for complete source-verified camera manifest', flush=True)
        if (subprocess.run(['tmux', 'has-session', '-t', 'robofac_camera_audit'], capture_output=True).returncode
                and not pairs.exists()):
            atomic_json(status, dict(phase='failed', error='camera_audit_stopped', updated_at=time.time()))
            raise RuntimeError('Camera audit stopped without a complete manifest; inspect /tmp/robofac_full_camera_audit.log')
        time.sleep(30)
    manifest = json.loads(pairs.read_text())
    if not manifest.get('complete') or not manifest.get('full_dataset'):
        atomic_json(status, dict(phase='failed', error='incomplete_manifest', updated_at=time.time()))
        raise ValueError('Cannot launch full evaluation on an incomplete or pilot manifest')
    # Context selection is frozen before either checkpoint sees any query.
    jobs = []
    for gpu, (name, (conditioning, checkpoint)) in zip(gpus, CHECKPOINTS.items(), strict=True):
        directory = args.audit_dir / name
        directory.mkdir(exist_ok=True)
        log = (directory / 'evaluation.log').open('a')
        command = [sys.executable, '-u', 'scripts/eval_robofac_camera_manifest.py',
                   '--checkpoint', checkpoint, '--pairs', str(pairs), '--output-dir', str(directory),
                   '--expected-conditioning', conditioning, '--batch-size', str(args.batch_size)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   PYTHONPATH='.', MPLBACKEND='Agg')
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        jobs.append((name, process, log))
        print(f'Started {name} on GPU {gpu}, pid={process.pid}', flush=True)
    while any(process.poll() is None for _, process, _ in jobs):
        atomic_json(status, dict(phase='evaluating', jobs={name: dict(pid=p.pid, exit_code=p.poll()) for name, p, _ in jobs}, updated_at=time.time()))
        time.sleep(30)
    for name, process, log in jobs:
        log.close()
        if process.returncode:
            atomic_json(status, dict(phase='failed', error=f'{name}: exit {process.returncode}', updated_at=time.time()))
            raise RuntimeError(f'{name} failed with exit code {process.returncode}; see its evaluation.log')
    comparison = {}
    for name in CHECKPOINTS:
        directory = args.audit_dir / name
        reward = json.loads((directory / 'reward_alignment/metrics.json').read_text())
        policy = json.loads((directory / 'policy_ranking/metrics.json').read_text())
        comparison[name] = dict(pearson=reward['pearson'], kendall=policy_metric(policy, 'kendall_last'),
                                min_success_failure_diff=policy_metric(policy, 'min_succ_fail_diff_last'),
                                max_success_failure_diff=policy_metric(policy, 'max_succ_fail_diff_last'))
    atomic_json(args.audit_dir / 'comparison.json', comparison)
    lines = ['# Full source-verified RoboFAC evaluation', '',
             f"Eligible queries: {len(manifest['pairs'])}/{manifest['total_trajectories']}; "
             f"tasks: {manifest['eligible_tasks']}; qualities: {manifest['eligible_by_quality']}.", '',
             'Identical queries and successful distinct contexts for both checkpoints. '
             'Same-view means direct stationary-background evidence or checksum-bound manual review; '
             'it is not camera-extrinsic calibration. Unknown matches are excluded.', '',
             'Pearson: successful trajectories only, prefix evaluation. Kendall and success/failure '
             'gaps: eligible quality groups, final reward of whole-trajectory inference.', '',
             '| Checkpoint | Pearson | Kendall (last) | Min success−failure | Max success−failure |',
             '|---|---:|---:|---:|---:|']
    for name, values in comparison.items():
        lines.append('| ' + name + ' | ' + ' | '.join(f'{value:.6f}' for value in values.values()) + ' |')
    (args.audit_dir / 'comparison.md').write_text('\n'.join(lines) + '\n')
    atomic_json(status, dict(phase='complete', comparison=comparison, updated_at=time.time()))
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        # Traceback remains in the tmux log; never publish partial metrics as complete.
        raise
