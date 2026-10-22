#!/usr/bin/env python3
"""Render saved USC prefix predictions and their deterministic context frames (CPU only)."""

import argparse
from collections import defaultdict
from dataclasses import fields
import html
import json
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import yaml


COLORS = {'successful': '#218751', 'suboptimal': '#b57b00', 'failure': '#cf4141'}


def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/' + name, size)


def thumbnail(frame, size):
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert('RGB')
    return ImageOps.pad(image, size, method=Image.Resampling.LANCZOS, color='#e8edf2')


def render(query, context, context_indices, rewards, task, quality, dataset, query_id,
           context_id, checkpoint_name, output, duration_ms):
    base = Image.new('RGB', (1120, 820), '#f5f7fa')
    draw = ImageDraw.Draw(base)
    draw.text((18, 10), task, font=font(23, True), fill='#192d40')
    draw.text((18, 44), f'{dataset} | {checkpoint_name} | LANGUAGE + CONTEXT',
              font=font(16), fill='#425b70')
    draw.text((18, 72), f'Successful context {context_id[:12]} | all 8 model input frames, fixed across prefixes',
              font=font(17, True), fill='#218751')
    for i, (frame, source_index) in enumerate(zip(context, context_indices)):
        x, y = 18 + (i % 4) * 276, 102 + (i // 4) * 170
        base.paste(thumbnail(frame, (258, 145)), (x, y))
        draw.text((x, y + 146), f'Context frame {source_index + 1}', font=font(13), fill='#425b70')
    color = COLORS[quality]
    draw.text((18, 447), f'Query: {quality} | {query_id[:12]}', font=font(18, True), fill=color)
    draw.text((602, 447), 'Progress predicted at each prefix endpoint', font=font(17, True), fill='#192d40')
    left, right, top, bottom = 642, 1090, 490, 738
    for value in np.linspace(0, 1, 5):
        y = bottom - float(value) * (bottom - top)
        draw.line((left, y, right, y), fill='#d9e0e6')
        draw.text((600, y - 9), f'{value:.2f}', font=font(14), fill='#425b70')
    for index in (0, 7, 15, 23, 31):
        x = left + index / (len(query) - 1) * (right - left)
        draw.line((x, top, x, bottom), fill='#e3e8ed')
        draw.text((x - 5, bottom + 6), str(index + 1), font=font(14), fill='#425b70')
    draw.text((742, 766), 'Query frame (stored 32-frame clip)', font=font(15), fill='#425b70')
    draw.text((18, 790), 'Prefix sampled/padded to 8 query images. Full context shown above; no future query frames used.',
              font=font(15), fill='#425b70')
    points = [(left + i / (len(query) - 1) * (right - left), bottom - float(v) * (bottom - top))
              for i, v in enumerate(rewards)]
    animation = []
    for index, frame in enumerate(query):
        image = base.copy()
        image.paste(thumbnail(frame, (550, 309)), (18, 476))
        draw = ImageDraw.Draw(image)
        draw.rectangle((18, 752, 568, 785), fill='#192d40')
        draw.text((28, 759), f'Query frame {index + 1}/{len(query)} | predicted progress {rewards[index]:.3f}',
                  font=font(17), fill='white')
        if index:
            draw.line(points[:index + 1], fill=color, width=4)
        x, y = points[index]
        draw.line((x, top, x, bottom), fill='#8095a7', width=1)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        animation.append(image)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation[0].save(output, save_all=True, append_images=animation[1:], duration=duration_ms,
                      loop=0, optimize=False, disposal=2)
    animation[-1].save(output.with_suffix('.png'))
    with Image.open(output) as check:
        if check.n_frames != len(query):
            raise ValueError(f'GIF missing frames: {output}')
        check.seek(check.n_frames - 1)
        check.load()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--reference-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--duration-ms', type=int, default=160)
    args = parser.parse_args()
    protocol = json.loads((args.eval_dir / 'run_protocol.json').read_text())
    if protocol['conditioning'] != 'language_and_context':
        raise ValueError('This renderer expects language + context conditioning')
    os.environ['ROBOMETER_PROCESSED_DATASETS_PATH'] = protocol['processed_dataset_root']
    from robometer.configs.experiment_configs import DataConfig
    from robometer.data.datasets.custom_eval import CustomEvalDataset
    from robometer.data.datasets.base import has_same_source_and_view, evenly_spaced_subsample_indices
    from robometer.data.datasets.helpers import load_frames_from_npz

    raw_cfg = yaml.safe_load(Path(protocol['checkpoint_config']).read_text())['data']
    if not raw_cfg['include_language_with_context'] or raw_cfg['conditioning_mode'] != 'language_context':
        raise ValueError('Checkpoint conditioning differs from saved run protocol')
    selections = json.loads(args.reference_manifest.read_text())['items']
    fields_allowed = {f.name for f in fields(DataConfig)}
    manifest = dict(checkpoint=protocol['checkpoint'], conditioning=protocol['conditioning'],
                    source_eval=str(args.eval_dir), reference_manifest=str(args.reference_manifest),
                    require_same_source_and_view=True, duration_ms=args.duration_ms, items=[])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ds in ('usc_franka', 'usc_xarm'):
        chosen = [row for row in selections if row['dataset'] == ds]
        if not chosen:
            continue
        rows = json.loads((args.eval_dir / f'policy_ranking/{ds}_results.json').read_text())
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['id']].append(row)
        dataset_name = f'aliangdw_{ds}_policy_ranking_{ds}_policy_ranking'
        cfg = DataConfig(**{k: v for k, v in raw_cfg.items() if k in fields_allowed})
        cfg.dataset_type = 'rbm'
        cfg.dataset_backend = 'processed'
        cfg.eval_datasets = [dataset_name]
        cfg.require_same_source_and_view = True
        cfg.progress_pred_type = 'absolute_wrt_total_frames'
        cfg.dtw_label_cache_path = None
        cfg.dtw_pair_cache_require_hit = False
        dataset = CustomEvalDataset('policy_ranking', cfg, verbose=False, sampler_kwargs=dict(
            random_seed=42, require_context_trajectory=True, num_examples_per_quality_pr=None,
            num_partial_successes=1_000_000_000, max_tasks=None, use_frame_steps=True, pad_frames=True))
        by_id = {str(row['id']): row for row in dataset.dataset}
        prefix_indices = {(str(item['id']), item['frame_indices'][-1]): i
                          for i, item in enumerate(dataset.sampler.sample_indices)}
        for selection in chosen:
            query_id = selection['trajectory_id']
            trajectory = sorted(grouped[query_id], key=lambda row: row['metadata']['frame_step'])
            query_row = by_id[query_id]
            task, quality = query_row['task'], query_row['quality_label']
            if (task, quality) != (selection['task'], selection['quality']):
                raise ValueError('Reference task/quality does not match reconstructed metadata')
            query_frames = load_frames_from_npz(query_row['frames'])
            steps = [row['metadata']['frame_step'] for row in trajectory]
            if steps != list(range(len(query_frames))) or len(query_frames) != 32:
                raise ValueError(f'Incomplete prefix results for {query_id}')
            if any((r['task'], r['quality_label'], r['video_path']) !=
                   (task, quality, query_row['frames']) for r in trajectory):
                raise ValueError('Saved result identities do not match rendered data')
            last = dataset[prefix_indices[(query_id, len(query_frames) - 1)]]
            first = dataset[prefix_indices[(query_id, 0)]]
            context = last.context_trajectory
            if context is None or first.context_trajectory.id != context.id:
                raise ValueError('Cannot reconstruct a stable context')
            context_row = by_id[str(context.id)]
            if context.id == query_id or context.quality_label != 'successful' or context.task != task:
                raise ValueError('Context is not a distinct same-task success')
            if not has_same_source_and_view(query_row, context_row):
                raise ValueError('Context failed source/view matching')
            context_full = load_frames_from_npz(context_row['frames'])
            context_indices = evenly_spaced_subsample_indices(len(context_full), cfg.context_frames)
            context_frames = np.asarray(context.frames)
            if not np.array_equal(context_frames, context_full[context_indices]):
                raise ValueError('Rendered context differs from actual dataset input')
            rewards = [float(row['progress_pred'][-1]) for row in trajectory]
            if not np.isfinite(rewards).all():
                raise ValueError('Nonfinite reward')
            slug = re.sub(r'[^a-z0-9]+', '_', task.lower()).strip('_')
            output = args.output_dir / ds / slug / f'{quality}_{query_id}.gif'
            render(query_frames, context_frames, context_indices, rewards, task, quality, ds,
                   query_id, str(context.id), 'step 4500', output, args.duration_ms)
            manifest['items'].append(dict(dataset=ds, task=task, quality=quality, trajectory_id=query_id,
                source_video=query_row['frames'], context_id=str(context.id), context_video=context_row['frames'],
                context_frame_indices=context_indices, prefix_endpoints=steps, progress=rewards,
                num_frames=len(query_frames), output=str(output.resolve())))
            print(f'Rendered {len(manifest["items"])}/{len(selections)}: {output}', flush=True)
    expected = {(s['dataset'], s['trajectory_id']) for s in selections}
    actual = {(s['dataset'], s['trajectory_id']) for s in manifest['items']}
    if actual != expected or len(actual) != len(manifest['items']):
        raise ValueError('Rendered selection differs from reference')
    manifest['count'] = len(manifest['items'])
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    cards = []
    for item in manifest['items']:
        relative = Path(item['output']).relative_to(args.output_dir.resolve()).as_posix()
        caption = html.escape(f'{item["dataset"]}: {item["task"]} — {item["quality"]}')
        cards.append(f'<article><h3>{caption}</h3><a href="{relative}"><img loading="lazy" src="{relative}"></a></article>')
    page = '<!doctype html><meta charset="utf-8"><title>USC step 4500 reward GIFs</title>'
    page += '<style>body{font:16px sans-serif;max-width:1200px;margin:24px auto;background:#f5f7fa}img{width:100%}article{margin:32px 0}</style>'
    page += '<h1>USC step 4500 — language + context</h1><p>Same 24 selected queries as the prior render. Fixed successful context: 8 model input frames. Query: all 32 stored frames. Curves: saved prefix-endpoint predictions. Playback: 160 ms/frame, not original capture FPS.</p>'
    (args.output_dir / 'index.html').write_text(page + ''.join(cards))
    print(f'Complete: {manifest["count"]} GIFs. Gallery: {args.output_dir / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
