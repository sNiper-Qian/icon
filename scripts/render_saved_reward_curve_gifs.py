#!/usr/bin/env python3
"""Render saved prefix rewards as a static curve next to an animated query video."""

import argparse
from collections import defaultdict
import html
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


COLORS = {'successful': '#2ca02c', 'suboptimal': '#ff7f0e', 'failure': '#d62728'}


def plot_image(values, task, quality, label, height):
    """Match the reference's 800-pixel plot, axes, title, and reward statistics."""
    fig = plt.figure(figsize=(8, height / 100), dpi=100)
    ax = fig.add_axes([0.094, 0.136, 0.885, 0.745])
    ax.plot(np.arange(1, len(values) + 1), values, '.-', color=COLORS[quality], linewidth=2)
    ax.set(xlim=(1, len(values)), ylim=(0, 1),
           xlabel='Observed trajectory frames (prefix length)', ylabel='Predicted reward',
           title=f'{task}\n{quality} | {label}')
    ax.grid(alpha=0.25)
    ax.text(0.01, 0.02, f'start={values[0]:.3f}   end={values[-1]:.3f}   '
            f'min={min(values):.3f}   max={max(values):.3f}', transform=ax.transAxes, fontsize=9)
    fig.canvas.draw()
    result = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB')
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--reference-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    selection = json.loads(args.reference_manifest.read_text())
    if not isinstance(selection, list):
        raise ValueError('Expected the language-step4750 list-format rendering manifest')
    protocol = json.loads((args.eval_dir / 'run_protocol.json').read_text())
    grouped = {}
    for dataset in sorted({item['dataset'] for item in selection}):
        rows = json.loads((args.eval_dir / f'policy_ranking/{dataset}_results.json').read_text())
        groups = defaultdict(list)
        for row in rows:
            groups[str(row['id'])].append(row)
        grouped[dataset] = groups

    manifest = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for item in selection:
        dataset, trajectory_id = item['dataset'], str(item['id'])
        trajectory = sorted(grouped[dataset][trajectory_id], key=lambda r: r['metadata']['frame_step'])
        row = trajectory[0]
        task, quality, video_path = row['task'], row['quality_label'], row['video_path']
        if (task, quality) != (item['task'], item['quality_label']):
            raise ValueError('Task or quality differs from reference selection')
        if any((r['task'], r['quality_label'], r['video_path']) != (task, quality, video_path)
               for r in trajectory):
            raise ValueError('Inconsistent per-prefix query identity')
        with np.load(video_path, allow_pickle=False) as archive:
            query = archive['frames']
        if query.dtype != np.uint8 or query.ndim != 4 or query.shape[-1] != 3:
            raise ValueError(f'Unsupported video shape/dtype: {video_path}')
        endpoints = [int(r['metadata']['frame_step']) for r in trajectory]
        if endpoints != list(range(len(query))) or len(query) != item['num_frames']:
            raise ValueError(f'Missing or duplicated prefix endpoints for {trajectory_id}')
        values = [float(r['progress_pred'][-1]) for r in trajectory]
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite saved reward')
        with Image.open(item['gif']) as reference:
            width, height = reference.size
            duration = reference.info['duration']
            if reference.n_frames != len(query) or width <= 800:
                raise ValueError('Reference GIF does not match query frame count/layout')
        plot = plot_image(values, task, quality, args.label, height)
        output_frames = []
        for frame in query:
            image = Image.new('RGB', (width, height), 'white')
            image.paste(plot, (0, 0))
            video = Image.fromarray(frame).resize((width - 800, height), Image.Resampling.LANCZOS)
            image.paste(video, (800, 0))
            output_frames.append(image)
        slug = re.sub(r'[^a-z0-9]+', '_', task.lower()).strip('_')
        output = args.output_dir / dataset / slug / f'{quality}_{trajectory_id}.gif'
        if output.exists():
            raise FileExistsError(f'Refusing to replace an existing render: {output}')
        output.parent.mkdir(parents=True, exist_ok=True)
        output_frames[0].save(output, save_all=True, append_images=output_frames[1:],
                              duration=duration, loop=0, disposal=2, optimize=False)
        output_frames[-1].save(output.with_suffix('.png'))
        # Validate playback and endpoints; Pillow can merge identical consecutive frames.
        with Image.open(output) as check:
            if check.n_frames != len(query):
                raise ValueError(f'Output frame count differs from query: {output}')
            check.seek(len(query) - 1)
            check.load()
            if check.info['duration'] != duration:
                raise ValueError('Playback duration differs from reference')
        manifest.append(dict(dataset=dataset, task=task, quality_label=quality, id=trajectory_id,
            num_frames=len(query), initial_reward=values[0], final_reward=values[-1],
            min_reward=min(values), max_reward=max(values), gif=str(output.resolve()),
            source_video=video_path, prefix_endpoints=endpoints, rewards=values,
            duration_ms=duration, size=[width, height]))
        print(f'Rendered {len(manifest)}/{len(selection)}: {output}', flush=True)
    if len({(r['dataset'], r['id']) for r in manifest}) != len(selection):
        raise ValueError('Duplicate selected query')
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.output_dir / 'render_protocol.json').write_text(json.dumps(dict(
        source_eval=str(args.eval_dir), checkpoint=protocol['checkpoint'], conditioning=protocol['conditioning'],
        reference_manifest=str(args.reference_manifest), layout='static reward curve left, animated query right',
        context_panel_shown=False, model_inference_rerun=False, label=args.label), indent=2) + '\n')
    page = '<!doctype html><meta charset="utf-8"><title>USC reward curves — step 4500</title>'
    page += '<style>body{font:16px sans-serif;max-width:1452px;margin:24px auto;padding:0 16px}img{max-width:100%}article{margin:32px 0}</style>'
    page += f'<h1>{html.escape(args.label)}</h1><p>Same 24 queries and layout as the language-step4750 gallery. '
    page += 'Full reward curve on the left, query video on the right. Playback: 2 FPS (500 ms/frame). '
    page += 'These predictions used both language and successful context; the context is not displayed in this layout.</p>'
    for item in manifest:
        relative = Path(item['gif']).relative_to(args.output_dir.resolve()).as_posix()
        caption = html.escape(f'{item["dataset"]}: {item["task"]} — {item["quality_label"]}')
        page += f'<article><h3>{caption}</h3><a href="{relative}"><img loading="lazy" src="{relative}"></a></article>'
    (args.output_dir / 'index.html').write_text(page)
    print(f'Complete: {len(manifest)} GIFs. Gallery: {args.output_dir / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
