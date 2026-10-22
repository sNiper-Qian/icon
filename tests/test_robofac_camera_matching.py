import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from robometer.data.robofac_camera_matching import CameraCheckConfig, compare_features, static_features, video_features
from robometer.data.robofac_camera_views import VERIFIED_CAMERA_VIEWS
from scripts.prepare_robofac_camera_eval import choose_context, environment


def features():
    rng = np.random.default_rng(17)
    points = np.array([(x, y) for y in (35, 90, 230, 285) for x in (35, 75, 115, 205, 245, 285)], np.float32)
    return dict(points=points, descriptors=rng.random((len(points), 128), dtype=np.float32))


def test_geometry_accepts_identity_and_rejects_shift():
    a = features()
    b = copy.deepcopy(a)
    assert compare_features(a, b, CameraCheckConfig())['accepted']
    b['points'] += np.array([15, 0])
    assert not compare_features(a, b, CameraCheckConfig())['accepted']


def test_low_texture_and_small_spatial_support_fail_closed():
    a = features()
    short = {k: v[:10] for k, v in a.items()}
    assert not compare_features(short, short, CameraCheckConfig())['accepted']
    a['points'] /= 10
    assert not compare_features(a, a, CameraCheckConfig())['accepted']


def test_static_background_ignores_moving_central_object():
    cv2.setNumThreads(1)
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, (320, 320, 3), dtype=np.uint8)
    a, b = [], []
    for n in range(5):
        x, y = image.copy(), image.copy()
        x[120:200, 120:200] = 20*n
        y[110:210, 110:210] = 255-20*n
        a.append(x)
        b.append(y)
    config = CameraCheckConfig()
    fa, fb = static_features(a, config), static_features(b, config)
    assert compare_features(fa, fb, config)['accepted']
    assert not compare_features(fa, static_features([np.roll(f, 12, axis=1) for f in b], config), config)['accepted']


def test_pairs_require_same_task_environment_distinct_success():
    q = dict(id='q', source_path='simulation_data/env/view0/q.mp4', source_sha256='q', task='task', quality_label='failure')
    c = dict(id='c', source_path='simulation_data/success_data/env/stack_error/c.mp4', source_sha256='c', task='task', quality_label='successful')
    f = {'q': features(), 'c': features()}
    assert environment(q) == environment(c)
    assert choose_context(q, [c], f, CameraCheckConfig())[0] == c
    for field, value in [('id', 'q'), ('source_sha256', 'q'), ('task', 'other'), ('quality_label', 'failure'), ('source_path', 'simulation_data/other/view0/c.mp4')]:
        wrong = dict(c, **{field: value})
        assert choose_context(q, [wrong], f, CameraCheckConfig())[0] is None


def test_manual_review_is_bound_to_source_checksum():
    records = [(p, r) for p, r in VERIFIED_CAMERA_VIEWS.items() if 'UprightStack-gen1/' in p]
    q = dict(id='q', source_path=records[0][0], source_sha256=records[0][1]['source_sha256'], task='task', quality_label='failure')
    c = dict(id='c', source_path=records[1][0], source_sha256=records[1][1]['source_sha256'], task='task', quality_label='successful')
    empty = {k: v[:0] for k, v in features().items()}
    f = {'q': empty, 'c': empty}
    assert choose_context(q, [c], f, CameraCheckConfig())[1]['reason'] == 'source_bound_manual_review'
    c['source_sha256'] = 'wrong'
    assert choose_context(q, [c], f, CameraCheckConfig())[0] is None


@pytest.mark.parametrize('task_index', [2, 3, 9])
def test_known_real_cross_camera_failure_pairs_are_rejected(task_index):
    manifest = Path('visualizations/robofac_10_tasks_success_failure_language_vs_context_verified/manifest.json')
    if not manifest.exists():
        pytest.skip('Local reviewed video regression fixtures unavailable')
    task = next(t for t in json.loads(manifest.read_text())['tasks'] if t['task_index'] == task_index)
    pair = next(r for r in task['trajectories'] if r['display_quality'] == 'failure')
    if not all(Path(pair[k]).exists() for k in ('video_path', 'context_video_path')):
        pytest.skip('Reviewed videos unavailable')
    config = CameraCheckConfig()
    evidence = compare_features(video_features(pair['video_path'], config), video_features(pair['context_video_path'], config), config)
    assert not evidence['accepted'], evidence
