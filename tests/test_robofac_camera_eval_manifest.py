import copy
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.eval_robofac_camera_manifest import validate_pair_manifest
from scripts.rebuild_robofac_verified_pairing import sha256


@pytest.fixture
def manifest(tmp_path):
    rows, provenance = [], []
    for key, quality in [('q', 'failure'), ('c', 'successful')]:
        video = tmp_path / f'{key}.mp4'
        video.write_bytes(key.encode())
        prefix = 'simulation_data/success_data/env/stack_error' if key == 'c' else 'simulation_data/env/view0'
        row = dict(id=key, source_path=f'{prefix}/{key}.mp4', source_sha256=key,
                   frames=str(video), task='task', quality_label=quality)
        rows.append(row)
        provenance.append(dict(row, video_sha256=sha256(video), sampled_frame_indices=[0, 1, 2]))
    parquet = tmp_path / 'data.parquet'
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    source = tmp_path / 'source.json'
    source.write_text(json.dumps(dict(trajectories=provenance)))
    return dict(complete=True, full_dataset=True, verified_parquet=str(parquet), parquet_sha256=sha256(parquet),
                source_manifest=str(source), source_manifest_sha256=sha256(source), total_trajectories=2,
                pairs=[dict(query_id='q', context_id='c', task='task', quality_label='failure', evidence={'accepted': True})],
                excluded=[dict(id='c')])


def test_verified_manifest_and_changed_video(manifest):
    rows = validate_pair_manifest(manifest)
    assert rows['q']['raw_num_frames'] == 3
    from pathlib import Path
    Path(rows['q']['frames']).write_bytes(b'wrong')
    with pytest.raises(ValueError, match='Video checksum'):
        validate_pair_manifest(manifest)


def test_rejects_unaccounted_or_duplicated_queries(manifest):
    wrong = copy.deepcopy(manifest)
    wrong['excluded'] = []
    with pytest.raises(ValueError, match='Unaccounted'):
        validate_pair_manifest(wrong)
    wrong = copy.deepcopy(manifest)
    wrong['pairs'] *= 2
    with pytest.raises(ValueError, match='Duplicate selected'):
        validate_pair_manifest(wrong)


def test_rejects_uncertified_context_and_implicit_pilot(manifest):
    wrong = copy.deepcopy(manifest)
    wrong['pairs'][0]['evidence']['accepted'] = False
    with pytest.raises(ValueError, match='Invalid certified'):
        validate_pair_manifest(wrong)
    manifest['full_dataset'] = False
    with pytest.raises(ValueError, match='full-dataset'):
        validate_pair_manifest(manifest)
    assert validate_pair_manifest(manifest, allow_subset=True)
