import pyarrow as pa

from scripts.repair_robofac_pairing import SourceRecord, repair_table_pairing


def test_repair_robofac_pairing_restores_discovery_order_metadata():
    # Discovery order is A1, B1, A2. The buggy metadata is grouped A1, A2, B1,
    # while frame paths continue to refer to discovery-numbered videos.
    records = [
        SourceRecord("a/one.mp4", "task-a", "failure", "source-a"),
        SourceRecord("b/one.mp4", "task-b", "successful", "source-b"),
        SourceRecord("a/two.mp4", "task-a", "successful", "source-a"),
    ]
    table = pa.table(
        {
            "id": ["a1", "a2", "b1"],
            "task": ["task-a", "task-a", "task-b"],
            "lang_vector": [[1.0], [2.0], [3.0]],
            "data_source": ["source-a", "source-a", "source-b"],
            "frames": [
                "robofac/batch_0000/trajectory_0000.mp4",
                "robofac/batch_0000/trajectory_0001.mp4",
                "robofac/batch_0000/trajectory_0002.mp4",
            ],
            "is_robot": [True, True, True],
            "quality_label": ["failure", "successful", "successful"],
            "partial_success": [0.0, 1.0, 1.0],
        }
    )

    repaired, report = repair_table_pairing(table, records)

    assert repaired["frames"].to_pylist() == table["frames"].to_pylist()
    assert repaired["id"].to_pylist() == ["a1", "b1", "a2"]
    assert repaired["task"].to_pylist() == ["task-a", "task-b", "task-a"]
    assert repaired["lang_vector"].to_pylist() == [[1.0], [3.0], [2.0]]
    assert repaired["quality_label"].to_pylist() == ["failure", "successful", "successful"]
    assert repaired["source_path"].to_pylist() == ["a/one.mp4", "b/one.mp4", "a/two.mp4"]
    assert report["changed_metadata_rows"] == 2
