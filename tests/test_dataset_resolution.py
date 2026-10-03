from robometer.data.datasets.base import flatten_dataset_paths, resolve_dataset_key_groups, resolve_dataset_keys
from robometer.data.datasets.name_mapping import DS_SHORT_NAME_MAPPING


def test_libero_pi0_eval_groups_flatten_for_standard_dataset_loading():
    grouped = resolve_dataset_keys(["libero_pi0"], split="eval")

    assert grouped == [
        [
            "abraranwar_libero_rfm_libero256_90",
            "ykorkmaz_libero_failure_rfm_libero_90_failure",
        ],
        [
            "abraranwar_libero_rfm_libero256_10",
            "ykorkmaz_libero_failure_rfm_libero_10_failure",
        ],
    ]
    assert flatten_dataset_paths(grouped) == [
        "abraranwar_libero_rfm_libero256_90",
        "ykorkmaz_libero_failure_rfm_libero_90_failure",
        "abraranwar_libero_rfm_libero256_10",
        "ykorkmaz_libero_failure_rfm_libero_10_failure",
    ]


def test_resolve_separate_rbm_1m_evaluation_groups():
    groups = resolve_dataset_key_groups(["rbm-1m-id", "rbm-1m-ood"], split="eval")

    assert list(groups) == ["rbm_1m_id", "rbm_1m_ood"]
    assert "abraranwar_libero_rfm_libero256_90" in groups["rbm_1m_id"]
    assert "ykorkmaz_usc_trossen_rfm_usc_trossen" in groups["rbm_1m_ood"]


def test_mit_franka_ood_metric_name_matches_save_best_configuration():
    assert (
        DS_SHORT_NAME_MAPPING["jesbu1_rfm_new_mit_franka_rfm_rfm_new_mit_franka_rfm"]
        == "rfm_new_mit_franka_nowrist"
    )
