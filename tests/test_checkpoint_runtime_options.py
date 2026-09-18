import yaml

from robometer.configs.experiment_configs import ExperimentConfig
from robometer.utils.save import update_cfg_with_pretrained_ckpt


def test_checkpoint_does_not_override_runtime_model_loader_options(tmp_path):
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    with (checkpoint_dir / "config.yaml").open("w") as config_file:
        yaml.safe_dump(
            {
                "model": {
                    "base_model_id": "Qwen/Qwen3-VL-4B-Instruct",
                    "use_peft": True,
                    "use_unsloth": True,
                }
            },
            config_file,
        )

    config = ExperimentConfig()
    config.model.use_peft = False
    config.model.use_unsloth = False

    update_cfg_with_pretrained_ckpt(config, str(checkpoint_dir))

    assert config.model.base_model_id == "Qwen/Qwen3-VL-4B-Instruct"
    assert config.model.use_peft is False
    assert config.model.use_unsloth is False
