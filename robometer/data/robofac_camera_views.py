"""Visually reviewed RoboFAC camera groups, bound to verified source content.

Only the explicitly reviewed videos below are certified. Never infer a camera
from an environment, quality, stack_error folder, or missing view metadata.
Review: first/middle/last frames on 2026-10-22; fixed background geometry and
camera viewpoint agree within each environment. Lighting/object state may differ.
This is visual camera-view annotation, not a claim of calibrated extrinsics.
Additional videos remain unknown until separately reviewed or calibrated.
"""

import hashlib
import json
from typing import Any

VERIFIED_CAMERA_VIEWS = {
    "simulation_data/UprightStack-gen1/grasp_peg_view0_gripper_error/069ccc6d-b1c5-4a61-af84-34cf455503b4.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_same_camera_rerun_audit/task_02_camera_review.jpg",
        "source_sha256": "62197a2ab1c32e87b8a42c8cd158caad54b7915f7c4f648ed50bdbb9f8cd657e",
    },
    "simulation_data/success_data/UprightStack-gen1/stack_error/ad350e79-6737-4fab-a71a-e657a6ff9267.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_same_camera_rerun_audit/task_02_camera_review.jpg",
        "source_sha256": "42b188b8ce18a495c2a0d11fb876d45c5a109c8d2f93840084d256800ac1016d",
    },
    "simulation_data/success_data/UprightStack-gen1/stack_error/8ae96204-e15e-428a-84c9-ba2254ece9d5.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_same_camera_rerun_audit/task_02_camera_review.jpg",
        "source_sha256": "ea5047d0bc968ef3302ac9bd9243a8ba008d3961483aed6fab00a21cf3294bbd",
    },
    "simulation_data/success_data/UprightStack-gen1/stack_error/45d011a9-80ef-4bc5-a225-7c3973514e33.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_same_camera_rerun_audit/task_02_camera_review.jpg",
        "source_sha256": "1402a986a318ec7395f97fa04f8d7dc59496c7d4ee7519e10006e2455c9d9c90",
    },
    "simulation_data/MicrowaveTask-mug/forget_spoon_view1/1030d0c9-fad1-4541-81b9-c7739ae79027.mp4": {
        "camera_group": "reviewed_camera_1",
        "evidence": "visualizations/robofac_same_camera_rerun_audit/task_09_camera_review.jpg",
        "source_sha256": "50ccede171a95ece3639f05302ac330b76678012cdc9b6963370fc19461580aa",
    },
    "simulation_data/success_data/MicrowaveTask-mug/stack_error/e9530c62-1ef8-4283-8b34-161f50e327e4.mp4": {
        "camera_group": "reviewed_camera_1",
        "evidence": "visualizations/robofac_same_camera_rerun_audit/task_09_camera_review.jpg",
        "source_sha256": "3f6d336176026aecb15cfc6f5175d5133656a03870a3dd6391bc3e5bca9940fe",
    },
    "simulation_data/success_data/MicrowaveTask-mug/stack_error/1960c29b-343c-4ec8-87f6-501c1044f69b.mp4": {
        "camera_group": "reviewed_camera_1",
        "evidence": "visualizations/robofac_same_camera_rerun_audit/task_09_camera_review.jpg",
        "source_sha256": "550c54311e1bb089b9e4dc6cc0cb235892278e26f771c015a4bfaa895e7b7c75",
    },
    "simulation_data/success_data/MicrowaveTask-mug/stack_error/0f3c85a0-b914-46d9-8154-41363d83c289.mp4": {
        "camera_group": "reviewed_camera_1",
        "evidence": "visualizations/robofac_same_camera_rerun_audit/task_09_camera_review.jpg",
        "source_sha256": "37c2396e84e9e964fbbb69bd0a36c29a49037aee8c5fcc53846691410238511e",
    },
    "simulation_data/LiftPegUpright-v1/view0/5ecf4c01-6db7-4e3a-9583-29077f61bece.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_05_camera_review.jpg",
        "source_sha256": "af37ab89282d9cc39a91c65f5b11d6509c6f0d2929914cd12a04b3f91d9598f5",
    },
    "simulation_data/PickCube-lock/view0/6b480ccb-5367-4d0d-b0d1-0015eb997e73.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_07_camera_review.jpg",
        "source_sha256": "0ab9397a529aee56b8a39700284d6d731f343d8fb39927c29f28ed0ca61e9e0b",
    },
    "simulation_data/PickCube-v1/view0/f8426786-a561-4688-8637-d8fb99c2985b.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_06_camera_review.jpg",
        "source_sha256": "06a425bf3bb2cb36b7c37a291daedea83e6423ca72b789a194fa8217b0869db6",
    },
    "simulation_data/PullCube-block/pull_view0_position_offset/a20e54bb-dd69-47d2-aed2-4bb24bb082ad.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_08_camera_review.jpg",
        "source_sha256": "cdf4bf2895350bb85c50e8b4387c1ea1e644f4d6b5fc3c4fb9405e51dd27d86c",
    },
    "simulation_data/PullCubeTool-v1/pull_view0_position_offset/5860f46f-bef0-4bf7-a8bd-00689cb696fe.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_10_camera_review.jpg",
        "source_sha256": "669f0760a6151ff535f46e20ca69e6920b794fa2d20f771bf3ab08b2cdf6cdee",
    },
    "simulation_data/UprightStack-gen2/place_upright_view0_position_offset/4864ecbf-122c-4e10-9b83-7c233281261a.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_04_camera_review.jpg",
        "source_sha256": "a4ec17380ed81c6a61d0077094ba142eeee1d7cddb1df7f62f22fac7431b9417",
    },
    "simulation_data/success_data/LiftPegUpright-v1/stack_error/a9fd5555-ca37-42ae-b5b3-f60f8a6e636a.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_05_camera_review.jpg",
        "source_sha256": "11dfebe2a8a1280ba09c9c94d81fd534125c3a7897474e9d7ab6f5b59e3dff35",
    },
    "simulation_data/success_data/LiftPegUpright-v1/stack_error/d5dd9a36-3183-4167-b88f-80996547e406.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_05_camera_review.jpg",
        "source_sha256": "24978e7df94a93e091f1d53f1d25e7e8af9591b43353c4f7e246dc07810e8892",
    },
    "simulation_data/success_data/PickCube-lock/stack_error/10e28f23-b4cf-422a-9e47-e2c8d784dade.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_07_camera_review.jpg",
        "source_sha256": "1f46f40fa0cdd0698397a06c4d3a086db6e0158548915408c77aca7e143108ed",
    },
    "simulation_data/success_data/PickCube-lock/stack_error/644ab44c-cdd4-4b92-a571-e60f88ae58ad.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_07_camera_review.jpg",
        "source_sha256": "4e923c2e6203db46113465c020da3c845e9dc7cf7a67cc8c8d6afa933724fb79",
    },
    "simulation_data/success_data/PickCube-lock/stack_error/fe19911b-1207-4ce9-8957-3e05096bc2db.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_07_camera_review.jpg",
        "source_sha256": "011e5e8f64c01fd75f66616b813653b5f30e22562d72279f4e8d3e803e8ddf5c",
    },
    "simulation_data/success_data/PickCube-v1/stack_error/41aee25c-c887-47f6-93dd-cca0b384b22c.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_06_camera_review.jpg",
        "source_sha256": "9cf2327a24c3174154a20c55a222ba51592b287661c9be8d4c1072349cb7bee6",
    },
    "simulation_data/success_data/PickCube-v1/stack_error/4e75ef19-91ff-4adb-8dfa-fa2efce91389.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_06_camera_review.jpg",
        "source_sha256": "cb11e07999b26a2733c5312e50b77cf250d40b0421065c6c398b2dfcfaef164c",
    },
    "simulation_data/success_data/PickCube-v1/stack_error/fd2f0039-644d-49a3-beb0-756e9ce0662b.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_06_camera_review.jpg",
        "source_sha256": "825bd2a280451e3f7d27ead314ecde3a3395b3226f7e5eac252db51ba39d77e8",
    },
    "simulation_data/success_data/PullCube-block/stack_error/4f643537-e0df-4c45-b1d9-bd42c06c80ea.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_08_camera_review.jpg",
        "source_sha256": "e1cd9e2189cf0217f0eb24bf70198e76d8ef1b15c00442dd8b10d4ce21f4efd0",
    },
    "simulation_data/success_data/PullCube-block/stack_error/79ce515b-6c34-4813-9809-ab0359b381c1.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_08_camera_review.jpg",
        "source_sha256": "c3fc5ebe362ad0eff9ed79f447e5a61da1b22c6bb05d98e0605f25fdbc146216",
    },
    "simulation_data/success_data/PullCube-block/stack_error/7eceb51a-76cc-4208-8282-9a801f7714fd.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_08_camera_review.jpg",
        "source_sha256": "689a62a0099a6cb6979b78b7a02e44ded3ddf6c4162db8ffd2f80ba099212329",
    },
    "simulation_data/success_data/PullCubeTool-v1/stack_error/5e3405e8-b1e7-4e3f-b42f-7d4a37cffc90.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_10_camera_review.jpg",
        "source_sha256": "c516889afc20baef0352a8e5104679a5fb9cfd3548ce9663526f53b01d32499f",
    },
    "simulation_data/success_data/PullCubeTool-v1/stack_error/b2ec48bb-8bfc-48a0-8da9-50008fd518f2.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_10_camera_review.jpg",
        "source_sha256": "e5772715c50365a027ed3de023fe919324f5193392358e7ad7bc412b4958f37b",
    },
    "simulation_data/success_data/UprightStack-gen2/stack_error/042c5121-d928-4435-9089-ef9ea523487f.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_04_camera_review.jpg",
        "source_sha256": "7fd846a3b6fc0e1a1612537cae5b7bb85cd2ebde474c9939eaa51b8631eee708",
    },
    "simulation_data/success_data/UprightStack-gen2/stack_error/b66f4169-cae0-4f69-9b61-c347adae9c34.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_04_camera_review.jpg",
        "source_sha256": "a2c66489e15fd4ef100290e31dd8fe9bac171cbcf423902f6fffe884d3a8be25",
    },
    "simulation_data/success_data/UprightStack-gen2/stack_error/d9def751-638b-406c-b654-5a954ca4bbd5.mp4": {
        "camera_group": "reviewed_camera_0",
        "evidence": "visualizations/robofac_verified_camera_audit/task_04_camera_review.jpg",
        "source_sha256": "c7fd7bdb928fe98d1491e9290b214274316247e8a0d2bef31b773b5a85abbdee",
    },
}


def verified_robofac_camera_view(item: dict[str, Any]) -> str | None:
    entry = VERIFIED_CAMERA_VIEWS.get(item.get("source_path"))
    if entry is None or item.get("source_sha256") != entry["source_sha256"]:
        return None
    return entry["camera_group"]


def robofac_camera_registry_fingerprint() -> str:
    """Include reviewed camera annotations in strict indexed-sampling identity."""
    payload = json.dumps(VERIFIED_CAMERA_VIEWS, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()
