"""Conservative, pairwise image-geometry checks for RoboFAC evaluation.

These checks establish visual same-view evidence, not calibrated extrinsics.
Never propagate an accepted match transitively or infer a view from a filename.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraCheckConfig:
    version: str = "static-sift-pair-v1"
    size: int = 320
    features: int = 1600
    static_range: int = 22
    descriptor_ratio: float = 0.65
    max_displacement: float = 2.0
    min_matches: int = 24
    min_identity_fraction: float = 0.95
    min_hull_fraction: float = 0.08
    min_x_span: float = 0.35
    min_y_span: float = 0.25
    min_grid_cells: int = 4

    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def static_features(frames: list[np.ndarray], config: CameraCheckConfig) -> dict:
    if len(frames) < 3 or any(f.shape != frames[0].shape for f in frames):
        raise ValueError("Need at least three equally sized BGR frames")
    size = config.size
    gray = np.stack([cv2.cvtColor(cv2.resize(f, (size, size)), cv2.COLOR_BGR2GRAY) for f in frames])
    stable = np.ptp(gray.astype(np.int16), axis=0) <= config.static_range
    mask = (stable * 255).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    # Do not use the central manipulands as evidence of camera identity.
    mask[int(.3*size):int(.7*size), int(.3*size):int(.7*size)] = 0
    mask[:4] = mask[-4:] = 0
    mask[:, :4] = mask[:, -4:] = 0
    detector = cv2.SIFT_create(nfeatures=config.features, contrastThreshold=.025)
    keys, descriptors = detector.detectAndCompute(gray[0], mask)
    if descriptors is None:
        return {"points": np.empty((0, 2), np.float32), "descriptors": np.empty((0, 128), np.float32)}
    # Features with support extending into moving regions are not stationary.
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    keep = [i for i, k in enumerate(keys) if distance[round(k.pt[1]), round(k.pt[0])] >= max(3, k.size)]
    return {
        "points": np.array([keys[i].pt for i in keep], np.float32).reshape(-1, 2),
        "descriptors": descriptors[keep].astype(np.float32),
    }


def video_features(path: str, config: CameraCheckConfig) -> dict:
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 3:
            raise ValueError(f"Too few frames for camera verification: {path}")
        frames = []
        for index in sorted({0, (count-1)//4, (count-1)//2, 3*(count-1)//4, count-1}):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot read {path} frame {index}")
            frames.append(frame)
        return static_features(frames, config)
    finally:
        capture.release()


def compare_features(left: dict, right: dict, config: CameraCheckConfig) -> dict:
    """Require mutual distinctive landmarks at the same image coordinates.

    No homography warp is allowed: fitting one would hide camera changes.
    Unknown/low-texture cases fail closed. Both sides must be independently
    stationary and landmarks must cover a substantial part of the image.
    """
    cv2.setNumThreads(1)
    ld, rd = left['descriptors'], right['descriptors']
    evidence = {"accepted": False, "reason": "insufficient_features", "matches": 0}
    if min(len(ld), len(rd)) < config.min_matches:
        return evidence
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(ld, rd, k=2) if a.distance < config.descriptor_ratio*b.distance}
    backward = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(rd, ld, k=2) if a.distance < config.descriptor_ratio*b.distance}
    pairs = [(i,j) for i,j in forward.items() if backward.get(j) == i]
    evidence['matches'] = len(pairs)
    if len(pairs) < config.min_matches:
        evidence['reason'] = 'insufficient_mutual_matches'
        return evidence
    a = np.array([left['points'][i] for i,j in pairs])
    b = np.array([right['points'][j] for i,j in pairs])
    distances = np.linalg.norm(a-b, axis=1)
    near = distances <= config.max_displacement
    fraction = float(near.mean())
    evidence.update(identity_fraction=fraction, median_displacement=float(np.median(distances)), p95_displacement=float(np.quantile(distances,.95)), identity_matches=int(near.sum()))
    if fraction < config.min_identity_fraction or near.sum() < config.min_matches:
        evidence['reason'] = 'different_or_uncertain_view'
        return evidence
    normalized = a[near]/config.size
    hull = float(cv2.contourArea(cv2.convexHull(normalized.astype(np.float32))))
    span = np.ptp(normalized, axis=0)
    cells = len({tuple(np.minimum(2,(p*3).astype(int))) for p in normalized})
    evidence.update(hull_fraction=hull, x_span=float(span[0]), y_span=float(span[1]), grid_cells=cells)
    if hull < config.min_hull_fraction or span[0] < config.min_x_span or span[1] < config.min_y_span or cells < config.min_grid_cells:
        evidence['reason'] = 'insufficient_background_coverage'
        return evidence
    evidence.update(accepted=True, reason='stationary_background_geometry_agrees')
    return evidence
