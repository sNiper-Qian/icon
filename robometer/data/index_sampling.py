"""Deterministic helpers for index-based training samples."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

INDEX_SAMPLING_VERSION = 1


def derive_index_seed(base_seed: int, index: int, stream: str = "sample") -> int:
    """Derive a stable 64-bit seed without relying on Python's salted hash()."""
    payload = f"robometer-index-v{INDEX_SAMPLING_VERSION}:{int(base_seed)}:{int(index)}:{stream}"
    return int.from_bytes(hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest(), "little")


@contextmanager
def isolated_random_seed(seed: int) -> Iterator[None]:
    """Temporarily seed module-level Python/NumPy RNGs and restore them afterwards.

    Several legacy samplers use ``random`` directly. Isolating those calls makes
    a sample a pure function of its index without perturbing the Trainer RNG when
    ``dataloader_num_workers=0``.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
