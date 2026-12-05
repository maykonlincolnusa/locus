"""Lock striping over ``h3_cell_id`` for low-contention aggregation.

Requirement 6.2: updates to distinct cells proceed concurrently while
updates to the same cell are serialized. Stripe assignment uses a
deterministic blake2b digest of the cell id, so the mapping is stable
across processes and runs.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterator
from contextlib import contextmanager

DEFAULT_NUM_STRIPES = 4096


class GlobalLock:
    """Single RLock guarding every update — the benchmark baseline.

    Serializes all cells against each other; kept as the comparison
    configuration for the lock benchmark.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()

    @contextmanager
    def lock_for(self, cell_id: str) -> Iterator[None]:
        """Acquire the global lock, ignoring the cell id."""
        with self._lock:
            yield

    # Alias matching the design's `lock` name.
    lock = lock_for


class StripedLock:
    """Fixed pool of RLocks keyed by a stable hash of the cell id.

    Same cell always maps to the same stripe, so same-cell updates
    serialize; distinct stripes are independent RLocks, so updates to
    cells on different stripes proceed concurrently.
    """

    def __init__(self, num_stripes: int = DEFAULT_NUM_STRIPES) -> None:
        if num_stripes < 1:
            raise ValueError("num_stripes must be >= 1")
        self._num_stripes = num_stripes
        self._locks: list[threading.RLock] = [threading.RLock() for _ in range(num_stripes)]

    @property
    def num_stripes(self) -> int:
        return self._num_stripes

    def stripe_for(self, cell_id: str) -> int:
        """Deterministic stripe index: blake2b digest mod stripe count."""
        digest = hashlib.blake2b(cell_id.encode(), digest_size=8).hexdigest()
        return int(digest, 16) % self._num_stripes

    @contextmanager
    def lock_for(self, cell_id: str) -> Iterator[None]:
        """Hold the stripe lock for ``cell_id`` for the duration of the block."""
        with self._locks[self.stripe_for(cell_id)]:
            yield

    # Alias matching the design's `lock` name.
    lock = lock_for
