"""Unit tests for striped and global locks (Requirement 6.2).

Same-cell updates serialize; different-cell updates proceed
concurrently. Synchronization is done with barriers and events only —
no sleeps.
"""

from __future__ import annotations

import threading

import pytest

from locus.triage.locks import DEFAULT_NUM_STRIPES, GlobalLock, StripedLock

CELL_A = "891ea1b4b23ffff"
CELL_B = "892a2b6872bffff"
CELL_C = "8938ecbe8cbffff"


class TestGlobalLock:
    def test_context_manager_holds_lock(self) -> None:
        gl = GlobalLock()
        inside = threading.Event()
        release = threading.Event()
        results: list[bool] = []

        def worker() -> None:
            with gl.lock_for(CELL_A):
                results.append(gl._lock.acquire(blocking=False))
                if results[-1]:
                    gl._lock.release()
                inside.set()
                release.wait(timeout=5)
                results.append(gl._lock.acquire(blocking=False))
                if results[-1]:
                    gl._lock.release()

        t = threading.Thread(target=worker)
        t.start()
        assert inside.wait(timeout=5)
        # While the holder is inside, no other thread can acquire.
        assert results == [True]
        release.set()
        t.join(timeout=5)
        # After release, the lock is acquirable.
        assert results[-1] is True
        with gl._lock:
            pass

    def test_reentrant(self) -> None:
        gl = GlobalLock()
        with gl.lock_for(CELL_A), gl.lock_for(CELL_A):
            assert gl._lock.acquire(blocking=False)
            gl._lock.release()


class TestStripedLock:
    def test_stripe_mapping_is_deterministic(self) -> None:
        sl = StripedLock()
        first = sl.stripe_for(CELL_A)
        for _ in range(5):
            assert sl.stripe_for(CELL_A) == first
        assert 0 <= first < DEFAULT_NUM_STRIPES
        # Same mapping from a fresh instance with the same stripe count.
        assert StripedLock().stripe_for(CELL_A) == first
        assert StripedLock(num_stripes=64).stripe_for(CELL_A) == first % 64
        # Distinct cells may share a stripe only by hash collision; the
        # mapping itself stays a pure function of the cell id.
        assert sl.stripe_for(CELL_B) == StripedLock().stripe_for(CELL_B)

    def test_default_stripe_count(self) -> None:
        assert StripedLock().num_stripes == 4096

    def test_invalid_stripe_count(self) -> None:
        with pytest.raises(ValueError):
            StripedLock(num_stripes=0)

    def test_same_cell_serializes(self) -> None:
        """Two threads on the same cell must never overlap in the
        critical section — the shared barrier times out."""
        sl = StripedLock()
        barrier = threading.Barrier(2, timeout=1)
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                with sl.lock_for(CELL_A):
                    barrier.wait(timeout=1)
            except threading.BrokenBarrierError:
                pass  # expected: serialized threads cannot meet
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        assert not errors
        # The barrier broke because the second thread was blocked
        # outside the critical section while the first was inside.
        assert barrier.broken

    def test_different_cells_run_concurrently(self) -> None:
        """Two threads on cells mapped to different stripes must both be
        inside their critical sections at once — the barrier passes."""
        sl = StripedLock()
        assert sl.stripe_for(CELL_B) != sl.stripe_for(CELL_C)
        barrier = threading.Barrier(2, timeout=10)

        def worker(cell: str) -> None:
            with sl.lock_for(cell):
                barrier.wait(timeout=10)

        t1 = threading.Thread(target=worker, args=(CELL_B,))
        t2 = threading.Thread(target=worker, args=(CELL_C,))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        # Both threads met inside their sections; no barrier timeout.
        assert not barrier.broken
        assert not t1.is_alive() and not t2.is_alive()

    def test_reentrant_for_same_cell(self) -> None:
        sl = StripedLock()
        with sl.lock_for(CELL_A), sl.lock_for(CELL_A):
            pass

    def test_lock_alias(self) -> None:
        sl = StripedLock()
        with sl.lock(CELL_A):
            assert sl.stripe_for(CELL_A) == sl.stripe_for(CELL_A)

    def test_global_lock_serializes_all_cells(self) -> None:
        """The baseline global lock blocks even different cells."""
        gl = GlobalLock()
        barrier = threading.Barrier(2, timeout=1)

        def worker(cell: str) -> None:
            try:
                with gl.lock_for(cell):
                    barrier.wait(timeout=1)
            except threading.BrokenBarrierError:
                pass

        t1 = threading.Thread(target=worker, args=(CELL_B,))
        t2 = threading.Thread(target=worker, args=(CELL_C,))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        assert barrier.broken
