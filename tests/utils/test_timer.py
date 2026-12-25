"""Tests for the Timer context manager, with a fixed clock instead of sleeps."""

import time

import pytest

from quantum_pipeline.utils.timer import Timer


@pytest.fixture
def clock(monkeypatch):
    """perf_counter returns 10, 12.5, 20, 21: the first run takes 2.5 s, the second 1 s."""
    ticks = iter([10.0, 12.5, 20.0, 21.0])
    monkeypatch.setattr(time, 'perf_counter', lambda: next(ticks))


def test_elapsed_is_the_time_inside_the_block(clock):
    with Timer() as timer:
        pass

    assert timer.elapsed == 2.5
    # reading it again does not ask the clock
    assert timer.elapsed == 2.5


def test_timer_can_be_used_again(clock):
    timer = Timer()
    for expected in (2.5, 1.0):
        with timer:
            pass
        assert timer.elapsed == expected


def test_exception_passes_through_and_the_time_is_kept(clock):
    timer = Timer()
    with pytest.raises(RuntimeError, match='boom'), timer:
        raise RuntimeError('boom')

    assert timer.elapsed == 2.5


def test_elapsed_needs_a_finished_block():
    timer = Timer()
    with pytest.raises(ValueError, match='not finished'):
        _ = timer.elapsed

    with timer, pytest.raises(ValueError, match='not finished'):
        _ = timer.elapsed
