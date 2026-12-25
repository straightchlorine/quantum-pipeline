"""Tests for the energy convergence plot."""

import numpy as np
import pytest

from quantum_pipeline.structures.vqe_observation import VQEProcess
from quantum_pipeline.visual.energy import EnergyPlotter


def _run(n):
    """n evaluations whose energy and std can be told apart from their position."""
    return [
        VQEProcess(iteration=i + 1, parameters=np.zeros(1), result=-0.01 * i, std=0.001 * i)
        for i in range(n)
    ]


@pytest.mark.parametrize('n', [1, 10, 100])
def test_runs_up_to_max_points_are_drawn_in_full(n):
    iterations, energies, stds = EnergyPlotter(_run(n), ['H', 'H'])._filter_points()

    assert iterations == list(range(1, n + 1))
    assert energies == [-0.01 * i for i in range(n)]
    assert stds == [0.001 * i for i in range(n)]


@pytest.mark.parametrize(
    ('n', 'max_points', 'expected'),
    [
        # every 2nd point, and the last one on top
        (10, 5, [1, 3, 5, 7, 9, 10]),
        # every 3rd point; the last one is already among them
        (10, 3, [1, 4, 7, 10]),
        (10, 1, [1, 10]),
        # less than twice the limit: the step rounds down to 1, so nothing is dropped
        (7, 5, [1, 2, 3, 4, 5, 6, 7]),
    ],
)
def test_long_runs_are_thinned_but_keep_the_last_point(n, max_points, expected):
    plotter = EnergyPlotter(_run(n), ['H', 'H'], max_points=max_points)

    iterations, energies, stds = plotter._filter_points()

    assert iterations == expected
    # the three lists stay aligned
    assert energies == [-0.01 * (i - 1) for i in expected]
    assert stds == [0.001 * (i - 1) for i in expected]


def test_plot_shows_the_run_and_is_saved(figure, plot_dir):
    path = EnergyPlotter(_run(3), ['H', 'O', 'H']).plot_convergence(title='Water')

    assert path == plot_dir / 'convergence_H_O_H.png'
    assert path.stat().st_size > 0

    (ax,) = figure().axes
    line, _caps, (bars,) = ax.containers[0]
    np.testing.assert_allclose(line.get_xydata(), [[1, 0.0], [2, -0.01], [3, -0.02]])
    half_heights = [(top - bottom) / 2 for (_, bottom), (_, top) in bars.get_segments()]
    np.testing.assert_allclose(half_heights, [0.0, 0.001, 0.002], atol=1e-12)
    assert ax.get_title() == 'Water'


def test_labels_say_electronic(figure):
    """The plotted series is iteration.result, an active-space electronic energy."""
    EnergyPlotter(_run(3), ['H', 'H']).plot_convergence()

    (ax,) = figure().axes
    assert ax.get_ylabel() == 'Electronic energy (Ha)'
    assert ax.get_xlabel() == 'Iteration'
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ['Electronic energy']
