"""Tests for the two operator coefficient plots."""

import numpy as np
import pytest

from quantum_pipeline.visual.operator import OperatorViewer

MIXED = [('IZ', 0.5 + 0.1j), ('ZI', 0.001 + 0.002j), ('XX', 0.003 + 0.0j), ('YY', -0.4 + 0.0j)]


def _bars(ax, attribute):
    """One list per bar series, in drawing order."""
    return [[getattr(bar, attribute)() for bar in series] for series in ax.containers]


def _labels(axis):
    return [label.get_text() for label in axis.get_ticklabels()]


class TestRealAndImaginaryParts:
    def test_small_terms_are_summed_into_one_bar(self, figure, plot_dir):
        path = OperatorViewer.plot_operator_coefficients(MIXED, symbols=['H', 'H'], title='H2')

        assert path == plot_dir / 'operator_H_H.png'
        assert path.stat().st_size > 0

        (ax,) = figure().axes
        assert _labels(ax.yaxis) == ['IZ', 'YY', 'Other']
        real, imaginary = _bars(ax, 'get_width')
        np.testing.assert_allclose(real, [0.5, -0.4, 0.004])
        np.testing.assert_allclose(imaginary, [0.1, 0.0, 0.002])
        assert ax.get_legend_handles_labels()[1] == ['Real', 'Imaginary']
        assert ax.get_title() == 'H2'

    @pytest.mark.parametrize(
        ('threshold', 'labels'),
        [(0.0, ['IZ', 'ZI', 'XX', 'YY']), (10.0, ['Other'])],
    )
    def test_threshold_decides_what_is_small(self, figure, threshold, labels):
        OperatorViewer.plot_operator_coefficients(MIXED, symbols=['H'], threshold=threshold)

        assert _labels(figure().axes[0].yaxis) == labels

    def test_small_terms_that_cancel_get_no_bar(self, figure):
        op = [('ZZ', 1.0 + 0j), ('XX', 0.001 + 0j), ('YY', -0.001 + 0j)]

        OperatorViewer.plot_operator_coefficients(op, symbols=['H'])

        assert _labels(figure().axes[0].yaxis) == ['ZZ']

    def test_long_operators_are_thinned_evenly(self, figure):
        op = [(f'P{i}', 1.0 + i + 0j) for i in range(9)]

        OperatorViewer.plot_operator_coefficients(op, symbols=['H'], max_terms=5)

        (ax,) = figure().axes
        assert _labels(ax.yaxis) == ['P0', 'P2', 'P4', 'P6', 'P8']
        # each label keeps its own value
        assert _bars(ax, 'get_width')[0] == [1.0, 3.0, 5.0, 7.0, 9.0]


class TestMagnitudeAndPhase:
    def test_small_terms_are_grouped(self, figure, plot_dir):
        op = [('IZ', 0.5j), ('YY', -0.4 + 0j), ('XX', 0.003 + 0j), ('ZI', -0.001 + 0j)]

        path = OperatorViewer.plot_complex_coefficients_polar(op, symbols=['H', 'H'], title='H2')

        assert path == plot_dir / 'operator_H_H.png'
        assert path.stat().st_size > 0

        magnitude, phase = figure().axes
        assert _labels(magnitude.xaxis) == _labels(phase.xaxis) == ['IZ', 'YY', 'Other']
        # Other: magnitudes add up (0.003 + 0.001), phases are averaged (0 and pi)
        np.testing.assert_allclose(_bars(magnitude, 'get_height')[0], [0.5, 0.4, 0.004])
        np.testing.assert_allclose(_bars(phase, 'get_height')[0], [np.pi / 2, np.pi, np.pi / 2])
        assert magnitude.get_title() == 'H2 - Magnitude'
        assert phase.get_title() == 'H2 - Phase'

    @pytest.mark.filterwarnings('error')
    def test_no_other_bar_when_every_term_counts(self, figure):
        OperatorViewer.plot_complex_coefficients_polar([('ZZ', 1.0 + 0j)], symbols=['H'])

        assert _labels(figure().axes[0].xaxis) == ['ZZ']

    def test_long_operators_are_thinned_evenly(self, figure):
        op = [(f'P{i}', 1.0 + i + 0j) for i in range(9)]

        OperatorViewer.plot_complex_coefficients_polar(op, symbols=['H'], max_terms=5)

        magnitude, phase = figure().axes
        assert _labels(magnitude.xaxis) == ['P0', 'P2', 'P4', 'P6', 'P8']
        assert _bars(magnitude, 'get_height')[0] == [1.0, 3.0, 5.0, 7.0, 9.0]
        assert len(_bars(phase, 'get_height')[0]) == 5
