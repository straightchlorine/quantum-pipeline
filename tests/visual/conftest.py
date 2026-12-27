"""Plot tests draw real figures and write them to a temporary folder."""

from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import pytest

from quantum_pipeline.configs import settings

matplotlib.use('Agg')


@pytest.fixture(autouse=True)
def plot_dir(tmp_path, monkeypatch):
    for name in (
        'ANSATZ_PLOT_DIR',
        'ANSATZ_DECOMPOSED_PLOT_DIR',
        'MOLECULE_PLOT_DIR',
        'OPERATOR_COEFFS_PLOT_DIR',
        'OPERATOR_CPLX_COEFFS_PLOT_DIR',
        'ENERGY_CONVERGENCE_PLOT_DIR',
    ):
        monkeypatch.setattr(settings, name, tmp_path)

    yield tmp_path
    plt.close('all')


@pytest.fixture
def figure():
    """Every plot closes its figure after saving; keep it open so the test can look at it."""
    with patch('matplotlib.pyplot.close'):
        yield plt.gcf
