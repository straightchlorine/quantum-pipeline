"""A batch draws several figures per molecule; matplotlib keeps each one until it is closed."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from qiskit.circuit.library import efficient_su2

from quantum_pipeline.structures.molecule import MoleculeInfo
from quantum_pipeline.structures.vqe_observation import VQEProcess
from quantum_pipeline.visual.ansatz import AnsatzViewer
from quantum_pipeline.visual.energy import EnergyPlotter
from quantum_pipeline.visual.molecule import MoleculePlotter
from quantum_pipeline.visual.operator import OperatorViewer

H2 = MoleculeInfo(symbols=['H', 'H'], coords=[(0, 0, 0), (0, 0, 0.74)], masses=[1.0, 1.0])
RUN = [VQEProcess(iteration=1, parameters=np.zeros(1), result=-1.0, std=0.0)]
OPERATOR = [('ZZ', 1.0 + 0j)]


@pytest.mark.parametrize(
    'draw',
    [
        pytest.param(
            lambda: AnsatzViewer(efficient_su2(2, reps=1), ['H', 'H']).save_circuit(), id='ansatz'
        ),
        pytest.param(lambda: MoleculePlotter().plot_molecule(H2), id='molecule'),
        pytest.param(lambda: EnergyPlotter(RUN, ['H']).plot_convergence(), id='energy'),
        pytest.param(
            lambda: OperatorViewer.plot_operator_coefficients(OPERATOR, ['H']), id='operator'
        ),
        pytest.param(
            lambda: OperatorViewer.plot_complex_coefficients_polar(OPERATOR, ['H']), id='polar'
        ),
    ],
)
def test_no_figure_stays_open(draw):
    draw()

    assert plt.get_fignums() == []
