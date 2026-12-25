import numpy as np
import pytest

from quantum_pipeline.configs.settings import SUPPORTED_BASIS_SETS
from quantum_pipeline.ml.trajectory import BASIS_SETS, simulate_descent


class _ScriptedRng:
    """Replays chosen `uniform` draws in call order; noise off, no uphill steps."""

    def __init__(self, uniforms):
        self._uniforms = iter(uniforms)

    def uniform(self, low=0.0, high=1.0):
        return next(self._uniforms)

    def normal(self, loc=0.0, scale=1.0):
        return 0.0

    def random(self):
        return 1.0

    def exponential(self, scale=1.0):
        return scale


def test_stalled_run_descends_when_final_draw_exceeds_start():
    # Draw order for a stalled run: e_final offset, plateau_frac, start fraction. The
    # largest e_final offset against the smallest start fraction puts e_final above the
    # start; the curve must still fall toward the asymptote, not climb to it.
    rng = _ScriptedRng([0.10, 0.4, 0.2])
    molecule = {'e_fci': -1.1175, 'e_local': -0.78}

    descent = simulate_descent(rng, molecule, 50, 'L-BFGS-B', converged=False)

    assert descent.energies[0] > descent.e_final
    assert descent.energies[0] > descent.energies[-1]


@pytest.mark.parametrize(
    ('converged', 'lowest', 'highest'), [(True, 0.0, 0.02), (False, 0.29, 0.44)]
)
def test_curve_falls_from_above_the_local_minimum_to_its_asymptote(converged, lowest, highest):
    """Noise is off in a molecule with an exact energy of zero; its local minimum lies at 0.34."""
    molecule = {'e_fci': 0.0, 'e_local': 0.34}

    for seed in range(50):
        run = simulate_descent(np.random.default_rng(seed), molecule, 50, 'L-BFGS-B', converged)

        assert lowest <= run.e_final <= highest
        assert 0.34 + 0.2 * 0.34 <= run.energies[0] <= 0.34 + 0.5 * 0.34
        assert run.energies == sorted(run.energies, reverse=True)
        # 1 % of the drop is left at the end, or earlier for a run that stalls
        left = (run.energies[-1] - run.e_final) / (run.energies[0] - run.e_final)
        assert left == pytest.approx(0.011, abs=0.001) if converged else left < 0.002


@pytest.mark.parametrize(
    ('optimizer', 'chance', 'extra'),
    [('COBYLA', 0.039, 0.15), ('COBYLA', 0.041, 0.0), ('L-BFGS-B', 0.039, 0.0)],
)
def test_only_gradient_free_optimizers_take_uphill_steps(optimizer, chance, extra):
    """In 4 % of their steps, by one and a half times the noise, which is always 0.1 here."""

    class Rng(_ScriptedRng):
        def normal(self, loc=0.0, scale=1.0):
            return 0.1

        def random(self):
            return chance

    molecule = {'e_fci': -1.0, 'e_local': -0.6}

    run = simulate_descent(Rng([0.01, 0.5]), molecule, 5, optimizer, converged=True)

    start = -0.6 + 0.5 * 0.4
    assert run.energies[0] == pytest.approx(start + 0.1 + extra)


def test_basis_sets_are_names_the_pipeline_accepts():
    assert set(BASIS_SETS) <= set(SUPPORTED_BASIS_SETS)
