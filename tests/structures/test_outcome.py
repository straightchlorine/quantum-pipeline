"""The classes at the energies of LiH with a frozen core: 20.149 mHa of correlation energy."""

import pytest

from quantum_pipeline.structures.outcome import judge

EXACT, HF = -7.8821759908, -7.8620269594


@pytest.mark.parametrize(
    ('energy', 'outcome_class', 'fcr'),
    [
        (EXACT, 'success', 1),
        (EXACT + 1.599e-3, 'success', 0.92064),
        (EXACT + 1.601e-3, 'partial', 0.92054),
        (HF - 1.601e-3, 'partial', 0.07946),
        (HF - 1.599e-3, 'hf_trap', 0.07936),
        (HF, 'hf_trap', 0),
        (HF + 1.599e-3, 'hf_trap', -0.07936),
        (HF + 1.601e-3, 'above_hf', -0.07946),
    ],
)
def test_class_changes_at_chemical_accuracy(energy, outcome_class, fcr):
    outcome = judge(energy, HF, EXACT)

    assert (outcome.outcome_class, outcome.variational_violation) == (outcome_class, False)
    assert outcome.fcr == pytest.approx(fcr, abs=1e-5)


def test_energy_below_the_exact_one_is_invalid_and_has_no_class():
    outcome = judge(EXACT - 0.0110351, HF, EXACT)

    assert (outcome.outcome_class, outcome.variational_violation) == (None, True)
    assert outcome.fcr == pytest.approx(1.54767, abs=1e-5)


def test_rounding_of_the_exact_energy_is_not_a_violation():
    assert judge(EXACT - 0.9e-6, HF, EXACT).outcome_class == 'success'
    assert judge(EXACT - 1.1e-6, HF, EXACT).variational_violation


def test_without_correlation_energy_there_is_no_share_of_it():
    """Helium in a minimal basis: Hartree-Fock is exact."""
    helium = -2.8077839575

    assert judge(helium, helium, helium) == ('success', False, None)


@pytest.mark.parametrize('known', [(None, HF, EXACT), (HF, None, EXACT), (HF, HF, None)])
def test_nothing_is_judged_without_all_three_energies(known):
    assert judge(*known) == (None, None, None)
