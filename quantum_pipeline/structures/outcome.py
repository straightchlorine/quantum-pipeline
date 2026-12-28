"""What a run achieved, judged by the reference energies of its molecule."""

from typing import NamedTuple

# Ha. Chemical accuracy: 1 kcal/mol.
CHEMICAL_ACCURACY = 1.6e-3
# Ha. The exact energy and the qubit Hamiltonian agree to better than this.
EXACT_ENERGY_TOLERANCE = 1e-6
# Ha. With less correlation energy than this, a share of it means nothing.
MIN_CORRELATION_ENERGY = 1e-6


class Outcome(NamedTuple):
    """All None when one of the three energies given to `judge` is not known."""

    # 'success', 'hf_trap', 'above_hf' or 'partial'; None below the exact energy
    outcome_class: str | None = None
    # the energy lies below the exact one, so the state is not one of this molecule
    variational_violation: bool | None = None
    # fraction of the correlation energy recovered: 0 at Hartree-Fock, 1 at the exact energy,
    # negative above Hartree-Fock; None without correlation energy
    fcr: float | None = None


def judge(energy: float | None, hf_energy: float | None, exact_energy: float | None) -> Outcome:
    """Judge the energy of a final state. All energies are totals in Ha.

    Pass the noiseless energy of the state, not a sampled one: the lowest of many samples lies
    too low, and would look better than the state is.
    """
    if energy is None or hf_energy is None or exact_energy is None:
        return Outcome()

    correlation = hf_energy - exact_energy
    fcr = (hf_energy - energy) / correlation if correlation >= MIN_CORRELATION_ENERGY else None

    if energy < exact_energy - EXACT_ENERGY_TOLERANCE:
        return Outcome(None, True, fcr)

    if energy - exact_energy <= CHEMICAL_ACCURACY:
        outcome_class = 'success'
    elif abs(energy - hf_energy) <= CHEMICAL_ACCURACY:
        outcome_class = 'hf_trap'
    elif energy > hf_energy:
        outcome_class = 'above_hf'
    else:
        outcome_class = 'partial'

    return Outcome(outcome_class, False, fcr)
