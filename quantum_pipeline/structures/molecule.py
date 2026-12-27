"""The molecule a run is about, as the user describes it."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class MoleculeInfo:
    """Atoms and their positions, with the charge and spin of the whole molecule."""

    symbols: Sequence[str]
    coords: Sequence[Sequence[float]]
    multiplicity: int = 1
    charge: int = 0
    units: str = 'angstrom'
    # None - use the standard atomic masses
    masses: Sequence[float] | None = None

    def __post_init__(self):
        self.units = self.units.lower()
        if self.units not in ('angstrom', 'bohr'):
            raise ValueError(f"units must be 'angstrom' or 'bohr', got {self.units!r}")
