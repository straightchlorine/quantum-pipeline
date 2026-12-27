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

    def __str__(self) -> str:
        lines = [
            'Molecule:',
            f'\tMultiplicity: {self.multiplicity}',
            f'\tCharge: {self.charge}',
            f'\tUnit: {self.units.capitalize()}',
            '\tGeometry:',
            *(f'\t\t{s}\t{xyz}' for s, xyz in zip(self.symbols, self.coords, strict=True)),
        ]
        if self.masses is not None:
            lines.append('\tMasses:')
            lines += [f'\t\t{s}\t{m}' for s, m in zip(self.symbols, self.masses, strict=True)]

        return '\n'.join(lines)
