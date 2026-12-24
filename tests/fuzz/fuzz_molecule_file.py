"""Fuzz the `--file` reader: a bad molecule file must end as a usage error, not a crash.

Not part of the pytest run and not in the lock. From the repository root, in the project
environment:

    pip install atheris
    python tests/fuzz/fuzz_molecule_file.py -max_total_time=60
"""

import contextlib
import sys
import tempfile

import atheris

with atheris.instrument_imports(include=['quantum_pipeline.drivers']):
    from quantum_pipeline.drivers.molecule_loader import load_molecule


def fuzz_molecule_file(data: bytes):
    with tempfile.NamedTemporaryFile() as file:
        file.write(data)
        file.flush()

        # the errors cli.main turns into a usage error; anything else is a finding
        with contextlib.suppress(ValueError, TypeError, AttributeError, KeyError):
            load_molecule(file.name)


if __name__ == '__main__':
    atheris.Setup(sys.argv, fuzz_molecule_file)
    atheris.Fuzz()
