import pytest

from quantum_pipeline.configs.settings import SUPPORTED_BASIS_SETS
from quantum_pipeline.drivers.basis_sets import validate_basis_set


@pytest.mark.parametrize('basis_set', SUPPORTED_BASIS_SETS)
def test_supported_basis_sets_are_accepted(basis_set):
    validate_basis_set(basis_set)  # raises on a refused name


@pytest.mark.parametrize(
    'name', ['sto-3g', 'STO3G', '6-31g*', 'cc-pvtz', '', None, 631, ['sto3g']]
)
def test_anything_else_is_refused_with_the_valid_names(name):
    with pytest.raises(ValueError, match='Unsupported basis set') as excinfo:
        validate_basis_set(name)

    assert all(supported in str(excinfo.value) for supported in SUPPORTED_BASIS_SETS)
