"""
test_optimizer_config.py

Comprehensive tests for the optimizer configuration factory and individual
optimizer configuration classes.
"""

import warnings
from typing import ClassVar
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from scipy.optimize import OptimizeWarning, minimize

from quantum_pipeline.configs.constants import GRADIENT_OPTIMIZERS
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.solvers import optimizer_config
from quantum_pipeline.solvers.optimizer_config import (
    STEP_BUDGET_TOLERANCE,
    COBYLAConfig,
    GenericConfig,
    LBFGSBConfig,
    OptimizerConfig,
    OptimizerConfigFactory,
    SLSQPConfig,
    TrustConstrConfig,
    get_optimizer_configuration,
    step_limit,
)


class TestLBFGSBConfig:
    """Test cases for L-BFGS-B optimizer configuration."""

    def test_init_with_max_steps_only(self):
        """Test initialization with only max_steps."""
        config = LBFGSBConfig(max_steps=100)
        assert config.max_steps == 100
        assert config.convergence_threshold is None

    def test_init_with_convergence_threshold_only(self):
        """Test initialization with only convergence_threshold."""
        config = LBFGSBConfig(convergence_threshold=0.01)
        assert config.max_steps is None
        assert config.convergence_threshold == 0.01

    def test_init_with_both_parameters_raises_error(self):
        """Test that initialization with both parameters raises ValueError."""
        with pytest.raises(ValueError, match='mutually exclusive'):
            LBFGSBConfig(max_steps=100, convergence_threshold=0.01)

    def test_init_with_no_parameters(self):
        """Test initialization with no parameters."""
        config = LBFGSBConfig()
        assert config.max_steps is None
        assert config.convergence_threshold is None

    def test_get_options_max_steps_only(self):
        """Test get_options with a step budget only: no evaluation budget, so no maxfun."""
        config = LBFGSBConfig(max_steps=50)
        options = config.get_options(num_parameters=10)

        assert 'disp' not in options
        assert 'maxfun' not in options
        assert options['maxiter'] == 50
        # Tight tolerances to prevent premature convergence
        assert options['ftol'] == 1e-15
        assert options['gtol'] == 1e-15

    def test_get_options_convergence_threshold_only(self):
        """Test get_options with convergence_threshold only."""
        config = LBFGSBConfig(convergence_threshold=0.001)
        options = config.get_options(num_parameters=10)

        assert 'disp' not in options
        # When only convergence_threshold is specified, use default maxiter
        assert options['maxiter'] == 15000
        assert options['ftol'] == 0.001
        assert options['gtol'] == 0.001

    def test_get_options_both_parameters_raises_error(self):
        """Test that both parameters together raises ValueError."""
        with pytest.raises(ValueError, match='mutually exclusive'):
            LBFGSBConfig(max_steps=30, convergence_threshold=0.001)

    def test_get_options_no_parameters(self):
        """Test get_options with no parameters - uses defaults."""
        config = LBFGSBConfig()
        options = config.get_options(num_parameters=10)

        assert 'disp' not in options
        assert 'maxfun' not in options
        assert 'ftol' not in options or options.get('ftol') == 2.220446049250313e-09
        assert 'gtol' not in options or options.get('gtol') == 1e-05

    def test_get_minimize_tol(self):
        """Test get_minimize_tol always returns None for L-BFGS-B."""
        config = LBFGSBConfig(convergence_threshold=0.01)
        assert config.get_minimize_tol() is None

    @patch('quantum_pipeline.solvers.optimizer_config.logging.getLogger')
    def test_validate_parameters_valid(self, mock_logger):
        """Test validate_parameters with valid parameters."""
        mock_logger_instance = MagicMock()
        mock_logger.return_value = mock_logger_instance

        config = LBFGSBConfig(max_steps=100)
        config.validate_parameters(num_parameters=10)

        mock_logger_instance.warning.assert_not_called()

    @patch('quantum_pipeline.solvers.optimizer_config.logging.getLogger')
    def test_validate_parameters_invalid_max_steps(self, mock_logger):
        """Test validate_parameters with invalid max_steps."""
        mock_logger_instance = MagicMock()
        mock_logger.return_value = mock_logger_instance

        config = LBFGSBConfig(max_steps=0)
        config.logger = mock_logger_instance
        config.validate_parameters(num_parameters=10)

        mock_logger_instance.warning.assert_called_once()
        assert 'should be >= 1' in mock_logger_instance.warning.call_args[0][0]


class TestCOBYLAConfig:
    """Test cases for COBYLA optimizer configuration."""

    def test_init_raises_error_with_both_parameters(self):
        """Test COBYLA config raises error when both parameters are provided."""
        with pytest.raises(ValueError, match='mutually exclusive'):
            COBYLAConfig(max_steps=200, convergence_threshold=0.05)

    def test_get_options_with_max_steps(self):
        """Test get_options with max_steps."""
        config = COBYLAConfig(max_steps=150)
        options = config.get_options(num_parameters=5)

        assert options['disp'] is False
        assert options['maxiter'] == 150

    def test_get_options_without_max_steps(self):
        """Test get_options without max_steps uses default."""
        config = COBYLAConfig()
        options = config.get_options(num_parameters=5)

        assert options['disp'] is False
        assert options['maxiter'] == 1000

    def test_get_minimize_tol_with_convergence(self):
        """Test get_minimize_tol returns convergence_threshold."""
        config = COBYLAConfig(convergence_threshold=0.02)
        assert config.get_minimize_tol() == 0.02

    def test_get_minimize_tol_without_convergence(self):
        """Test get_minimize_tol returns None when no convergence_threshold."""
        config = COBYLAConfig()
        assert config.get_minimize_tol() is None

    @patch('quantum_pipeline.solvers.optimizer_config.logging.getLogger')
    def test_validate_parameters_sufficient_iterations(self, mock_logger):
        """Test validate_parameters with sufficient iterations."""
        mock_logger_instance = MagicMock()
        mock_logger.return_value = mock_logger_instance

        config = COBYLAConfig(max_steps=20)
        config.validate_parameters(num_parameters=10)

        mock_logger_instance.warning.assert_not_called()

    @patch('quantum_pipeline.solvers.optimizer_config.logging.getLogger')
    def test_validate_parameters_insufficient_iterations(self, mock_logger):
        """Test validate_parameters with insufficient iterations."""
        mock_logger_instance = MagicMock()
        mock_logger.return_value = mock_logger_instance

        config = COBYLAConfig(max_steps=5)
        config.logger = mock_logger_instance
        config.validate_parameters(num_parameters=10)

        mock_logger_instance.warning.assert_called_once()
        warning_msg = mock_logger_instance.warning.call_args[0][0]
        assert 'less than recommended' in warning_msg
        assert '12' in warning_msg  # num_parameters + 2

    def test_validate_parameters_no_max_steps(self):
        """Test validate_parameters with no max_steps set."""
        config = COBYLAConfig()
        config.validate_parameters(num_parameters=10)


class TestSLSQPConfig:
    """Test cases for SLSQP optimizer configuration."""

    def test_init_raises_error_with_both_parameters(self):
        """Test SLSQP config raises error when both parameters are provided."""
        with pytest.raises(ValueError, match='mutually exclusive'):
            SLSQPConfig(max_steps=80, convergence_threshold=0.001)

    def test_get_options_with_convergence(self):
        """Test get_options with convergence_threshold."""
        config = SLSQPConfig(convergence_threshold=0.005)
        options = config.get_options(num_parameters=8)

        assert options['disp'] is False
        assert options['maxiter'] == 100  # Default when using convergence
        assert options['ftol'] == 0.005

    def test_get_options_without_convergence(self):
        """Test get_options without convergence_threshold."""
        config = SLSQPConfig(max_steps=40)
        options = config.get_options(num_parameters=8)

        assert options['disp'] is False
        assert options['maxiter'] == 40
        assert options['ftol'] == STEP_BUDGET_TOLERANCE  # pinned under a step budget

    def test_get_options_default_maxiter(self):
        """Test get_options uses default maxiter when not specified."""
        config = SLSQPConfig()
        options = config.get_options(num_parameters=8)

        assert options['maxiter'] == 100

    def test_get_minimize_tol_with_max_steps(self):
        """Test get_minimize_tol returns None when max_steps is set."""
        config = SLSQPConfig(max_steps=50)
        assert config.get_minimize_tol() is None

    def test_get_minimize_tol_without_max_steps(self):
        """Test get_minimize_tol returns convergence_threshold when no max_steps."""
        config = SLSQPConfig(convergence_threshold=0.01)
        assert config.get_minimize_tol() == 0.01

    @patch('quantum_pipeline.solvers.optimizer_config.logging.getLogger')
    def test_validate_parameters_invalid_max_steps(self, mock_logger):
        """Test validate_parameters with invalid max_steps."""
        mock_logger_instance = MagicMock()
        mock_logger.return_value = mock_logger_instance

        config = SLSQPConfig(max_steps=-5)
        config.logger = mock_logger_instance
        config.validate_parameters(num_parameters=5)

        mock_logger_instance.warning.assert_called_once()
        assert 'should be >= 1' in mock_logger_instance.warning.call_args[0][0]


class TestOptimizerConfigFactory:
    """Test cases for OptimizerConfigFactory."""

    def test_create_config_lbfgsb(self):
        """Test creating L-BFGS-B config with max_steps."""
        config = OptimizerConfigFactory.create_config(optimizer='L-BFGS-B', max_steps=100)

        assert isinstance(config, LBFGSBConfig)
        assert config.max_steps == 100
        assert config.convergence_threshold is None

    def test_create_config_lbfgsb_raises_with_both(self):
        """Test that factory raises error when both parameters are provided."""
        with pytest.raises(ValueError, match='mutually exclusive'):
            OptimizerConfigFactory.create_config(
                optimizer='L-BFGS-B', max_steps=100, convergence_threshold=0.01
            )

    def test_create_config_cobyla(self):
        """Test creating COBYLA config."""
        config = OptimizerConfigFactory.create_config(optimizer='COBYLA', max_steps=200)

        assert isinstance(config, COBYLAConfig)
        assert config.max_steps == 200
        assert config.convergence_threshold is None

    def test_create_config_slsqp(self):
        """Test creating SLSQP config."""
        config = OptimizerConfigFactory.create_config(
            optimizer='SLSQP', convergence_threshold=0.005
        )

        assert isinstance(config, SLSQPConfig)
        assert config.max_steps is None
        assert config.convergence_threshold == 0.005

    def test_create_config_unsupported_optimizer(self):
        """Test creating config for unsupported optimizer raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            OptimizerConfigFactory.create_config(optimizer='UNSUPPORTED')

        assert 'Unsupported optimizer: UNSUPPORTED' in str(exc_info.value)
        assert 'L-BFGS-B' in str(exc_info.value)
        assert 'COBYLA' in str(exc_info.value)
        assert 'SLSQP' in str(exc_info.value)

    def test_get_supported_optimizers(self):
        """Test get_supported_optimizers returns correct list."""
        optimizers = OptimizerConfigFactory.get_supported_optimizers()

        assert isinstance(optimizers, list)
        assert 'L-BFGS-B' in optimizers
        assert 'COBYLA' in optimizers
        assert 'SLSQP' in optimizers

    def test_register_optimizer(self, monkeypatch):
        """Test registering a new optimizer."""
        # register_optimizer mutates the class-level registry: work on a copy so
        # the 'CUSTOM' entry does not leak into other tests
        monkeypatch.setattr(
            OptimizerConfigFactory, '_configs', dict(OptimizerConfigFactory._configs)
        )

        class CustomConfig(OptimizerConfig):
            def get_options(self, num_parameters: int):
                return {'custom': True}

            def get_minimize_tol(self):
                return None

            def validate_parameters(self, num_parameters: int):
                pass

        OptimizerConfigFactory.register_optimizer('CUSTOM', CustomConfig)

        config = OptimizerConfigFactory.create_config('CUSTOM')
        assert isinstance(config, CustomConfig)

        assert 'CUSTOM' in OptimizerConfigFactory.get_supported_optimizers()

    def test_create_config_no_parameters(self):
        """Test creating config with no optional parameters."""
        config = OptimizerConfigFactory.create_config('L-BFGS-B')

        assert isinstance(config, LBFGSBConfig)
        assert config.max_steps is None
        assert config.convergence_threshold is None


class TestGetOptimizerConfiguration:
    """Test cases for the convenience function."""

    def test_get_optimizer_configuration_lbfgsb(self):
        """Test convenience function with L-BFGS-B max_steps."""
        options, minimize_tol = get_optimizer_configuration(
            optimizer='L-BFGS-B', max_steps=50, num_parameters=10
        )

        assert isinstance(options, dict)
        assert 'maxfun' not in options
        assert options['maxiter'] == 50
        assert options['ftol'] == 1e-15
        assert options['gtol'] == 1e-15
        assert minimize_tol is None

    def test_get_optimizer_configuration_lbfgsb_convergence(self):
        """Test convenience function with L-BFGS-B convergence_threshold."""
        options, minimize_tol = get_optimizer_configuration(
            optimizer='L-BFGS-B', convergence_threshold=0.01, num_parameters=10
        )

        assert isinstance(options, dict)
        assert options['maxiter'] == 15000  # High default
        assert options['ftol'] == 0.01
        assert options['gtol'] == 0.01
        assert minimize_tol is None

    def test_get_optimizer_configuration_cobyla(self):
        """Test convenience function with COBYLA max_steps."""
        options, minimize_tol = get_optimizer_configuration(
            optimizer='COBYLA', max_steps=100, num_parameters=5
        )

        assert isinstance(options, dict)
        assert options['maxiter'] == 100
        assert minimize_tol is None

    def test_get_optimizer_configuration_cobyla_convergence(self):
        """Test convenience function with COBYLA convergence_threshold."""
        options, minimize_tol = get_optimizer_configuration(
            optimizer='COBYLA', convergence_threshold=0.02, num_parameters=5
        )

        assert isinstance(options, dict)
        assert options['maxiter'] == 1000  # Default
        assert minimize_tol == 0.02

    @patch('quantum_pipeline.solvers.optimizer_config.logging.getLogger')
    def test_get_optimizer_configuration_validation_called(self, mock_logger):
        """Test that validation is called by convenience function."""
        mock_logger_instance = MagicMock()
        mock_logger.return_value = mock_logger_instance

        # This should trigger a validation warning
        options, _minimize_tol = get_optimizer_configuration(
            optimizer='COBYLA',
            max_steps=2,  # Too small
            num_parameters=10,
        )

        # The validation should have been called and logged a warning
        # We can't easily test the exact warning without more complex mocking,
        # but we can test that the function completed successfully
        assert isinstance(options, dict)
        assert options['maxiter'] == 2

    def test_get_optimizer_configuration_unsupported(self):
        """Test convenience function with unsupported optimizer."""
        with pytest.raises(ValueError):
            get_optimizer_configuration(optimizer='INVALID', num_parameters=5)


class TestOptimizerConfigAbstractBase:
    """Test cases for the abstract base class."""

    def test_cannot_instantiate_abstract_base(self):
        """Test that OptimizerConfig cannot be instantiated directly."""
        with pytest.raises(TypeError):
            OptimizerConfig()

    def test_abstract_methods_must_be_implemented(self):
        """Test that subclasses must implement all abstract methods."""

        class IncompleteConfig(OptimizerConfig):
            pass  # Missing all abstract methods

        with pytest.raises(TypeError):
            IncompleteConfig()

    def test_concrete_implementation_works(self):
        """Test that proper implementation of abstract class works."""

        class ConcreteConfig(OptimizerConfig):
            def get_options(self, num_parameters: int):
                return {'test': True}

            def get_minimize_tol(self):
                return 0.01

            def validate_parameters(self, num_parameters: int):
                pass

        config = ConcreteConfig(max_steps=10)
        assert config.max_steps == 10
        assert config.convergence_threshold is None
        assert config.get_options(5) == {'test': True}
        assert config.get_minimize_tol() == 0.01

    def test_concrete_implementation_raises_with_both(self):
        """Test that validation works in abstract base class."""

        class ConcreteConfig(OptimizerConfig):
            def get_options(self, num_parameters: int):
                return {'test': True}

            def get_minimize_tol(self):
                return 0.01

            def validate_parameters(self, num_parameters: int):
                pass

        with pytest.raises(ValueError, match='mutually exclusive'):
            ConcreteConfig(max_steps=10, convergence_threshold=0.01)


# Integration tests
class TestOptimizerConfigIntegration:
    """Integration tests combining multiple components."""

    @pytest.mark.parametrize('optimizer', ['L-BFGS-B', 'COBYLA', 'SLSQP'])
    def test_full_workflow_all_optimizers(self, optimizer):
        """Test complete workflow for all supported optimizers with max_steps."""
        max_steps = 50
        num_parameters = 10

        # Create config with max_steps only
        config = OptimizerConfigFactory.create_config(optimizer=optimizer, max_steps=max_steps)

        # Validate
        config.validate_parameters(num_parameters)

        # Get configuration
        options = config.get_options(num_parameters)
        minimize_tol = config.get_minimize_tol()

        assert isinstance(options, dict)
        # L-BFGS-B drops disp: scipy 1.18 no longer accepts it there.
        assert options.get('disp', False) is False
        assert 'maxiter' in options
        assert options['maxiter'] == max_steps
        assert minimize_tol is None or isinstance(minimize_tol, float)

    @pytest.mark.parametrize('optimizer', ['L-BFGS-B', 'COBYLA', 'SLSQP'])
    def test_full_workflow_convergence(self, optimizer):
        """Test complete workflow for all supported optimizers with convergence_threshold."""
        convergence_threshold = 0.01
        num_parameters = 10

        # Create config with convergence_threshold only
        config = OptimizerConfigFactory.create_config(
            optimizer=optimizer, convergence_threshold=convergence_threshold
        )

        # Validate
        config.validate_parameters(num_parameters)

        # Get configuration
        options = config.get_options(num_parameters)
        minimize_tol = config.get_minimize_tol()

        assert isinstance(options, dict)
        # L-BFGS-B drops disp: scipy 1.18 no longer accepts it there.
        assert options.get('disp', False) is False
        assert 'maxiter' in options  # All should have maxiter in convergence mode
        assert minimize_tol is None or isinstance(minimize_tol, float)

    def test_convenience_function_matches_direct_usage(self):
        """Test that convenience function produces same result as direct usage."""
        optimizer = 'L-BFGS-B'
        max_steps = 100
        num_parameters = 8

        # Direct usage
        config = OptimizerConfigFactory.create_config(optimizer=optimizer, max_steps=max_steps)
        config.validate_parameters(num_parameters)
        direct_options = config.get_options(num_parameters)
        direct_tol = config.get_minimize_tol()

        # Convenience function
        conv_options, conv_tol = get_optimizer_configuration(
            optimizer=optimizer, max_steps=max_steps, num_parameters=num_parameters
        )

        # Should be identical
        assert direct_options == conv_options
        assert direct_tol == conv_tol


class TestGenericConfig:
    """Tests for GenericConfig — the generic optimizer configuration for new scipy optimizers."""

    @pytest.mark.parametrize('optimizer', ['Nelder-Mead', 'Powell', 'BFGS', 'CG', 'TNC'])
    def test_defaults_no_params(self, optimizer):
        """Test that GenericConfig returns research-backed defaults when no params given."""
        config = GenericConfig(optimizer)
        options = config.get_options(num_parameters=24)

        assert options['disp'] is False
        iter_key = 'maxfun' if optimizer == 'TNC' else 'maxiter'
        assert iter_key in options
        assert options[iter_key] > 0

    def test_nelder_mead_default_maxiter(self):
        """5000 steps; scipy's counter starts at 1, so maxiter is one above."""
        config = GenericConfig('Nelder-Mead')
        assert config.get_options(10)['maxiter'] == 5001

    def test_powell_default_maxiter(self):
        config = GenericConfig('Powell')
        assert config.get_options(10)['maxiter'] == 10000

    def test_bfgs_default_maxiter(self):
        config = GenericConfig('BFGS')
        assert config.get_options(10)['maxiter'] == 1000

    def test_cg_default_maxiter(self):
        config = GenericConfig('CG')
        assert config.get_options(10)['maxiter'] == 2000

    def test_tnc_default_maxfun(self):
        config = GenericConfig('TNC')
        opts = config.get_options(10)
        assert 'maxiter' not in opts
        assert opts['maxfun'] == DEFAULTS['max_evaluations']

    def test_custom_max_steps(self):
        config = GenericConfig('BFGS', max_steps=200)
        assert config.get_options(10)['maxiter'] == 200

    def test_tnc_max_steps_alone_does_not_become_maxfun(self):
        """The step budget is enforced from the step callback; it must not cap evaluations."""
        assert GenericConfig('TNC', max_steps=200).get_options(10) == {
            'disp': False,
            'maxfun': DEFAULTS['max_evaluations'],
            'xtol': STEP_BUDGET_TOLERANCE,
            'gtol': STEP_BUDGET_TOLERANCE,
        }

    def test_convergence_threshold_passed_as_tol(self):
        config = GenericConfig('CG', convergence_threshold=1e-6)
        assert config.get_minimize_tol() == 1e-6

    def test_no_convergence_threshold_returns_none_tol(self):
        config = GenericConfig('BFGS')
        assert config.get_minimize_tol() is None

    def test_mutual_exclusion_raises(self):
        with pytest.raises(ValueError, match='mutually exclusive'):
            GenericConfig('BFGS', max_steps=100, convergence_threshold=1e-5)

    @pytest.mark.parametrize('optimizer', ['Nelder-Mead', 'Powell', 'BFGS', 'CG', 'TNC'])
    def test_factory_creates_generic_config(self, optimizer):
        """Test that the factory creates a GenericConfig for each new optimizer."""
        config = OptimizerConfigFactory.create_config(optimizer)
        assert isinstance(config, GenericConfig)

    @pytest.mark.parametrize('optimizer', ['Nelder-Mead', 'Powell', 'BFGS', 'CG', 'TNC'])
    def test_get_optimizer_configuration_works(self, optimizer):
        """Test end-to-end convenience function for each new optimizer."""
        options, tol = get_optimizer_configuration(optimizer, num_parameters=24)
        iter_key = 'maxfun' if optimizer == 'TNC' else 'maxiter'
        assert iter_key in options
        assert options[iter_key] > 0
        assert tol is None

    @pytest.mark.parametrize('optimizer', ['Nelder-Mead', 'Powell', 'BFGS', 'CG', 'TNC'])
    def test_get_optimizer_configuration_with_convergence(self, optimizer):
        """Test convergence threshold is passed through for each new optimizer."""
        _options, tol = get_optimizer_configuration(
            optimizer, convergence_threshold=1e-6, num_parameters=24
        )
        assert tol == 1e-6

    @pytest.mark.parametrize(
        ('optimizer', 'key', 'expected'),
        [
            ('Nelder-Mead', 'maxiter', 301),
            ('Powell', 'maxiter', 300),
            ('BFGS', 'maxiter', 300),
            ('CG', 'maxiter', 300),
            ('TNC', 'maxfun', DEFAULTS['max_evaluations']),
        ],
    )
    def test_get_optimizer_configuration_with_max_steps(self, optimizer, key, expected):
        """max_steps overrides the default maxiter, one above it for Nelder-Mead."""
        options, _tol = get_optimizer_configuration(optimizer, max_steps=300, num_parameters=24)
        assert options[key] == expected

    @pytest.mark.parametrize(
        ('optimizer', 'key', 'expected'),
        [
            ('Nelder-Mead', 'maxiter', 51),
            ('Powell', 'maxiter', 50),
            ('BFGS', 'maxiter', 50),
            ('CG', 'maxiter', 50),
            ('TNC', 'maxfun', 999),
        ],
    )
    def test_generic_config_accepts_the_split_budget_through_the_factory(
        self, optimizer, key, expected
    ):
        """The factory lambdas splat keywords, so a narrow GenericConfig signature would raise
        TypeError for all five."""
        options, _tol = get_optimizer_configuration(
            optimizer, max_steps=50, max_evaluations=999, num_parameters=10
        )
        assert options[key] == expected

    def test_all_new_optimizers_in_supported_list(self):
        supported = OptimizerConfigFactory.get_supported_optimizers()
        for opt in ['Nelder-Mead', 'Powell', 'BFGS', 'CG', 'TNC']:
            assert opt in supported


class TestNewtonCGAndTrustConstr:
    """Newton-CG and trust-constr take an analytic jac and no Hessian."""

    @staticmethod
    def _fg(x):
        return float(x @ x), 2.0 * x

    def test_newton_cg_uses_generic_config_with_maxiter_only(self):
        config = OptimizerConfigFactory.create_config('Newton-CG')
        assert isinstance(config, GenericConfig)
        assert config.get_options(10) == {'disp': False, 'maxiter': 1000}

    def test_trust_constr_default_options(self):
        config = OptimizerConfigFactory.create_config('trust-constr')
        assert isinstance(config, TrustConstrConfig)
        assert config.get_options(10) == {'disp': False, 'maxiter': 1001}
        assert config.get_minimize_tol() is None

    def test_trust_constr_max_steps_sets_tight_tolerances(self):
        options = TrustConstrConfig(max_steps=50).get_options(10)
        # 50 steps: scipy counts its callback at x0 as the first iteration, so maxiter is 51.
        assert options == {'disp': False, 'maxiter': 51, 'xtol': 1e-15, 'gtol': 1e-15}

    def test_trust_constr_convergence_threshold_is_tol(self):
        config = TrustConstrConfig(convergence_threshold=1e-6)
        assert config.get_minimize_tol() == 1e-6
        assert 'xtol' not in config.get_options(10)

    def test_trust_constr_mutual_exclusion_raises(self):
        with pytest.raises(ValueError, match='mutually exclusive'):
            TrustConstrConfig(max_steps=10, convergence_threshold=1e-6)

    @pytest.mark.parametrize('optimizer', ['Newton-CG', 'trust-constr'])
    @pytest.mark.parametrize(
        'kwargs', [{}, {'max_steps': 100}, {'max_steps': 100, 'max_evaluations': 5000}]
    )
    def test_options_are_accepted_by_scipy(self, optimizer, kwargs):
        options, tol = get_optimizer_configuration(optimizer, num_parameters=2, **kwargs)
        result = minimize(
            self._fg, np.array([1.0, 2.0]), jac=True, method=optimizer, options=options, tol=tol
        )
        assert result.success
        assert np.linalg.norm(result.x) < 1e-3

    @pytest.mark.parametrize('optimizer', OptimizerConfigFactory.get_supported_optimizers())
    @pytest.mark.parametrize(
        'kwargs',
        [
            {},
            {'max_steps': 20},
            {'convergence_threshold': 1e-6},
            {'max_steps': 20, 'max_evaluations': 5000},
            {'max_evaluations': 5000, 'convergence_threshold': 1e-6},
        ],
    )
    def test_options_raise_no_scipy_warning(self, optimizer, kwargs):
        """Every option we pass is one scipy still accepts. An unknown or deprecated key only
        warns (L-BFGS-B 'disp': deprecated in scipy 1.17, 'Unknown solver options' in 1.18),
        so warnings are turned into errors here."""
        options, tol = get_optimizer_configuration(optimizer, num_parameters=2, **kwargs)
        gradient = optimizer in GRADIENT_OPTIMIZERS
        objective = self._fg if gradient else (lambda x: float(x @ x))
        with warnings.catch_warnings():
            warnings.simplefilter('error', OptimizeWarning)
            warnings.simplefilter('error', DeprecationWarning)
            minimize(
                objective,
                np.array([1.0, 2.0]),
                jac=True if gradient else None,
                method=optimizer,
                options=options,
                tol=tol,
            )

    def test_newton_cg_without_jac_raises(self):
        """Why Newton-CG is analytic-path-only: scipy refuses to run it without a gradient."""
        with pytest.raises(ValueError, match='Jacobian is required'):
            minimize(lambda x: float(x @ x), np.array([1.0, 2.0]), method='Newton-CG')

    def test_both_in_supported_list(self):
        supported = OptimizerConfigFactory.get_supported_optimizers()
        assert 'Newton-CG' in supported
        assert 'trust-constr' in supported


class TestStepBudgetSemantics:
    """maxiter is max_steps, maxfun is max_evaluations, and the two are set independently."""

    def test_maxiter_from_steps_and_maxfun_from_evaluations(self):
        options, _ = get_optimizer_configuration(
            optimizer='L-BFGS-B', max_steps=300, max_evaluations=20000, num_parameters=112
        )
        assert options == {'maxiter': 300, 'ftol': 1e-15, 'gtol': 1e-15, 'maxfun': 20000}

    def test_no_disp_key_for_lbfgsb_in_any_branch(self):
        for kwargs in (
            {},
            {'max_steps': 50},
            {'max_evaluations': 500},
            {'convergence_threshold': 1e-6},
            {'max_steps': 50, 'max_evaluations': 500},
            {'max_evaluations': 500, 'convergence_threshold': 1e-6},
        ):
            options, _ = get_optimizer_configuration('L-BFGS-B', num_parameters=4, **kwargs)
            assert 'disp' not in options, kwargs

    def test_maxfun_is_emitted_in_convergence_mode_too(self):
        options, tol = get_optimizer_configuration(
            'L-BFGS-B', max_evaluations=20000, convergence_threshold=1e-6, num_parameters=32
        )
        assert options == {'maxiter': 15000, 'ftol': 1e-6, 'gtol': 1e-6, 'maxfun': 20000}
        # L-BFGS-B takes its tolerances through options, never through tol.
        assert tol is None

    def test_max_evaluations_alone_keeps_scipy_tolerances(self):
        options, _ = get_optimizer_configuration('L-BFGS-B', max_evaluations=500)
        assert options == {'maxiter': 15000, 'maxfun': 500}

    def test_max_steps_and_convergence_threshold_are_exclusive(self):
        with pytest.raises(ValueError, match='mutually exclusive'):
            LBFGSBConfig(max_steps=50, convergence_threshold=1e-6)

    def test_max_evaluations_and_convergence_threshold_may_be_combined(self):
        config = LBFGSBConfig(max_evaluations=500, convergence_threshold=1e-6)
        assert config.max_steps is None
        assert config.max_evaluations == 500

    def test_tnc_prefers_max_evaluations_over_max_steps(self):
        options, _ = get_optimizer_configuration(
            'TNC', max_steps=50, max_evaluations=999, num_parameters=10
        )
        assert options['maxfun'] == 999
        assert 'maxiter' not in options

    @pytest.mark.parametrize('optimizer', ['COBYLA', 'SLSQP', 'trust-constr', 'Newton-CG'])
    def test_step_only_optimizers_ignore_max_evaluations(self, optimizer):
        with_evals, _ = get_optimizer_configuration(
            optimizer, max_steps=40, max_evaluations=999, num_parameters=10
        )
        without_evals, _ = get_optimizer_configuration(optimizer, max_steps=40, num_parameters=10)
        assert with_evals == without_evals
        assert with_evals['maxiter'] == (41 if optimizer == 'trust-constr' else 40)
        assert 'maxfun' not in with_evals

    @pytest.mark.parametrize('optimizer', OptimizerConfigFactory.get_supported_optimizers())
    def test_every_registered_config_accepts_the_full_keyword_set(self, optimizer):
        config = OptimizerConfigFactory.create_config(optimizer, max_steps=10, max_evaluations=20)
        assert config.max_steps == 10
        assert config.max_evaluations == 20
        steps_only = OptimizerConfigFactory.create_config(optimizer, max_steps=10)
        assert steps_only.max_steps == 10
        assert steps_only.max_evaluations is None


class TestStepLimit:
    """step_limit gives the limit in recorded steps, whatever the optimiser's own counter."""

    @pytest.mark.parametrize('optimizer', ['trust-constr', 'Nelder-Mead'])
    def test_counters_that_start_at_one_are_offset(self, optimizer):
        options, _ = get_optimizer_configuration(optimizer, max_steps=7, num_parameters=4)

        assert options['maxiter'] == 8
        assert step_limit(optimizer, options, 7) == 7

    @pytest.mark.parametrize('optimizer', ['L-BFGS-B', 'SLSQP', 'BFGS', 'CG', 'Powell', 'COBYLA'])
    def test_other_optimizers_pass_the_limit_through(self, optimizer):
        options, _ = get_optimizer_configuration(optimizer, max_steps=7, num_parameters=4)

        assert options['maxiter'] == 7
        assert step_limit(optimizer, options, 7) == 7

    def test_tnc_has_no_scipy_step_cap(self):
        options, _ = get_optimizer_configuration('TNC', max_steps=7, num_parameters=4)

        assert 'maxiter' not in options
        assert step_limit('TNC', options, 7) == 7
        assert step_limit('TNC', options, None) is None

    def test_default_limit_is_read_from_the_options(self):
        options, _ = get_optimizer_configuration('trust-constr', convergence_threshold=1e-6)

        assert step_limit('trust-constr', options, None) == 1000


class TestStepBudgetTolerancePins:
    """Label blindness: under a step budget every optimiser stops on the budget or a numerical
    floor, never on a tolerance that differs per optimiser. Convergence mode keeps its threshold."""

    # The tolerance options each optimiser has pinned. BFGS, CG, COBYLA and Newton-CG are not
    # pinned (pin ladder 2026-11-06); Powell keeps ftol only and TNC drops ftol.
    PINS: ClassVar[dict[str, tuple[str, ...]]] = {
        'L-BFGS-B': ('ftol', 'gtol'),
        'COBYLA': (),
        'SLSQP': ('ftol',),
        'trust-constr': ('xtol', 'gtol'),
        'Nelder-Mead': ('xatol', 'fatol'),
        'Powell': ('ftol',),
        'BFGS': (),
        'CG': (),
        'TNC': ('xtol', 'gtol'),
        'Newton-CG': (),
    }

    @staticmethod
    def _effective(options, tol):
        return {**options, 'tol': tol}

    def test_the_table_covers_every_supported_optimizer(self):
        assert set(self.PINS) == set(OptimizerConfigFactory.get_supported_optimizers())

    @pytest.mark.parametrize('optimizer', sorted(PINS))
    def test_pinned_under_max_steps(self, optimizer):
        options, tol = get_optimizer_configuration(optimizer, max_steps=50, num_parameters=10)
        effective = self._effective(options, tol)

        for key in self.PINS[optimizer]:
            assert effective[key] == STEP_BUDGET_TOLERANCE, key

    @pytest.mark.parametrize('optimizer', sorted(PINS))
    def test_only_the_tabled_options_are_pinned(self, optimizer):
        options, tol = get_optimizer_configuration(optimizer, max_steps=50, num_parameters=10)
        effective = self._effective(options, tol)

        pinned = {k for k, v in effective.items() if v == STEP_BUDGET_TOLERANCE}
        assert pinned == set(self.PINS[optimizer])

    def test_the_module_table_is_the_single_switch(self, monkeypatch):
        """Emptying `_STEP_BUDGET_PINS` unpins every optimiser, the four classes with inline pins
        before this change included."""
        monkeypatch.setattr(optimizer_config, '_STEP_BUDGET_PINS', {})
        for optimizer in self.PINS:
            options, tol = get_optimizer_configuration(optimizer, max_steps=50, num_parameters=10)
            assert STEP_BUDGET_TOLERANCE not in {**options, 'tol': tol}.values(), optimizer

    @pytest.mark.parametrize('optimizer', sorted(PINS))
    @pytest.mark.parametrize('kwargs', [{'convergence_threshold': 1e-6}, {}])
    def test_not_pinned_without_a_step_budget(self, optimizer, kwargs):
        options, tol = get_optimizer_configuration(optimizer, num_parameters=10, **kwargs)
        effective = self._effective(options, tol)

        for key in self.PINS[optimizer]:
            assert effective.get(key) != STEP_BUDGET_TOLERANCE, key


def test_budgets_are_keyword_only():
    """A positional third argument used to be convergence_threshold; it must not bind silently.

    ``get_optimizer_configuration('L-BFGS-B', None, 1e-6)`` set convergence_threshold before the
    budgets were split, and set maxfun=1e-06 after: a tolerance became an evaluation ceiling.
    """
    with pytest.raises(TypeError):
        get_optimizer_configuration('L-BFGS-B', None, 1e-6)  # type: ignore[misc]


def test_config_classes_reject_positional_budgets():
    """The same rule on the classes, so an old positional call fails instead of rebinding."""
    with pytest.raises(TypeError):
        LBFGSBConfig(100)  # type: ignore[misc]
