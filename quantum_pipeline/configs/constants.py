"""Constants for quantum simulation algorithm parameters.

Physics/algorithm constants used by the simulation engine. Separate from DEFAULTS,
those are user-facing CLI defaults.
"""

# Width in radians of the random push away from the Hartree-Fock start.
# There most circuits have no slope and a gradient optimizer stays;
# too wide a push starts far off for some molecules.
# Measurements: --init-sigma in docs/usage/configuration.md.
DEFAULT_INIT_SIGMA = 0.1

# L-BFGS-B optimizer defaults
LBFGSB_DEFAULT_MAXITER = 15000

# COBYLA optimizer defaults
COBYLA_DEFAULT_MAXITER = 1000

# SLSQP optimizer defaults
SLSQP_DEFAULT_MAXITER = 100

# Newton-CG optimizer defaults
NEWTON_CG_DEFAULT_MAXITER = 1000
# Length of the parameter move that estimates the second derivative, in radians
HESSIAN_PRODUCT_STEP = 1e-5

# trust-constr optimizer defaults
TRUSTCONSTR_DEFAULT_MAXITER = 1000

# Optimizers that can use an analytic gradient and need no full Hessian.
# (matrix of second derivatives of the energy with respect to ansatz params)
#
# The fast path is the exact statevector run that computes energies and gradients
# analytically instead of sampling shots.
#
# Dogleg, trust-ncg, trust-exact and trust-krylov need one, so they are excluded.
# Newton-CG needs a gradient, so it only runs on the fast path.
#
# Every name here must also be configurable through OptimizerConfigFactory.
GRADIENT_OPTIMIZERS = frozenset(
    {'L-BFGS-B', 'BFGS', 'CG', 'TNC', 'SLSQP', 'Newton-CG', 'trust-constr'}
)

# Largest problem the fast path takes. ReverseEstimatorGradient builds a sparse matrix of the
# Hamiltonian on every call; at 20 qubits (H2 cc-pVDZ) that passed 11 GiB RSS and was OOM-killed.
# Larger problems fall back to the Aer exact path, whose statevector is 16 MiB at 20 qubits.
FAST_PATH_MAX_QUBITS = 16

# Largest circuit whose final state is computed after the run.
# Time and memory double with every qubit.
FINAL_STATE_MAX_QUBITS = 20

# A final state this many electrons away from the molecule's own number counts as drifted.
SECTOR_DRIFT_TOLERANCE = 0.01

# The backend name stored in VQEInitialData.backend for fast-path runs.
# A fast-path run has no Aer backend object, so it needs a name of its own.
# This lets the dataset tell a fast-path run from an Aer run without adding a field.
FAST_PATH_BACKEND = 'statevector_analytic'
