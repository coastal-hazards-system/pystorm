"""solver - thin wrappers around the _pst pybind11 extension.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

The bindings expose native kernels. The sampling modules select the
available implementation and handle Python fallbacks.

Public API
----------
  CPP_KERNEL_AVAILABLE              bool - True iff ``_pst`` imported
  CPP_GPD_FIT_AVAILABLE             bool - True iff ``_pst`` carries the GPD fit
  CPP_FULL_BOOTSTRAP_AVAILABLE      bool - True iff ``_pst`` carries the
                                    full-bootstrap replicate loop
  bootstrap_truncated_cpp(...)      direct call into the C++ kernel
  gpd_kernel()                      the ``_pst`` module when the GPD fit is
                                    available and enabled, else None
  full_bootstrap_kernel()           the ``_pst`` module when the full-bootstrap
                                    loop is available and enabled, else None

The GPD fit entries (``gpd_profile_fit``, ``gpd_fit_mle_clipped`` and the two
batched forms) reproduce ``gpd_profile.profile_fit`` and the "mle" branch of
``gpd_fit.fit_gpd_clipped`` number for number; the Python callers use them
whenever ``gpd_kernel()`` returns the module and keep their own code as the
fallback. Setting ``CPP_GPD_FIT_AVAILABLE = False`` on this module selects the
Python path explicitly, which is how the equivalence tests run both.
"""

import numpy as np

try:
    from . import _pst  # type: ignore[attr-defined]
    CPP_KERNEL_AVAILABLE = True
    CPP_KERNEL_IMPORT_ERROR = None
except ImportError as exc:
    # Retain the reason. A missing kernel is not an error (the pure-Python
    # fallback is correct), but "built for the wrong interpreter" and "never
    # built" are very different situations and the operator cannot tell them
    # apart from a silent fallback.
    _pst = None
    CPP_KERNEL_AVAILABLE = False
    CPP_KERNEL_IMPORT_ERROR = exc

# A kernel built before the GPD fit was added still imports; it just lacks
# these entries, and the Python fit is used.
CPP_GPD_FIT_AVAILABLE = bool(
    CPP_KERNEL_AVAILABLE
    and hasattr(_pst, "gpd_fit_mle_clipped_columns")
    and hasattr(_pst, "gpd_fit_mle_clipped_thresholds"))


# A kernel built before the full-bootstrap loop was added still imports; the
# Python reference loop (sampling/full_bootstrap.py) then runs instead.
CPP_FULL_BOOTSTRAP_AVAILABLE = bool(
    CPP_KERNEL_AVAILABLE and getattr(_pst, "supports_endpoint_fit", False))


def full_bootstrap_kernel():
    """The ``_pst`` module when its full-bootstrap loop is available, else None.

    Read at CALL time, so a test can force the Python reference by setting
    ``solver.CPP_FULL_BOOTSTRAP_AVAILABLE = False``.
    """
    return _pst if CPP_FULL_BOOTSTRAP_AVAILABLE else None


def gpd_kernel():
    """The ``_pst`` module when its GPD fit is available and enabled, else None.

    Read at CALL time, so a test (or an operator) can switch to the Python
    fit by setting ``solver.CPP_GPD_FIT_AVAILABLE = False``.
    """
    return _pst if CPP_GPD_FIT_AVAILABLE else None


# Mapping from BootstrapConfig.distribution to the C++ NoiseKind enum value.
_KIND_TO_INT = {"gaussian": 0, "uniform": 1}


def bootstrap_truncated_cpp(
    pot:          np.ndarray,
    n_sims:       int,
    distribution: str,
    trunc_lo:     float,
    trunc_hi:     float,
    seed:         int,
) -> np.ndarray:
    """Call ``_pst.bootstrap_truncated`` and return a ``(n_pot, n_sims)`` array.

    Parameters mirror ``probabilistic_simulation_technique.config.BootstrapConfig``
    with the addition of an explicit integer seed. Raises ``RuntimeError`` if
    the C++ extension is not built or installed.
    """
    if not CPP_KERNEL_AVAILABLE:
        raise RuntimeError(
            "_pst extension is not available; build it with "
            "`python backend/engines/build.py` or use the pure-Python fallback "
            "in sampling/bootstrap.py."
        )

    kind = _KIND_TO_INT.get(distribution.lower())
    if kind is None:
        raise ValueError(
            f"unknown distribution '{distribution}'; expected one of "
            f"{list(_KIND_TO_INT)}"
        )

    pot_arr = np.ascontiguousarray(pot, dtype=np.float64).ravel()
    return _pst.bootstrap_truncated(
        pot_arr, int(n_sims), int(kind), float(trunc_lo), float(trunc_hi), int(seed),
    )
