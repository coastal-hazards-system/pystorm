"""version - published PST method versions.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

The method version names WHAT a published PST curve means, so it is recorded
in every output table's metadata and in ``PSTResult``. It is distinct from
the package version in ``pyproject.toml``, which tracks the code.

  1.0.0  bootstrap scope "tail", the fixed-threshold bootstrap CI.
  1.1.0  full CI with fixed-count resampling, percentile limits, the
         "refuse" failure rule, and the fixed-threshold bootstrap mean as BE.
  1.3.0  full-bootstrap empirical endpoint extension in log AER.
  1.2.0  observed-record BE and whole-year full-bootstrap CI with the "bound"
         failure rule. Alternate settings are recorded in the output footers.
"""

METHOD_VERSION_BY_SCOPE = {"full": "1.3.0", "tail": "1.0.0"}
DEFAULT_BOOTSTRAP_SCOPE = "full"
METHOD_VERSION = METHOD_VERSION_BY_SCOPE[DEFAULT_BOOTSTRAP_SCOPE]


def method_version(scope: str, *, best_estimate: str = "initial",
                   resampling_design: str = "whole_year",
                   ci_interval: str = "percentile",
                   failure_rule: str = "bound", endpoint_fraction: float = 0.40) -> str:
    """Return the method version, including the reproducible legacy full run."""
    if scope == "full" and endpoint_fraction > 0:
        return METHOD_VERSION_BY_SCOPE[scope]
    if scope == "full" and (best_estimate, resampling_design, ci_interval,
                            failure_rule) == (
            "bootstrap_mean", "fixed_count", "percentile", "refuse"):
        return "1.1.0"
    if scope == "full":
        return "1.2.0"
    try:
        return METHOD_VERSION_BY_SCOPE[scope]
    except KeyError:
        raise ValueError(
            f"bootstrap_scope must be one of {sorted(METHOD_VERSION_BY_SCOPE)}; "
            f"got {scope!r}") from None
