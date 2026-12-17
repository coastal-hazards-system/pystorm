# probabilistic_simulation_technique - C++ engine

Header-only truncated-noise bootstrap kernel, profile-likelihood GPD fit and
full-bootstrap replicate loop for the PST inner loops, plus the `_pst`
pybind11 binding.

| Artifact                | Role                                                            |
|-------------------------|-----------------------------------------------------------------|
| `PSTBootstrap.hpp`      | `pst::bootstrap()` - descending POT + spacing perturbation     |
| `PSTGpdFit.hpp`         | `pst::gpd::` - the "mle" GPD fit, same numbers as the Python fit |
| `PSTFullBootstrap.hpp`  | `pst::full::` - one full-bootstrap replicate (QDO, fit, assembly, log-AER interpolation), same numbers as `sampling/full_bootstrap.py` |
| `pst_bindings.cpp`      | pybind11 module → `_pst.bootstrap_truncated()`, the GPD fits, `_pst.full_bootstrap_replicates()` |
| `CMakeLists.txt`        | CMake target; installs into `../python/probabilistic_simulation_technique/` |
| `build.py`              | Standalone build helper (setuptools → CMake → direct compiler) |

## Build

```bash
python build.py            # in-place, installs into the Python package
python build.py clean      # remove _build/ and the installed .pyd / .so
```

Requires `pybind11` (`pip install pybind11`) and a C++17 toolchain (MSVC on
Windows, gcc/clang elsewhere).

The GPD fit must round exactly as NumPy does, so the build disables fused
multiply-add (`-ffp-contract=off`). On Windows the kernel resolves `log1p`,
`log`, `exp`, `log10`, `pow` and (for the GPD quantile) `expm1` from
`ucrtbase.dll`, the runtime NumPy and SciPy use.
With MinGW the assembler is told to emit unaligned vector moves, because
MinGW does not align the stack to 32 bytes and the AVX2 screening loop may
spill.

## CyHAN v2.2 install destination

Per CyHAN v2.2 §16.2 / §16.5, the compiled `_pst.cp<py>-<plat>.{pyd,so}`
extension lives inside the expanded orchestration package, so callers write:

```python
from probabilistic_simulation_technique import _pst
```

Both `CMakeLists.txt` (via `install(TARGETS … LIBRARY DESTINATION …)`) and
`build.py` (via direct copy) honor that destination.
