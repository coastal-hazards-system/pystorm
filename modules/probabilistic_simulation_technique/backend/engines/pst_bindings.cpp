/**
 * @file        pst_bindings.cpp
 * @brief       pybind11 layer exposing the PST kernels to Python.
 *
 * @author      Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
 *
 * Wraps pst::bootstrap(), the profile-likelihood GPD fit of PSTGpdFit.hpp
 * and the full-bootstrap replicate loop of PSTFullBootstrap.hpp with
 * numpy <-> C++ buffer conversions and publishes them as the `_pst`
 * extension module installed into the `probabilistic_simulation_technique`
 * Python package.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <thread>
#include <vector>

#include "PSTBootstrap.hpp"
#include "PSTGpdFit.hpp"
#include "PSTFullBootstrap.hpp"

namespace py = pybind11;

/**
 * Python-callable wrapper around pst::bootstrap.
 *
 * Parameters
 * ----------
 * pot      : (n_pot,) float64 POT values sorted in descending order.
 * n_sims   : number of bootstrap realizations to produce.
 * kind     : 0 = Gaussian (rejection-truncated), 1 = Uniform.
 * trunc_lo : truncation lower bound (must be < trunc_hi).
 * trunc_hi : truncation upper bound.
 * seed     : 64-bit RNG seed.
 *
 * Returns
 * -------
 * boot_matrix : (n_pot, n_sims) float64 ndarray. Column j is the j-th
 *               bootstrap realization, descending-sorted within the column.
 */
py::array_t<double> bootstrap_truncated(
    py::array_t<double, py::array::c_style | py::array::forcecast> pot,
    std::size_t   n_sims,
    int           kind,
    double        trunc_lo,
    double        trunc_hi,
    std::uint64_t seed)
{
    py::buffer_info buf = pot.request();
    if (buf.ndim != 1)
        throw std::runtime_error("pot must be a 1-D array");

    const auto n_pot = static_cast<std::size_t>(buf.shape[0]);
    const double* pot_ptr = static_cast<const double*>(buf.ptr);

    pst::NoiseKind nk;
    switch (kind) {
        case 0:  nk = pst::NoiseKind::Gaussian; break;
        case 1:  nk = pst::NoiseKind::Uniform;  break;
        default: throw std::runtime_error("kind must be 0 (gaussian) or 1 (uniform)");
    }

    auto flat = std::make_unique<std::vector<double>>();
    {
        py::gil_scoped_release release;
        *flat = pst::bootstrap(pot_ptr, n_pot, n_sims, nk, trunc_lo, trunc_hi, seed);
    }
    // Keep the matrix alive through NumPy views without copying it.
    double* data = flat->data();
    py::capsule owner(flat.get(), [](void* ptr) {
        delete static_cast<std::vector<double>*>(ptr);
    });
    flat.release();
    return py::array_t<double>({static_cast<py::ssize_t>(n_pot),
                                static_cast<py::ssize_t>(n_sims)}, data, owner);
}

//  GPD maximum-likelihood fit
using DArr = py::array_t<double, py::array::c_style | py::array::forcecast>;

/** Fit status codes returned by the batched entries. */
constexpr std::uint8_t kFitOk     = 0;   // fit returned
constexpr std::uint8_t kFitFailed = 1;   // the Python fit would raise

/** Run body(j) for j in [0, n) on n_threads threads (1 = calling thread). */
template <class Body>
void run_columns(std::size_t n, int n_threads, Body&& body) {
    pst::gpd::crt();                     // resolve the runtime before threads
    pst::gpd::negative_offsets();
    if (n_threads <= 1 || n < 2) {
        for (std::size_t j = 0; j < n; ++j) body(j);
        return;
    }
    const std::size_t nt = std::min<std::size_t>(static_cast<std::size_t>(n_threads), n);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    // Join started workers even if the OS refuses another thread.
    std::vector<std::exception_ptr> errors(nt);
    try {
        for (std::size_t w = 0; w < nt; ++w)
            pool.emplace_back([&, w] {
                try {
                    for (std::size_t j = w; j < n; j += nt) body(j);
                } catch (...) {
                    errors[w] = std::current_exception();
                }
            });
    } catch (...) {
        for (auto& th : pool) th.join();
        throw;
    }
    for (auto& th : pool) th.join();
    for (const auto& error : errors)
        if (error) std::rethrow_exception(error);
}

py::tuple gpd_profile_fit(DArr excess, double n0) {
    py::buffer_info b = excess.request();
    const auto n = static_cast<std::size_t>(b.size);
    pst::gpd::Fit f;
    {
        py::gil_scoped_release nogil;
        f = pst::gpd::profile_fit(static_cast<const double*>(b.ptr), n, n0);
    }
    return py::make_tuple(f.xi, f.sigma);
}

double gpd_scale_at_fixed_shape(DArr excess, double xi) {
    py::buffer_info b = excess.request();
    py::gil_scoped_release nogil;
    return pst::gpd::scale_at_fixed_shape(static_cast<const double*>(b.ptr),
                                          static_cast<std::size_t>(b.size), xi);
}

py::tuple gpd_fit_mle_clipped(DArr data, double floc, double clip_low,
                              double clip_high) {
    py::buffer_info b = data.request();
    pst::gpd::Fit f;
    {
        py::gil_scoped_release nogil;
        f = pst::gpd::fit_mle_clipped(static_cast<const double*>(b.ptr),
                                      static_cast<std::size_t>(b.size), floc,
                                      clip_low, clip_high);
    }
    return py::make_tuple(f.xi, f.sigma);
}

/** Fit every column of a (n_rows, n_cols) matrix at one location. */
py::tuple gpd_fit_mle_clipped_columns(DArr matrix, double floc, double clip_low,
                                      double clip_high, int n_threads) {
    py::buffer_info b = matrix.request();
    if (b.ndim != 2) throw std::runtime_error("matrix must be 2-D");
    const auto nr = static_cast<std::size_t>(b.shape[0]);
    const auto nc = static_cast<std::size_t>(b.shape[1]);
    const double* M = static_cast<const double*>(b.ptr);
    py::array_t<double> shape(static_cast<py::ssize_t>(nc));
    py::array_t<double> scale(static_cast<py::ssize_t>(nc));
    py::array_t<std::uint8_t> status(static_cast<py::ssize_t>(nc));
    double* ps = shape.mutable_data();
    double* pc = scale.mutable_data();
    std::uint8_t* pf = status.mutable_data();
    {
        py::gil_scoped_release nogil;
        run_columns(nc, n_threads, [&](std::size_t j) {
            std::vector<double> col(nr);
            for (std::size_t i = 0; i < nr; ++i) col[i] = M[i * nc + j];
            try {
                pst::gpd::Fit f = pst::gpd::fit_mle_clipped(col.data(), nr, floc,
                                                            clip_low, clip_high);
                ps[j] = f.xi; pc[j] = f.sigma; pf[j] = kFitOk;
            } catch (...) {
                ps[j] = pst::gpd::kNaN; pc[j] = pst::gpd::kNaN; pf[j] = kFitFailed;
            }
        });
    }
    return py::make_tuple(shape, scale, status);
}

/** Fit values[values > th] at location th, for every th in thresholds. */
py::tuple gpd_fit_mle_clipped_thresholds(DArr values, DArr thresholds,
                                         double clip_low, double clip_high,
                                         int n_threads) {
    py::buffer_info bv = values.request();
    py::buffer_info bt = thresholds.request();
    const auto nv = static_cast<std::size_t>(bv.size);
    const auto nt = static_cast<std::size_t>(bt.size);
    const double* v = static_cast<const double*>(bv.ptr);
    const double* th = static_cast<const double*>(bt.ptr);
    py::array_t<double> shape(static_cast<py::ssize_t>(nt));
    py::array_t<double> scale(static_cast<py::ssize_t>(nt));
    py::array_t<std::uint8_t> status(static_cast<py::ssize_t>(nt));
    double* ps = shape.mutable_data();
    double* pc = scale.mutable_data();
    std::uint8_t* pf = status.mutable_data();
    {
        py::gil_scoped_release nogil;
        run_columns(nt, n_threads, [&](std::size_t j) {
            std::vector<double> sub;
            sub.reserve(nv);
            for (std::size_t i = 0; i < nv; ++i)
                if (v[i] > th[j]) sub.push_back(v[i]);
            try {
                pst::gpd::Fit f = pst::gpd::fit_mle_clipped(sub.data(), sub.size(),
                                                            th[j], clip_low, clip_high);
                ps[j] = f.xi; pc[j] = f.sigma; pf[j] = kFitOk;
            } catch (...) {
                ps[j] = pst::gpd::kNaN; pc[j] = pst::gpd::kNaN; pf[j] = kFitFailed;
            }
        });
    }
    return py::make_tuple(shape, scale, status);
}

//  Full bootstrap: QDO, fit, assembly and interpolation per replicate
/**
 * Run the full-bootstrap replicate loop over every column of ``matrix``.
 *
 * matrix   : (n_pot, n_rep) float64, column j one resample of all peaks,
 *            sorted descending (the smoothed-bootstrap kernel's output)
 * aer      : (n_pot,) Weibull AERs of the ranks, ascending
 * log_aer  : (n_pot,) numpy.log10(aer)
 * aer_plot : (n_plot,) dense AER grid, ascending; log_plot its log10
 * log_eval : (n_eval,) log10 of the AERs the replicate curves are read at
 * the remaining scalars are pst::full::Settings (gate NaN = no gate)
 *
 * Returns (curves (n_rep, n_eval), mu, n_exc, xi, sigma, status), status as
 * documented in PSTFullBootstrap.hpp.
 */
py::tuple full_bootstrap_replicates(
    DArr matrix, DArr aer, DArr log_aer, DArr aer_plot, DArr log_plot,
    DArr log_eval, double record_length, double min_percentile,
    double max_percentile, int n_candidates, int min_exceedances,
    double clip_low, double clip_high, int selection, int tiebreak,
    int stability_window, double stab_tol, double tol, int fit_method,
    int wmse_weight, double gate, int n_threads, double endpoint_fraction)
{
    if (!(endpoint_fraction >= 0 && endpoint_fraction <= 1))
        throw py::value_error("endpoint_fraction must be in [0, 1]");
    py::buffer_info bm = matrix.request();
    if (bm.ndim != 2) throw std::runtime_error("matrix must be 2-D");
    const auto n  = static_cast<std::size_t>(bm.shape[0]);
    const auto nr = static_cast<std::size_t>(bm.shape[1]);
    if (n < 2) throw std::runtime_error("need at least 2 peaks per replicate");
    if (static_cast<std::size_t>(aer.size()) != n ||
        static_cast<std::size_t>(log_aer.size()) != n)
        throw std::runtime_error("aer and log_aer must have n_pot entries");
    if (aer_plot.size() != log_plot.size())
        throw std::runtime_error("aer_plot and log_plot must match");
    if (!(0 <= min_percentile && min_percentile < max_percentile && max_percentile <= 100))
        throw std::invalid_argument("expected 0 <= min_percentile < max_percentile <= 100");
    if (n_candidates < 2) throw std::runtime_error("n_candidates must be > 1");
    if (!(record_length > 0.0)) throw std::runtime_error("record_length must be > 0");
    if (selection < 0 || selection > 1)
        throw std::runtime_error("selection must be 0 (wmse) or 1 (stability)");
    if (fit_method < 0 || fit_method > 2)
        throw std::runtime_error("fit_method must be 0 (mle), 1 (mom) or 2 (lmom)");

    const pst::full::Settings S{record_length, min_percentile, max_percentile,
                                n_candidates, min_exceedances, clip_low,
                                clip_high, selection, tiebreak,
                                stability_window, stab_tol, tol, fit_method,
                                wmse_weight, gate, endpoint_fraction};
    const double* M  = static_cast<const double*>(bm.ptr);
    const double* pa = aer.data();
    const double* pla = log_aer.data();
    const double* pp = aer_plot.data();
    const double* plp = log_plot.data();
    const double* pe = log_eval.data();
    const auto n_plot = static_cast<std::size_t>(aer_plot.size());
    const auto n_eval = static_cast<std::size_t>(log_eval.size());

    py::array_t<double> curves({static_cast<py::ssize_t>(nr),
                                static_cast<py::ssize_t>(n_eval)});
    py::array_t<double> mu(static_cast<py::ssize_t>(nr));
    py::array_t<std::int64_t> n_exc(static_cast<py::ssize_t>(nr));
    py::array_t<double> xi(static_cast<py::ssize_t>(nr));
    py::array_t<double> sigma(static_cast<py::ssize_t>(nr));
    py::array_t<std::uint8_t> status(static_cast<py::ssize_t>(nr));
    double* pc = curves.mutable_data();
    double* pmu = mu.mutable_data();
    std::int64_t* pk = n_exc.mutable_data();
    double* pxi = xi.mutable_data();
    double* psg = sigma.mutable_data();
    std::uint8_t* pst_ = status.mutable_data();
    {
        py::gil_scoped_release nogil;
        run_columns(nr, n_threads, [&](std::size_t j) {
            thread_local pst::full::Scratch W;
            thread_local std::vector<double> col;
            col.resize(n);
            for (std::size_t i = 0; i < n; ++i) col[i] = M[i * nr + j];
            pst::full::ReplicateOut r = pst::full::run_replicate(
                col.data(), n, pa, pla, pp, plp, n_plot, pe, n_eval, S, W,
                pc + j * n_eval);
            pmu[j] = r.mu; pk[j] = r.n_exc; pxi[j] = r.xi; psg[j] = r.sigma;
            pst_[j] = r.status;
        });
    }
    return py::make_tuple(curves, mu, n_exc, xi, sigma, status);
}

/**
 * Full-bootstrap replicate loop over replicates of DIFFERENT sizes.
 *
 * The whole-year resampling design draws calendar years with replacement, so
 * each replicate has its own peak count, Weibull AERs and record length.
 * Replicate j is ``values[offsets[j]:offsets[j+1]]`` (descending), with its
 * AERs and their log10 at the same positions of ``aer`` and ``log_aer``
 * (computed by the caller with NumPy, so they are the reference's bits) and
 * its record length ``record_lengths[j]``. Everything else is the fixed-count
 * loop: the same ``run_replicate``, the same settings.
 */
py::tuple full_bootstrap_replicates_ragged(
    DArr values, DArr aer, DArr log_aer,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> offsets,
    DArr record_lengths, DArr aer_plot, DArr log_plot, DArr log_eval,
    double min_percentile, double max_percentile, int n_candidates,
    int min_exceedances, double clip_low, double clip_high, int selection,
    int tiebreak, int stability_window, double stab_tol, double tol,
    int fit_method, int wmse_weight, double gate, int n_threads, double endpoint_fraction)
{
    if (!(endpoint_fraction >= 0 && endpoint_fraction <= 1))
        throw py::value_error("endpoint_fraction must be in [0, 1]");
    const auto n_all = static_cast<std::size_t>(values.size());
    if (static_cast<std::size_t>(aer.size()) != n_all ||
        static_cast<std::size_t>(log_aer.size()) != n_all)
        throw std::runtime_error("values, aer and log_aer must have the same size");
    if (offsets.size() < 1) throw std::runtime_error("offsets must not be empty");
    const auto nr = static_cast<std::size_t>(offsets.size() - 1);
    if (static_cast<std::size_t>(record_lengths.size()) != nr)
        throw std::runtime_error("record_lengths must have one entry per replicate");
    const std::int64_t* po = offsets.data();
    if (po[0] != 0 || static_cast<std::size_t>(po[nr]) != n_all)
        throw std::runtime_error("offsets must start at 0 and end at values.size");
    for (std::size_t j = 0; j < nr; ++j)
        if (po[j + 1] < po[j]) throw std::runtime_error("offsets must not decrease");
    if (aer_plot.size() != log_plot.size())
        throw std::runtime_error("aer_plot and log_plot must match");
    if (!(0 <= min_percentile && min_percentile < max_percentile && max_percentile <= 100))
        throw std::invalid_argument("expected 0 <= min_percentile < max_percentile <= 100");
    if (n_candidates < 2) throw std::runtime_error("n_candidates must be > 1");
    if (selection < 0 || selection > 1)
        throw std::runtime_error("selection must be 0 (wmse) or 1 (stability)");
    if (fit_method < 0 || fit_method > 2)
        throw std::runtime_error("fit_method must be 0 (mle), 1 (mom) or 2 (lmom)");
    const double* prl = record_lengths.data();
    for (std::size_t j = 0; j < nr; ++j)
        if (!(prl[j] > 0.0) && po[j + 1] > po[j])
            throw std::runtime_error("a replicate with peaks needs a record length > 0");

    const pst::full::Settings S0{1.0, min_percentile, max_percentile,
                                 n_candidates, min_exceedances, clip_low,
                                 clip_high, selection, tiebreak,
                                 stability_window, stab_tol, tol, fit_method,
                                 wmse_weight, gate, endpoint_fraction};
    const double* pv = values.data();
    const double* pa = aer.data();
    const double* pla = log_aer.data();
    const double* pp = aer_plot.data();
    const double* plp = log_plot.data();
    const double* pe = log_eval.data();
    const auto n_plot = static_cast<std::size_t>(aer_plot.size());
    const auto n_eval = static_cast<std::size_t>(log_eval.size());

    py::array_t<double> curves({static_cast<py::ssize_t>(nr),
                                static_cast<py::ssize_t>(n_eval)});
    py::array_t<double> mu(static_cast<py::ssize_t>(nr));
    py::array_t<std::int64_t> n_exc(static_cast<py::ssize_t>(nr));
    py::array_t<double> xi(static_cast<py::ssize_t>(nr));
    py::array_t<double> sigma(static_cast<py::ssize_t>(nr));
    py::array_t<std::uint8_t> status(static_cast<py::ssize_t>(nr));
    double* pc = curves.mutable_data();
    double* pmu = mu.mutable_data();
    std::int64_t* pk = n_exc.mutable_data();
    double* pxi = xi.mutable_data();
    double* psg = sigma.mutable_data();
    std::uint8_t* pst_ = status.mutable_data();
    {
        py::gil_scoped_release nogil;
        run_columns(nr, n_threads, [&](std::size_t j) {
            thread_local pst::full::Scratch W;
            const auto a = static_cast<std::size_t>(po[j]);
            const auto n = static_cast<std::size_t>(po[j + 1] - po[j]);
            pst::full::Settings S = S0;
            S.record_length = prl[j];
            pst::full::ReplicateOut r = pst::full::run_replicate(
                pv + a, n, pa + a, pla + a, pp, plp, n_plot, pe, n_eval, S, W,
                pc + j * n_eval);
            pmu[j] = r.mu; pk[j] = r.n_exc; pxi[j] = r.xi; psg[j] = r.sigma;
            pst_[j] = r.status;
        });
    }
    return py::make_tuple(curves, mu, n_exc, xi, sigma, status);
}

py::array_t<double> gpd_geomspace(double start, double stop, std::size_t num) {
    std::vector<double> g = pst::gpd::geomspace(start, stop, num);
    py::array_t<double> out(static_cast<py::ssize_t>(num));
    std::copy(g.begin(), g.end(), out.mutable_data());
    return out;
}

PYBIND11_MODULE(_pst, m) {
    m.attr("supports_endpoint_fit") = true;
    m.doc() = "C++ accelerated kernels of the Probabilistic Simulation Technique "
              "(PST): smoothed bootstrap, GPD fit, full-bootstrap replicate loop.";

    py::enum_<pst::NoiseKind>(m, "NoiseKind")
        .value("Gaussian", pst::NoiseKind::Gaussian)
        .value("Uniform",  pst::NoiseKind::Uniform);

    m.def("bootstrap_truncated", &bootstrap_truncated,
          py::arg("pot"),
          py::arg("n_sims"),
          py::arg("kind"),
          py::arg("trunc_lo"),
          py::arg("trunc_hi"),
          py::arg("seed"),
          "Generate a truncated-noise bootstrap matrix of POT perturbations.\n\n"
          "Parameters\n"
          "----------\n"
          "pot      : (n_pot,) float64, descending-sorted POT values\n"
          "n_sims   : number of bootstrap realizations\n"
          "kind     : 0 = Gaussian (rejection-truncated), 1 = Uniform\n"
          "trunc_lo : truncation lower bound (must be < trunc_hi)\n"
          "trunc_hi : truncation upper bound\n"
          "seed     : 64-bit RNG seed (deterministic given the same platform)\n\n"
          "Returns\n"
          "-------\n"
          "boot_matrix : (n_pot, n_sims) float64 ndarray; column j is one\n"
          "              realization, sorted in descending order.");

    m.def("gpd_profile_fit", &gpd_profile_fit, py::arg("excess"), py::arg("n0") = 0.0,
          "gpd_profile.profile_fit: (xi, sigma) for excesses over a fixed location.");
    m.def("gpd_scale_at_fixed_shape", &gpd_scale_at_fixed_shape,
          py::arg("excess"), py::arg("xi"),
          "gpd_profile.scale_at_fixed_shape: MLE of sigma at a fixed shape.");
    m.def("gpd_fit_mle_clipped", &gpd_fit_mle_clipped, py::arg("data"),
          py::arg("floc"), py::arg("clip_low"), py::arg("clip_high"),
          "gpd_fit.fit_gpd_clipped(method='mle'): (shape, scale).");
    m.def("gpd_fit_mle_clipped_columns", &gpd_fit_mle_clipped_columns,
          py::arg("matrix"), py::arg("floc"), py::arg("clip_low"),
          py::arg("clip_high"), py::arg("n_threads") = 1,
          "fit_gpd_clipped(method='mle') on every column of a 2-D matrix.\n"
          "Returns (shape, scale, status); status 0 = fitted, 1 = the Python\n"
          "fit would raise (shape and scale NaN).");
    m.def("gpd_fit_mle_clipped_thresholds", &gpd_fit_mle_clipped_thresholds,
          py::arg("values"), py::arg("thresholds"), py::arg("clip_low"),
          py::arg("clip_high"), py::arg("n_threads") = 1,
          "fit_gpd_clipped(values[values > th], th, method='mle') per threshold.\n"
          "Returns (shape, scale, status) as gpd_fit_mle_clipped_columns.");
    m.def("gpd_geomspace", &gpd_geomspace, py::arg("start"), py::arg("stop"),
          py::arg("num"), "numpy.geomspace as reproduced by the kernel (tests).");
    m.def("full_bootstrap_replicates", &full_bootstrap_replicates,
          py::arg("matrix"), py::arg("aer"), py::arg("log_aer"),
          py::arg("aer_plot"), py::arg("log_plot"), py::arg("log_eval"),
          py::arg("record_length"), py::arg("min_percentile"),
          py::arg("max_percentile"), py::arg("n_candidates"),
          py::arg("min_exceedances"), py::arg("clip_low"), py::arg("clip_high"),
          py::arg("selection"), py::arg("tiebreak"), py::arg("stability_window"),
          py::arg("stab_tol"), py::arg("tol"), py::arg("fit_method"),
          py::arg("wmse_weight"), py::arg("gate"), py::arg("n_threads") = 1,
          py::arg("endpoint_fraction") = 0.40,
          "Full-bootstrap replicate loop (QDO, GPD fit, curve assembly and "
          "log-AER interpolation) over every column of a (n_pot, n_rep) "
          "matrix of descending resamples. Returns (curves, mu, n_exc, xi, "
          "sigma, status); status 0 ok, 1 no admissible location, 2 fit "
          "failed, 3 non-finite curve.");
    m.def("full_bootstrap_replicates_ragged", &full_bootstrap_replicates_ragged,
          py::arg("values"), py::arg("aer"), py::arg("log_aer"),
          py::arg("offsets"), py::arg("record_lengths"), py::arg("aer_plot"),
          py::arg("log_plot"), py::arg("log_eval"), py::arg("min_percentile"),
          py::arg("max_percentile"), py::arg("n_candidates"),
          py::arg("min_exceedances"), py::arg("clip_low"), py::arg("clip_high"),
          py::arg("selection"), py::arg("tiebreak"), py::arg("stability_window"),
          py::arg("stab_tol"), py::arg("tol"), py::arg("fit_method"),
          py::arg("wmse_weight"), py::arg("gate"), py::arg("n_threads") = 1,
          py::arg("endpoint_fraction") = 0.40,
          "Full-bootstrap replicate loop over replicates of different sizes "
          "(whole-year design): replicate j is values[offsets[j]:offsets[j+1]] "
          "(descending) with its own AERs and record length. Returns (curves, "
          "mu, n_exc, xi, sigma, status) as full_bootstrap_replicates.");
    m.def("gpd_math_backend", &pst::gpd::math_backend,
          "Runtime the kernel's elementary functions resolve to.");
}
