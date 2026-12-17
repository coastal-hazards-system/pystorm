#pragma once
/**
 * @file        PSTFullBootstrap.hpp
 * @brief       Full (record) bootstrap loop of the Probabilistic Simulation Technique.
 *
 * @author      Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
 *
 * Header-only C++ port of one replicate of PST's full bootstrap, batched over
 * replicates. A replicate is one resample of ALL the peaks (produced upstream
 * by the smoothed-bootstrap kernel, ``PSTBootstrap.hpp``), and for it this
 * file:
 *
 *   1. re-runs the QDO location search (``sampling/gpd_threshold.py``,
 *      ``select_gpd_threshold_qdo``) with the production settings: the
 *      percentile band, the candidate grid, the exceedance floor, the GPD fit
 *      at every candidate, the WMSE score, the robust xi-dispersion, the
 *      stability gate, and the "wmse" or "stability" selector with its
 *      tie-break;
 *   2. takes the GPD fitted above the selected location (the same fit the
 *      Python code makes with ``fit_gpd_initial``);
 *   3. assembles the replicate's hazard curve exactly as the published curve
 *      is assembled (``hazard/curve.py``): the GPD on the dense AER grid below
 *      the replicate's rate at mu, spliced onto the replicate's empirical
 *      bulk at its Weibull AERs;
 *   4. interpolates that curve in log10(AER) at the requested evaluation
 *      points, with ``numpy.interp``'s arithmetic.
 *
 * The Python reference of the same loop is
 * ``sampling/full_bootstrap.py::replicates_python``, which calls the
 * production functions themselves; the module tests hold this port to it.
 *
 * Public API
 * ----------
 *   pst::full::Settings                      the production QDO and fit knobs
 *   pst::full::run_replicate(col, n, ...)    one replicate -> status, mu, fit,
 *                                            curve values at the eval points
 *
 * The same function serves both resampling designs. Under "fixed_count"
 * every replicate has the record's n_pot peaks and record length; under
 * "whole_year" (calendar years resampled with replacement) each replicate
 * brings its own peak count, Weibull AERs and record length, and the binding
 * passes them per replicate (``full_bootstrap_replicates_ragged``).
 *
 * Status codes (per replicate)
 * ----------------------------
 *   0  ok
 *   1  QDO found no admissible location (the Python search raises)
 *   2  fewer than two peaks above the location, or the GPD fit failed
 *   3  the assembled curve is not finite
 *
 * Arithmetic
 * ----------
 * Sums use NumPy's pairwise order (``pst::gpd::np_sum``), the candidate grid
 * is ``numpy.linspace`` (``pst::gpd::linspace``), percentiles follow
 * ``numpy.percentile``'s linear method statement for statement, and the
 * elementary functions resolve to the runtime NumPy and SciPy use
 * (``pst::gpd::crt``, plus ``expm1`` here). The GPD quantile is SciPy's
 * ``genpareto.ppf``: ``-boxcox1p(-q, -xi) * sigma + mu``.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "PSTGpdFit.hpp"

namespace pst {
namespace full {

using gpd::kInf;
using gpd::kNaN;

//  Settings and status
enum Selection : int { kSelWmse = 0, kSelStability = 1 };
enum Tiebreak  : int { kTieStability = 0, kTieLowestMu = 1 };
enum FitMethod : int { kFitMle = 0, kFitMom = 1, kFitLmom = 2 };
enum Weight    : int { kWeightInvAer = 0, kWeightLogInvAer = 1 };

constexpr std::uint8_t kStatusOk          = 0;
constexpr std::uint8_t kStatusNoLocation  = 1;
constexpr std::uint8_t kStatusFitFailed   = 2;
constexpr std::uint8_t kStatusNonFinite   = 3;

/** The production QDO and fit settings, as ``select_gpd_threshold_qdo``
 *  receives them. ``gate`` is NaN when no stability gate is set. */
struct Settings {
    double record_length;
    double min_percentile;
    double max_percentile;
    int    n_candidates;
    int    min_exceedances;
    double clip_low;
    double clip_high;
    int    selection;
    int    tiebreak;
    int    stability_window;
    double stab_tol;
    double tol;
    int    fit_method;
    int    wmse_weight;
    double gate;
    double endpoint_fraction;
};

//  Elementary functions
/** expm1 from the runtime NumPy and SciPy use (ucrtbase on Windows). */
inline double crt_expm1(double x) {
    using Fn1 = double (*)(double);
    static const Fn1 f = [] {
        Fn1 r = nullptr;
#ifdef _WIN32
        HMODULE h = GetModuleHandleW(L"ucrtbase.dll");
        if (!h) h = LoadLibraryW(L"ucrtbase.dll");
        if (h) r = reinterpret_cast<Fn1>(
                   reinterpret_cast<void*>(GetProcAddress(h, "expm1")));
#endif
        return r;
    }();
    return f ? f(x) : std::expm1(x);
}

/** scipy.special.boxcox1p(x, lmbda). */
inline double boxcox1p(double x, double lmbda) {
    const double lgx = gpd::crt().log1p(x);
    if (std::fabs(lmbda) < 1e-19 ||
        (std::fabs(lgx) < 1e-289 && std::fabs(lmbda) < 1e273))
        return lgx;
    return crt_expm1(lmbda * lgx) / lmbda;
}

/** scipy.stats.genpareto.ppf(q, c, loc, scale) for 0 < q < 1, scale > 0. */
inline double gpd_ppf(double q, double c, double loc, double scale) {
    return (-boxcox1p(-q, -c)) * scale + loc;
}

/** Python's builtin min(a, b) and max(a, b) for floats. */
inline double py_min(double a, double b) { return (b < a) ? b : a; }
inline double py_max(double a, double b) { return (b > a) ? b : a; }

//  NumPy reductions on small arrays
/** numpy.percentile(v, p) (linear method) of an ASCENDING-sorted array. */
inline double percentile_sorted(const double* s, std::size_t n, double p) {
    const double q = p / 100.0;
    const double virt = static_cast<double>(n - 1) * q;
    std::ptrdiff_t prev, next;
    double prev_f;
    if (virt >= static_cast<double>(n - 1)) {
        // numpy points both indexes at the last element (index -1) and
        // computes gamma against that -1.
        prev = next = static_cast<std::ptrdiff_t>(n - 1);
        prev_f = -1.0;
    } else if (virt < 0.0) {
        prev = next = 0;
        prev_f = 0.0;
    } else {
        prev_f = std::floor(virt);
        prev = static_cast<std::ptrdiff_t>(prev_f);
        next = prev + 1;
    }
    const double gamma = virt - prev_f;
    const double a = s[prev], b = s[next];
    const double diff = b - a;
    double r = a + diff * gamma;
    if (gamma >= 0.5) r = b - diff * (1.0 - gamma);
    return r;
}

/** numpy.median of a small array of finite values (sorted in place). */
inline double median_inplace(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    const double s = (-0.0 + v[n / 2 - 1]) + v[n / 2];
    return s / 2.0;
}

/** gpd_threshold._robust_upper_wmse: the highest value <= Q3 + 1.5 IQR. */
inline double robust_upper(const std::vector<double>& finite) {
    std::vector<double> s(finite);
    std::sort(s.begin(), s.end());
    const double q1 = percentile_sorted(s.data(), s.size(), 25.0);
    const double q3 = percentile_sorted(s.data(), s.size(), 75.0);
    const double fence = q3 + 1.5 * (q3 - q1);
    bool any = false;
    double best = -kInf;
    for (double x : finite)
        if (x <= fence) { if (!any || x > best) best = x; any = true; }
    if (any) return best;
    double mx = finite[0];
    for (double x : finite) if (x > mx) mx = x;
    return mx;
}

//  GPD fits at a fixed location (gpd_fit.fit_gpd_clipped)
struct FitResult {
    bool   ok;
    double xi;
    double sigma;
};

/** Excesses above floc kept by gpd_fit._clean_excess (finite and > 0). */
inline std::size_t clean_excess(const double* x, std::size_t k, double floc,
                                std::vector<double>& y) {
    y.resize(k);
    std::size_t m = 0;
    for (std::size_t j = 0; j < k; ++j) {
        const double d = x[j] - floc;
        if (std::isfinite(d) && d > 0.0) y[m++] = d;
    }
    return m;
}

inline FitResult fit_mom(const double* x, std::size_t k, double floc,
                         double lo, double hi, std::vector<double>& y,
                         std::vector<double>& t) {
    const std::size_t m = clean_excess(x, k, floc, y);
    if (m < 2) return {false, kNaN, kNaN};
    const double dm = static_cast<double>(m);
    const double mean = gpd::np_sum(y.data(), m) / dm;
    // numpy.var(ddof=1): the mean is recomputed inside, identically.
    t.resize(m);
    for (std::size_t j = 0; j < m; ++j) {
        const double d = y[j] - mean;
        t[j] = d * d;
    }
    const double v = gpd::np_sum(t.data(), m) / static_cast<double>(m - 1);
    if (!(v > 0.0 && mean > 0.0)) return {false, kNaN, kNaN};
    double c = 0.5 * (1.0 - mean * mean / v);
    c = py_max(py_min(c, hi), lo);
    const double scale = mean * (1.0 - c);
    return {true, c, py_max(scale, 1e-12)};
}

inline FitResult fit_lmom(const double* x, std::size_t k, double floc,
                          double lo, double hi, std::vector<double>& y,
                          std::vector<double>& t) {
    const std::size_t m = clean_excess(x, k, floc, y);
    if (m < 2) return {false, kNaN, kNaN};
    std::sort(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(m));
    const double dm = static_cast<double>(m);
    const double b0 = gpd::np_sum(y.data(), m) / dm;
    t.resize(m);
    const double denom = dm - 1.0;
    for (std::size_t j = 0; j < m; ++j)
        t[j] = ((static_cast<double>(j + 1) - 1.0) / denom) * y[j];
    const double b1 = gpd::np_sum(t.data(), m) / dm;
    const double l1 = b0;
    const double l2 = 2.0 * b1 - b0;
    if (!(l1 > 0.0 && l2 > 0.0)) return {false, kNaN, kNaN};
    const double tau = l2 / l1;
    double c = 2.0 - 1.0 / tau;
    c = py_max(py_min(c, hi), lo);
    const double scale = l1 * (1.0 - c);
    if (!(scale > 0.0)) return {false, kNaN, kNaN};
    return {true, c, py_max(scale, 1e-12)};
}

inline FitResult fit_at(const double* x, std::size_t k, double floc,
                        const Settings& S, std::vector<double>& y,
                        std::vector<double>& t) {
    switch (S.fit_method) {
        case kFitMom:  return fit_mom(x, k, floc, S.clip_low, S.clip_high, y, t);
        case kFitLmom: return fit_lmom(x, k, floc, S.clip_low, S.clip_high, y, t);
        default: {
            try {
                gpd::Fit f = gpd::fit_mle_clipped(x, k, floc, S.clip_low,
                                                  S.clip_high);
                return {true, f.xi, f.sigma};
            } catch (...) {
                return {false, kNaN, kNaN};
            }
        }
    }
}

//  QDO location search (select_gpd_threshold_qdo, "wmse" and "stability")
struct QdoPick {
    bool   ok;
    std::size_t idx;
    double mu;
    std::size_t n_exc;
    double xi;
    double sigma;
};

/** Scratch reused across replicates on one thread. */
struct Scratch {
    std::vector<double> asc, y, t, w, se, cand, wmse, shape, scale, disp, seg;
    std::vector<std::size_t> n_exc;
    std::vector<char> in_band;
    std::vector<double> xp, fp;
};

/** QDO on one descending-sorted sample ``v`` of length n. */
inline QdoPick qdo_select(const double* v, std::size_t n, const double* aer,
                          const Settings& S, Scratch& W) {
    QdoPick fail{false, 0, kNaN, 0, kNaN, kNaN};
    const double resp_min = v[n - 1];
    const double resp_max = v[0];
    if (!((resp_max - resp_min) > 0.0)) return fail;

    W.asc.assign(v, v + n);
    std::reverse(W.asc.begin(), W.asc.end());           // ascending
    const double band_lo = percentile_sorted(W.asc.data(), n, S.min_percentile);
    const double band_hi = percentile_sorted(W.asc.data(), n, S.max_percentile);

    const std::size_t nc = static_cast<std::size_t>(S.n_candidates);
    W.cand = gpd::linspace(resp_min, band_hi, nc);
    W.wmse.assign(nc, kNaN);
    W.shape.assign(nc, kNaN);
    W.scale.assign(nc, kNaN);
    W.n_exc.assign(nc, 0);

    const gpd::CrtMath& M = gpd::crt();
    std::size_t k = n;                 // exceedance count, shrinks as th grows
    // Candidates ascend, so the count above each is non-increasing; walk the
    // prefix boundary down instead of rescanning the sample.
    std::size_t kk = 0;
    for (std::size_t i = 0; i < nc; ++i) {
        const double th = W.cand[i];
        // count of v > th (v descending): first index with v <= th.
        if (i == 0) {
            kk = 0;
            while (kk < n && v[kk] > th) ++kk;
        } else {
            while (kk > 0 && !(v[kk - 1] > th)) --kk;
        }
        k = kk;
        W.n_exc[i] = k;
        // fitted only with at least two distinct exceedances
        if (!(k >= 2 && v[0] != v[k - 1])) continue;
        FitResult f = fit_at(v, k, th, S, W.y, W.t);
        if (!f.ok) continue;                             // WMSE stays NaN
        W.shape[i] = f.xi;
        W.scale[i] = f.sigma;
        const double lam = static_cast<double>(k) / S.record_length;
        W.w.clear();
        W.se.clear();
        for (std::size_t j = 0; j < k; ++j) {
            if (!(aer[j] < 1.0)) continue;
            double prob = 1.0 - aer[j] / lam;
            prob = (prob > 1e-12) ? prob : 1e-12;              // np.clip
            prob = (prob < 1.0 - 1e-12) ? prob : 1.0 - 1e-12;
            const double pred = gpd_ppf(prob, f.xi, th, f.sigma);
            if (!std::isfinite(pred)) continue;
            double wt;
            if (S.wmse_weight == kWeightLogInvAer) {
                const double lw = M.log(1.0 / aer[j]);
                wt = std::isfinite(lw) ? ((lw > 0.0) ? lw : 0.0) : 0.0;
            } else {
                wt = 1.0 / aer[j];
            }
            const double e = v[j] - pred;
            W.w.push_back(wt);
            W.se.push_back(e * e);
        }
        if (W.w.empty()) continue;
        const double w_sum = gpd::np_sum(W.w.data(), W.w.size());
        bool finite_w = true;
        for (double x : W.w) if (!std::isfinite(x)) { finite_w = false; break; }
        if (!(w_sum > 0.0) || !finite_w) continue;
        for (std::size_t j = 0; j < W.w.size(); ++j) W.se[j] = W.w[j] * W.se[j];
        W.wmse[i] = gpd::np_sum(W.se.data(), W.se.size()) / w_sum;
    }

    // Robust local xi-dispersion (scaled MAD over the neighbor window).
    W.disp.assign(nc, kInf);
    const std::ptrdiff_t win = std::max(S.stability_window, 1);
    for (std::size_t i = 0; i < nc; ++i) {
        const std::ptrdiff_t a = std::max<std::ptrdiff_t>(0, static_cast<std::ptrdiff_t>(i) - win);
        const std::ptrdiff_t b = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(nc),
                                                          static_cast<std::ptrdiff_t>(i) + win + 1);
        W.seg.clear();
        for (std::ptrdiff_t j = a; j < b; ++j)
            if (std::isfinite(W.shape[j])) W.seg.push_back(W.shape[j]);
        if (W.seg.size() >= 3) {
            std::vector<double> s(W.seg);
            const double med = median_inplace(s);
            for (std::size_t j = 0; j < W.seg.size(); ++j)
                s[j] = std::fabs(W.seg[j] - med);
            W.disp[i] = 1.4826 * median_inplace(s);
        }
    }

    W.in_band.assign(nc, 0);
    for (std::size_t i = 0; i < nc; ++i)
        W.in_band[i] = (W.cand[i] >= band_lo - 1e-9) && (W.cand[i] <= band_hi + 1e-9);

    const std::size_t floor_n = static_cast<std::size_t>(S.min_exceedances);
    if (!std::isnan(S.gate)) {
        std::vector<double> band;
        for (std::size_t i = 0; i < nc; ++i)
            if (W.in_band[i] && std::isfinite(W.disp[i])) band.push_back(W.disp[i]);
        double ceiling = kNaN;
        if (!band.empty()) {
            double fl = band[0];
            for (double x : band) if (x < fl) fl = x;
            const double up = robust_upper(band);
            ceiling = fl + (1.0 - S.gate) * (up - fl);
        }
        bool any = false;
        for (std::size_t i = 0; i < nc; ++i) {
            W.in_band[i] = W.in_band[i] && (W.disp[i] <= ceiling);
            if (W.in_band[i] && W.n_exc[i] >= floor_n) any = true;
        }
        if (!any) return fail;
    }

    std::size_t best = 0;
    if (S.selection == kSelStability) {
        std::vector<std::size_t> elig;
        for (std::size_t i = 0; i < nc; ++i)
            if (W.in_band[i] && W.n_exc[i] >= floor_n && std::isfinite(W.shape[i])
                && std::isfinite(W.disp[i]) && (W.shape[i] > S.clip_low + 1e-3))
                elig.push_back(i);
        if (elig.empty()) return fail;
        double d_min = W.disp[elig[0]];
        for (std::size_t i : elig) if (W.disp[i] < d_min) d_min = W.disp[i];
        std::vector<std::size_t> plateau;
        for (std::size_t i : elig) if (W.disp[i] <= d_min + S.stab_tol) plateau.push_back(i);
        if (S.tiebreak == kTieLowestMu) {
            best = plateau[0];
        } else {
            best = plateau[0];
            for (std::size_t i : plateau) if (W.disp[i] < W.disp[best]) best = i;
        }
    } else {
        std::vector<double> fin;
        std::vector<double> wband(nc, kNaN);
        for (std::size_t i = 0; i < nc; ++i)
            if (W.in_band[i] && W.n_exc[i] >= floor_n) {
                wband[i] = W.wmse[i];
                if (std::isfinite(W.wmse[i])) fin.push_back(W.wmse[i]);
            }
        if (fin.empty()) return fail;
        double bst = fin[0];
        for (double x : fin) if (x < bst) bst = x;
        const double up = robust_upper(fin);
        const double ceiling = bst + S.tol * (up - bst);
        std::vector<std::size_t> sel;
        for (std::size_t i = 0; i < nc; ++i) if (wband[i] <= ceiling) sel.push_back(i);
        if (sel.empty()) {
            std::size_t j = 0;
            bool have = false;
            for (std::size_t i = 0; i < nc; ++i)
                if (std::isfinite(wband[i]) && (!have || wband[i] < wband[j])) {
                    j = i;
                    have = true;
                }
            sel.push_back(j);
        }
        if (S.tiebreak == kTieLowestMu) {
            best = sel[0];
        } else {
            best = sel[0];
            for (std::size_t i : sel) if (W.disp[i] < W.disp[best]) best = i;
        }
    }
    return {true, best, W.cand[best], W.n_exc[best], W.shape[best], W.scale[best]};
}

//  numpy.interp at one point
inline double np_interp1(double x, const double* xp, const double* fp,
                         std::size_t n) {
    if (std::isnan(x)) return x;
    if (x > xp[n - 1]) return fp[n - 1];
    if (x < xp[0]) return fp[0];
    // last j with xp[j] <= x
    const double* it = std::upper_bound(xp, xp + n, x);
    const std::size_t j = static_cast<std::size_t>(it - xp) - 1;
    if (j == n - 1) return fp[j];
    if (xp[j] == x) return fp[j];
    const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    double r = slope * (x - xp[j]) + fp[j];
    if (std::isnan(r)) {
        r = slope * (x - xp[j + 1]) + fp[j + 1];
        if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
    }
    return r;
}

//  One replicate
struct ReplicateOut {
    std::uint8_t status;
    double mu;
    std::int64_t n_exc;
    double xi;
    double sigma;
};

/**
 * Run one replicate.
 *
 * v           (n,) the replicate's peaks, sorted descending
 * aer         (n,) Weibull AERs of the ranks, ascending
 * log_aer     (n,) numpy.log10(aer)
 * aer_plot    (n_plot,) the dense AER grid, ascending
 * log_plot    (n_plot,) numpy.log10(aer_plot)
 * log_eval    (n_eval,) log10 of the evaluation AERs
 * out_eval    (n_eval,) receives the curve there (NaN when status != 0)
 */
inline ReplicateOut run_replicate(const double* v, std::size_t n,
                                  const double* aer, const double* log_aer,
                                  const double* aer_plot, const double* log_plot,
                                  std::size_t n_plot, const double* log_eval,
                                  std::size_t n_eval, const Settings& S,
                                  Scratch& W, double* out_eval) {
    for (std::size_t e = 0; e < n_eval; ++e) out_eval[e] = kNaN;
    // A whole-year replicate can draw fewer than two peaks; no location can
    // be searched for then (the Python reference records the same status).
    if (n < 2) return {kStatusNoLocation, kNaN, 0, kNaN, kNaN};
    QdoPick p = qdo_select(v, n, aer, S, W);
    if (!p.ok) return {kStatusNoLocation, kNaN, 0, kNaN, kNaN};
    const std::size_t k = p.n_exc;
    if (k < 2 || !std::isfinite(p.xi) || !std::isfinite(p.sigma))
        return {kStatusFitFailed, p.mu, static_cast<std::int64_t>(k), kNaN, kNaN};
    const double lam = static_cast<double>(k) / S.record_length;

    W.xp.clear();
    W.fp.clear();
    for (std::size_t j = 0; j < n_plot; ++j) {
        if (!(aer_plot[j] < lam)) continue;
        const double q = 1.0 - aer_plot[j] / lam;
        const double y = gpd_ppf(q, p.xi, p.mu, p.sigma);
        W.xp.push_back(log_plot[j]);
        W.fp.push_back(y);
    }
    for (std::size_t j = k; j < n; ++j) {
        W.xp.push_back(log_aer[j]);
        W.fp.push_back(v[j]);
    }
    for (double y : W.fp)
        if (!std::isfinite(y))
            return {kStatusNonFinite, p.mu, static_cast<std::int64_t>(k), p.xi, p.sigma};
    if (W.xp.empty())
        return {kStatusNonFinite, p.mu, static_cast<std::int64_t>(k), p.xi, p.sigma};
    // Fit only the empirical rows. Anchor the slope at the final observation.
    double slope = 0.0;
    const auto window = std::min(n - k, static_cast<std::size_t>(
        std::nearbyint(S.endpoint_fraction * n)));
    if (window >= 2 && std::any_of(log_eval, log_eval + n_eval,
            [&](double x) { return x > W.xp.back(); })) {
        double sx = 0, sy = 0, xx = 0, xy = 0;
        for (std::size_t i = n - window; i < n; ++i) {
            const double x = log_aer[i] - log_aer[n - 1];
            const double y = v[i] - v[n - 1];
            sx += x;
            sy += y;
            xx += x * x;
            xy += x * y;
        }
        const double den = xx - sx * sx / window;
        if (den > 0) slope = std::min(0.0, (xy - sx * sy / window) / den);
    }
    for (std::size_t e = 0; e < n_eval; ++e) {
        const double x = log_eval[e];
        out_eval[e] = x > W.xp.back()
            ? W.fp.back() + slope * (x - W.xp.back())
            : np_interp1(x, W.xp.data(), W.fp.data(), W.xp.size());
        if (!std::isfinite(out_eval[e]))
            return {kStatusNonFinite, p.mu, static_cast<std::int64_t>(k), p.xi, p.sigma};
    }
    return {kStatusOk, p.mu, static_cast<std::int64_t>(k), p.xi, p.sigma};
}

}  // namespace full
}  // namespace pst
