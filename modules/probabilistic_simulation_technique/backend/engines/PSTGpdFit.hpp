#pragma once
/**
 * @file        PSTGpdFit.hpp
 * @brief       Profile-likelihood GPD fit for the Probabilistic Simulation Technique.
 *
 * @author      Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
 *
 * Header-only C++ port of the maximum-likelihood GPD fit in the Python package:
 * ``gpd_profile.profile_fit``, ``gpd_profile.scale_at_fixed_shape`` and the
 * "mle" branch of ``gpd_fit.fit_gpd_clipped`` (shape clip and constrained
 * refit included). The equivalence tests compare native results against
 * the Python estimator.
 *
 * Public API
 * ----------
 *   pst::gpd::profile_fit(y, n, n0)                     -> Fit {xi, sigma}
 *   pst::gpd::scale_at_fixed_shape(y, n, xi)            -> sigma
 *   pst::gpd::fit_mle_clipped(data, n, floc, lo, hi)    -> Fit {xi, sigma}
 *   pst::gpd::geomspace(start, stop, num)               -> std::vector<double>
 *   pst::gpd::math_backend()                            -> "ucrtbase" | "std"
 *
 * How the numbers are kept identical
 * ----------------------------------
 *   1. Elementary functions. NumPy on Windows evaluates log1p, log, exp, log10
 *      and pow through the Universal C Runtime (ucrtbase.dll). The same entry
 *      points are resolved here at load time, so every elementary value is
 *      bit-identical. On other platforms the C++ standard library is used.
 *   2. Summation order. NumPy reduces a contiguous float64 row by pairwise
 *      summation with eight accumulators and blocks of 128. ``pairwise_sum``
 *      reproduces that order exactly.
 *   3. Optimizers. ``bounded_brent`` is scipy's ``_minimize_scalar_bounded``
 *      statement for statement, and ``brentq`` is scipy's C ``brentq``, with
 *      the same tolerances and stopping rules as the Python call sites.
 *   4. Grids. ``geomspace`` and ``linspace`` reproduce NumPy's arithmetic.
 *
 * Grid screening
 * -------------------------------------------------------
 * The Python fit evaluates the profile objective at about 2,400 grid points
 * and keeps the index of the smallest value; only that index, its value and
 * its two neighbors are used afterward. Here a grid point is first evaluated
 * with a fast logarithm whose error is bounded, giving an interval that
 * certainly contains the exact objective, and whole blocks of the ascending
 * grid are discarded by a branch and bound whose lower bound follows from two
 * monotonicity facts of the GPD profile (see ``block_lower_bound``). Only the
 * points whose interval could reach the smallest upper bound are evaluated
 * exactly. A point discarded or screened out has an exact objective strictly
 * above the exact minimum, so the selected index, including the first-index
 * rule of ``numpy.argmin``, is the one the full exact evaluation would
 * return. Points the bound cannot
 * classify (for example a shape within rounding of the 1e-12 exclusion) are
 * always evaluated exactly. Screening is used only for n0 == 0, where every
 * grid point is independent; with n0 > 0 the Newton solve couples the grid
 * points exactly as the vectorized Python does, so the whole grid is
 * evaluated exactly.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#endif

namespace pst {
namespace gpd {

//  Elementary functions, resolved to the runtime NumPy uses
using Fn1 = double (*)(double);
using Fn2 = double (*)(double, double);

inline double std_log1p(double x) { return std::log1p(x); }
inline double std_log(double x)   { return std::log(x); }
inline double std_exp(double x)   { return std::exp(x); }
inline double std_log10(double x) { return std::log10(x); }
inline double std_pow(double x, double y) { return std::pow(x, y); }

struct CrtMath {
    Fn1 log1p;
    Fn1 log;
    Fn1 exp;
    Fn1 log10;
    Fn2 pow;
    bool ucrt;
};

inline const CrtMath& crt() {
    static const CrtMath m = [] {
        CrtMath r{std_log1p, std_log, std_exp, std_log10, std_pow, false};
#ifdef _WIN32
        HMODULE h = GetModuleHandleW(L"ucrtbase.dll");
        if (!h) h = LoadLibraryW(L"ucrtbase.dll");
        if (h) {
            void* a = reinterpret_cast<void*>(GetProcAddress(h, "log1p"));
            void* b = reinterpret_cast<void*>(GetProcAddress(h, "log"));
            void* c = reinterpret_cast<void*>(GetProcAddress(h, "exp"));
            void* d = reinterpret_cast<void*>(GetProcAddress(h, "log10"));
            void* e = reinterpret_cast<void*>(GetProcAddress(h, "pow"));
            if (a && b && c && d && e) {
                r.log1p = reinterpret_cast<Fn1>(a);
                r.log   = reinterpret_cast<Fn1>(b);
                r.exp   = reinterpret_cast<Fn1>(c);
                r.log10 = reinterpret_cast<Fn1>(d);
                r.pow   = reinterpret_cast<Fn2>(e);
                r.ucrt  = true;
            }
        }
#endif
        return r;
    }();
    return m;
}

inline std::string math_backend() { return crt().ucrt ? "ucrtbase" : "std"; }

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kTiny = 1.0e-12;               // gpd_profile._TINY
constexpr double kXiExistenceFloor = -1.0;      // gpd_profile.XI_EXISTENCE_FLOOR
constexpr double kEps = 2.220446049250313e-16;

//  NumPy-order reductions and grids
/** NumPy's pairwise sum of a contiguous float64 block (loops_utils.h). */
inline double pairwise_block(const double* a, std::ptrdiff_t n) {
    if (n < 8) {
        double res = -0.0;
        for (std::ptrdiff_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; ++k) r[k] = a[k];
        std::ptrdiff_t i = 8;
        for (; i < n - (n % 8); i += 8) {
            r[0] += a[i + 0]; r[1] += a[i + 1];
            r[2] += a[i + 2]; r[3] += a[i + 3];
            r[4] += a[i + 4]; r[5] += a[i + 5];
            r[6] += a[i + 6]; r[7] += a[i + 7];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3]))
                   + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    std::ptrdiff_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_block(a, n2) + pairwise_block(a + n2, n - n2);
}

/** ``numpy.add.reduce`` of a contiguous row: identity plus pairwise blocks
 *  of at most the default buffer size (8192), added in order. */
inline double np_sum(const double* a, std::size_t n) {
    constexpr std::size_t kBuf = 8192;
    double acc = 0.0;
    std::size_t i = 0;
    do {
        const std::size_t m = std::min(kBuf, n - i);
        acc += pairwise_block(a + i, static_cast<std::ptrdiff_t>(m));
        i += m;
    } while (i < n);
    return acc;
}

/** ``numpy.linspace(start, stop, num)`` for float64 scalars. */
inline std::vector<double> linspace(double start, double stop, std::size_t num) {
    std::vector<double> y(num);
    if (num == 0) return y;
    const double delta = stop - start;
    const std::size_t div = num - 1;
    if (div > 0) {
        const double step = delta / static_cast<double>(div);
        if (step == 0.0) {
            for (std::size_t i = 0; i < num; ++i)
                y[i] = (static_cast<double>(i) / static_cast<double>(div)) * delta;
        } else {
            for (std::size_t i = 0; i < num; ++i)
                y[i] = static_cast<double>(i) * step;
        }
    } else {
        for (std::size_t i = 0; i < num; ++i) y[i] = static_cast<double>(i) * delta;
    }
    for (std::size_t i = 0; i < num; ++i) y[i] += start;
    if (num > 1) y[num - 1] = stop;
    return y;
}

/** An ascending search grid: explicit leading values followed by
 *  ``numpy.geomspace(start, stop, num)``, whose points are computed only
 *  when first read. Each point costs a C runtime ``pow``, and the branch and
 *  bound below reads only a few hundred of the 2,400, so most are never
 *  formed. A point that is read has exactly NumPy's value. */
class Grid {
public:
    Grid(std::vector<double> head, double start, double stop, std::size_t num)
        : head_(std::move(head)), start_(start), stop_(stop), num_(num),
          cache_(num, kNaN) {
        const CrtMath& M = crt();
        l_start_ = M.log10(start);
        const double l_stop = M.log10(stop);
        delta_ = l_stop - l_start_;
        div_ = (num > 0) ? num - 1 : 0;
        step_ = (div_ > 0) ? delta_ / static_cast<double>(div_) : kNaN;
        step_zero_ = (div_ > 0) && (step_ == 0.0);
    }
    std::size_t size() const { return head_.size() + num_; }
    double operator[](std::size_t i) const {
        if (i < head_.size()) return head_[i];
        const std::size_t j = i - head_.size();
        double& c = cache_[j];
        if (std::isnan(c)) c = geom_point(j);
        return c;
    }
    std::vector<double> all() const {
        std::vector<double> v(size());
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = (*this)[i];
        return v;
    }

private:
    double geom_point(std::size_t j) const {
        if (j == 0) return start_;
        if (j + 1 == num_) return stop_;
        // numpy.linspace: (j * step) + start, then numpy.power(10.0, .)
        double y;
        if (div_ == 0)       y = static_cast<double>(j) * delta_;
        else if (step_zero_) y = (static_cast<double>(j) / static_cast<double>(div_)) * delta_;
        else                 y = static_cast<double>(j) * step_;
        y += l_start_;
        return crt().pow(10.0, y);
    }
    std::vector<double> head_;
    double start_, stop_;
    std::size_t num_;
    double l_start_ = 0.0, delta_ = 0.0, step_ = 0.0;
    std::size_t div_ = 0;
    bool step_zero_ = false;
    mutable std::vector<double> cache_;
};

/** ``numpy.geomspace(start, stop, num)`` for positive float64 scalars. */
inline std::vector<double> geomspace(double start, double stop, std::size_t num) {
    return Grid({}, start, stop, num).all();
}

/** ``numpy.argmin``: the first NaN if any, else the first minimum. */
inline std::size_t np_argmin(const double* f, std::size_t m) {
    std::size_t k = 0;
    double best = f[0];
    if (std::isnan(best)) return 0;
    for (std::size_t i = 1; i < m; ++i) {
        if (std::isnan(f[i])) return i;
        if (f[i] < best) { best = f[i]; k = i; }
    }
    return k;
}

//  scipy optimizers
struct BoundedResult {
    double x;
    double fun;
    int    status;     // 0 converged, 1 max function calls, 2 NaN
};

inline double np_sign(double v) {
    if (std::isnan(v)) return v;
    return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
}

inline double np_maximum(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return kNaN;
    return (a >= b) ? a : b;
}

/** scipy.optimize._optimize._minimize_scalar_bounded, statement for statement. */
template <class F>
BoundedResult bounded_brent(F&& func, double x1, double x2, double xatol,
                            int maxiter = 500) {
    if (!(std::isfinite(x1) && std::isfinite(x2)))
        throw std::invalid_argument("Optimization bounds must be finite scalars.");
    if (x1 > x2)
        throw std::invalid_argument("The lower bound exceeds the upper bound.");
    const int maxfun = maxiter;
    int flag = 0;
    const double sqrt_eps = std::sqrt(2.2e-16);
    const double golden_mean = 0.5 * (3.0 - std::sqrt(5.0));
    double a = x1, b = x2;
    double fulc = a + golden_mean * (b - a);
    double nfc = fulc, xf = fulc;
    double rat = 0.0, e = 0.0;
    double x = xf;
    double fx = func(x);
    int num = 1;
    double fu = kInf;
    double ffulc = fx, fnfc = fx;
    double xm = 0.5 * (a + b);
    double tol1 = sqrt_eps * std::fabs(xf) + xatol / 3.0;
    double tol2 = 2.0 * tol1;

    while (std::fabs(xf - xm) > (tol2 - 0.5 * (b - a))) {
        int golden = 1;
        if (std::fabs(e) > tol1) {
            golden = 0;
            double r = (xf - nfc) * (fx - ffulc);
            double q = (xf - fulc) * (fx - fnfc);
            double p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if (q > 0.0) p = -p;
            q = std::fabs(q);
            r = e;
            e = rat;
            if ((std::fabs(p) < std::fabs(0.5 * q * r)) && (p > q * (a - xf))
                && (p < q * (b - xf))) {
                rat = (p + 0.0) / q;
                x = xf + rat;
                if (((x - a) < tol2) || ((b - x) < tol2)) {
                    const double si = np_sign(xm - xf) + (((xm - xf) == 0.0) ? 1.0 : 0.0);
                    rat = tol1 * si;
                }
            } else {
                golden = 1;
            }
        }
        if (golden) {
            if (xf >= xm) e = a - xf;
            else          e = b - xf;
            rat = golden_mean * e;
        }
        const double si = np_sign(rat) + ((rat == 0.0) ? 1.0 : 0.0);
        x = xf + si * np_maximum(std::fabs(rat), tol1);
        fu = func(x);
        num += 1;

        if (fu <= fx) {
            if (x >= xf) a = xf;
            else         b = xf;
            fulc = nfc; ffulc = fnfc;
            nfc = xf;   fnfc = fx;
            xf = x;     fx = fu;
        } else {
            if (x < xf) a = x;
            else        b = x;
            if ((fu <= fnfc) || (nfc == xf)) {
                fulc = nfc; ffulc = fnfc;
                nfc = x;    fnfc = fu;
            } else if ((fu <= ffulc) || (fulc == xf) || (fulc == nfc)) {
                fulc = x; ffulc = fu;
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * std::fabs(xf) + xatol / 3.0;
        tol2 = 2.0 * tol1;
        if (num >= maxfun) { flag = 1; break; }
    }
    if (std::isnan(xf) || std::isnan(fx) || std::isnan(fu)) flag = 2;
    return BoundedResult{xf, fx, flag};
}

/** scipy's C brentq (scipy/optimize/Zeros/brentq.c). Returns false where
 *  scipy raises: a sign error, a NaN function value, or no convergence. */
template <class F>
bool brentq(F&& f, double xa, double xb, double xtol, double rtol, int iter,
            double* root) {
    double xpre = xa, xcur = xb;
    double xblk = 0.0, fblk = 0.0, spre = 0.0, scur = 0.0;
    double fpre = f(xpre);
    if (std::isnan(fpre)) return false;
    double fcur = f(xcur);
    if (std::isnan(fcur)) return false;
    if (fpre == 0.0) { *root = xpre; return true; }
    if (fcur == 0.0) { *root = xcur; return true; }
    if (std::signbit(fpre) == std::signbit(fcur)) return false;
    for (int i = 0; i < iter; ++i) {
        if (fpre != 0.0 && fcur != 0.0
            && (std::signbit(fpre) != std::signbit(fcur))) {
            xblk = xpre;
            fblk = fpre;
            spre = scur = xcur - xpre;
        }
        if (std::fabs(fblk) < std::fabs(fcur)) {
            xpre = xcur; xcur = xblk; xblk = xpre;
            fpre = fcur; fcur = fblk; fblk = fpre;
        }
        const double delta = (xtol + rtol * std::fabs(xcur)) / 2.0;
        const double sbis = (xblk - xcur) / 2.0;
        if (fcur == 0.0 || std::fabs(sbis) < delta) { *root = xcur; return true; }

        if (std::fabs(spre) > delta && std::fabs(fcur) < std::fabs(fpre)) {
            double stry;
            if (xpre == xblk) {
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            } else {
                const double dpre = (fpre - fcur) / (xpre - xcur);
                const double dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre)
                       / (dblk * dpre * (fblk - fpre));
            }
            if (2.0 * std::fabs(stry) < std::min(std::fabs(spre), 3.0 * std::fabs(sbis) - delta)) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur; fpre = fcur;
        if (std::fabs(scur) > delta) xcur += scur;
        else xcur += (sbis > 0.0 ? delta : -delta);
        fcur = f(xcur);
        if (std::isnan(fcur)) return false;
    }
    return false;
}

//  Fast bounded-error logarithm, used only to SCREEN grid points
#if defined(__GNUC__)
#define PST_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define PST_ALWAYS_INLINE inline
#endif

/** log(u) for a positive normal finite u; a few ulp, vectorizable. */
PST_ALWAYS_INLINE double fast_log(double u) {
    std::uint64_t b;
    std::memcpy(&b, &u, sizeof b);
    const std::uint64_t mb = (b & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
    const std::uint64_t eb = (b >> 52) | 0x4330000000000000ull;
    double m, e;
    std::memcpy(&m, &mb, sizeof m);
    std::memcpy(&e, &eb, sizeof e);
    e = (e - 4503599627370496.0) - 1023.0;
    // Branch-free selects (no conditionally executed arithmetic), so the
    // loop that calls this vectorizes under the default -ftrapping-math.
    const bool big = m > 1.4142135623730951;
    m = m * (big ? 0.5 : 1.0);
    e = e + (big ? 1.0 : 0.0);
    const double s = (m - 1.0) / (m + 1.0);
    const double s2 = s * s;
    double p = 1.0 / 23.0;
    p = p * s2 + 1.0 / 21.0;
    p = p * s2 + 1.0 / 19.0;
    p = p * s2 + 1.0 / 17.0;
    p = p * s2 + 1.0 / 15.0;
    p = p * s2 + 1.0 / 13.0;
    p = p * s2 + 1.0 / 11.0;
    p = p * s2 + 1.0 / 9.0;
    p = p * s2 + 1.0 / 7.0;
    p = p * s2 + 1.0 / 5.0;
    p = p * s2 + 1.0 / 3.0;
    const double two_s = 2.0 * s;
    return e * 6.93147180369123816490e-01
         + (two_s + (two_s * s2 * p + e * 1.90821492927058770002e-10));
}

/** Sum over j of log1p(t*y[j]) by the fast logarithm (Goldberg's form). */
PST_ALWAYS_INLINE double fast_log1p_sum_impl(double t, const double* y, std::size_t n,
                                             double* buf) {
    for (std::size_t j = 0; j < n; ++j) {
        const double x = t * y[j];
        const double u = 1.0 + x;
        const double d = u - 1.0;
        const double lg = fast_log(u);
        const double r = lg * (x / ((d == 0.0) ? 1.0 : d));
        buf[j] = (d == 0.0) ? x : r;
    }
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        s0 += buf[j]; s1 += buf[j + 1]; s2 += buf[j + 2]; s3 += buf[j + 3];
    }
    for (; j < n; ++j) s0 += buf[j];
    return (s0 + s1) + (s2 + s3);
}

inline void fast_rows_base(const double* t, std::size_t m, const double* y,
                           std::size_t n, double* S, double* buf) {
    for (std::size_t i = 0; i < m; ++i) S[i] = fast_log1p_sum_impl(t[i], y, n, buf);
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define PST_HAVE_AVX2_SCREEN 1
/** fast_log on four lanes; the same arithmetic as the scalar form. */
__attribute__((target("avx2,fma")))
inline __m256d fast_log4(__m256d u) {
    const __m256i b  = _mm256_castpd_si256(u);
    const __m256i mb = _mm256_or_si256(
        _mm256_and_si256(b, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFll)),
        _mm256_set1_epi64x(0x3FF0000000000000ll));
    const __m256i eb = _mm256_or_si256(_mm256_srli_epi64(b, 52),
                                       _mm256_set1_epi64x(0x4330000000000000ll));
    __m256d m = _mm256_castsi256_pd(mb);
    __m256d e = _mm256_sub_pd(_mm256_sub_pd(_mm256_castsi256_pd(eb),
                                            _mm256_set1_pd(4503599627370496.0)),
                              _mm256_set1_pd(1023.0));
    const __m256d big = _mm256_cmp_pd(m, _mm256_set1_pd(1.4142135623730951), _CMP_GT_OQ);
    m = _mm256_mul_pd(m, _mm256_blendv_pd(_mm256_set1_pd(1.0), _mm256_set1_pd(0.5), big));
    e = _mm256_add_pd(e, _mm256_and_pd(big, _mm256_set1_pd(1.0)));
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d s  = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
    const __m256d s2 = _mm256_mul_pd(s, s);
    __m256d p = _mm256_set1_pd(1.0 / 23.0);
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 21.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 19.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 17.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 15.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 13.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 11.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 9.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 7.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 5.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, s2), _mm256_set1_pd(1.0 / 3.0));
    const __m256d two_s = _mm256_add_pd(s, s);
    const __m256d tail = _mm256_add_pd(
        _mm256_mul_pd(_mm256_mul_pd(two_s, s2), p),
        _mm256_mul_pd(e, _mm256_set1_pd(1.90821492927058770002e-10)));
    return _mm256_add_pd(_mm256_mul_pd(e, _mm256_set1_pd(6.93147180369123816490e-01)),
                         _mm256_add_pd(two_s, tail));
}

__attribute__((target("avx2,fma")))
inline void fast_rows_avx2(const double* t, std::size_t m, const double* y,
                           std::size_t n, double* S, double* /*buf*/) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    for (std::size_t i = 0; i < m; ++i) {
        const __m256d tv = _mm256_set1_pd(t[i]);
        __m256d acc = zero;
        std::size_t j = 0;
        for (; j + 4 <= n; j += 4) {
            const __m256d x = _mm256_mul_pd(tv, _mm256_loadu_pd(y + j));
            const __m256d u = _mm256_add_pd(one, x);
            const __m256d d = _mm256_sub_pd(u, one);
            const __m256d dz = _mm256_cmp_pd(d, zero, _CMP_EQ_OQ);
            const __m256d r = _mm256_mul_pd(
                fast_log4(u), _mm256_div_pd(x, _mm256_blendv_pd(d, one, dz)));
            acc = _mm256_add_pd(acc, _mm256_blendv_pd(r, x, dz));
        }
        alignas(32) double lane[4];
        _mm256_store_pd(lane, acc);
        double tail = 0.0;
        for (; j < n; ++j) {
            const double x = t[i] * y[j];
            const double u = 1.0 + x;
            const double d = u - 1.0;
            tail += (d == 0.0) ? x : fast_log(u) * (x / d);
        }
        S[i] = ((lane[0] + lane[1]) + (lane[2] + lane[3])) + tail;
    }
}
inline bool cpu_has_avx2() {
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return ok;
}
#endif

inline void fast_rows(const double* t, std::size_t m, const double* y,
                      std::size_t n, double* S, double* buf) {
#ifdef PST_HAVE_AVX2_SCREEN
    if (cpu_has_avx2()) { fast_rows_avx2(t, m, y, n, S, buf); return; }
#endif
    fast_rows_base(t, m, y, n, S, buf);
}

//: Bound on the relative error of one fast log1p term. The measured maximum
//: is a few ulp (about 1e-15); the bound is set two orders above that.
constexpr double kFastLogRelErr = 1.0e-13;

//  The profile objective (gpd_profile.profile_fit.objective)
struct Sample {
    const double* y;
    std::size_t   n;
    double        y_max;
    double        y_min;
    double        n0;
    mutable std::vector<double> buf;   // scratch of length n
};

/** S(t) = sum log1p(t*y) exactly as NumPy computes it. */
inline double exact_S(const Sample& s, double t) {
    const CrtMath& M = crt();
    double* b = s.buf.data();
    for (std::size_t j = 0; j < s.n; ++j) b[j] = M.log1p(t * s.y[j]);
    return np_sum(b, s.n);
}

/** _shape_at on a vector, iterating until EVERY entry has converged. */
inline void shape_at(const double* S, std::size_t m, std::size_t n, double n0,
                     double* xi) {
    const double dn = static_cast<double>(n);
    for (std::size_t i = 0; i < m; ++i) xi[i] = S[i] / dn;
    if (n0 <= 0.0) return;
    const CrtMath& M = crt();
    const double c3 = 3.0 * n0;
    for (int it = 0; it < 60; ++it) {
        bool all_small = true;
        for (std::size_t i = 0; i < m; ++i) {
            const double x = xi[i];
            const double step = ((n0 * M.pow(x, 3.0) + dn * x) - S[i])
                              / (c3 * (x * x) + dn);
            xi[i] = x - step;
            if (!(std::fabs(step) < 1.0e-14)) all_small = false;
        }
        if (all_small) break;
    }
}

inline bool t_admissible(const Sample& s, double t) {
    return (t > -1.0 / s.y_max + kTiny) && (std::fabs(t) > 1.0e-10);
}

/** objective(t) on a whole vector, with the vectorized Python's coupling. */
inline void objective_exact(const Sample& s, const double* t, std::size_t m,
                            double* out) {
    const CrtMath& M = crt();
    std::vector<std::size_t> idx;
    idx.reserve(m);
    for (std::size_t i = 0; i < m; ++i) {
        out[i] = kInf;
        if (t_admissible(s, t[i])) idx.push_back(i);
    }
    if (idx.empty()) return;
    const std::size_t k = idx.size();
    std::vector<double> S(k), xi(k);
    for (std::size_t q = 0; q < k; ++q) S[q] = exact_S(s, t[idx[q]]);
    shape_at(S.data(), k, s.n, s.n0, xi.data());
    const double dn = static_cast<double>(s.n);
    const double half_n0 = 0.5 * s.n0;
    for (std::size_t q = 0; q < k; ++q) {
        const double x = xi[q];
        const double sigma = x / t[idx[q]];
        const bool good = std::isfinite(x) && std::isfinite(sigma) && (sigma > 0.0)
                          && (std::fabs(x) > kTiny);
        if (good)
            out[idx[q]] = (dn * M.log(sigma) + (1.0 + 1.0 / x) * S[q])
                          + half_n0 * (x * x);
    }
}

inline double objective_exact1(const Sample& s, double t) {
    double out;
    objective_exact(s, &t, 1, &out);
    return out;
}

/** Screening record of one grid point. */
struct Screen {
    double        Sa = 0.0;      // fast S(t)
    double        D = 0.0;       // bound on |S_exact - Sa|
    double        lo = kInf;     // interval holding the exact objective
    double        hi = kInf;
    bool          s_ok = false;  // Sa and D are valid
    unsigned char state = 0;     // 0 exactly +inf, 1 bounded, 2 must evaluate
    bool          done = false;
};

/** Fast evaluation of one point: S(t) with its error bound, and the
 *  objective interval when the point can be classified. */
inline void screen_point(const Sample& s, double ti, Screen& P) {
    P.done = true;
    const double dn = static_cast<double>(s.n);
    // Every 1 + t*y must be a positive normal finite number for the fast
    // logarithm's bound to hold.
    const double u_lo = 1.0 + ti * (ti < 0.0 ? s.y_max : s.y_min);
    const double u_hi = 1.0 + ti * (ti < 0.0 ? s.y_min : s.y_max);
    if ((u_lo > 1.0e-300) && (u_hi < 1.0e300)) {
        fast_rows(&ti, 1, s.y, s.n, &P.Sa, s.buf.data());
        const double relS = 2.0 * kFastLogRelErr + 3.0 * dn * kEps;
        P.D = std::fabs(P.Sa) * relS + 1.0e-300;
        P.s_ok = std::isfinite(P.Sa);
    }
    if (!t_admissible(s, ti)) { P.state = 0; return; }
    if (!P.s_ok) { P.state = 2; return; }
    const double S = P.Sa;
    const double A = std::fabs(S);
    const double xi_hi = (A + P.D) / dn, xi_lo = (A - P.D) / dn;
    if (xi_hi * (1.0 + 1.0e-9) < kTiny) { P.state = 0; return; }
    if (!(xi_lo * (1.0 - 1.0e-9) > kTiny)) { P.state = 2; return; }
    const double x = S / dn;
    const double sigma = x / ti;
    if (!(sigma > 0.0) || !std::isfinite(sigma)) { P.state = 2; return; }
    const double a = dn * std::log(sigma);
    const double bb = (1.0 + 1.0 / x) * S;
    const double f = a + bb;
    const double round = 4.0 * dn * kEps + 3.0 * kEps * std::fabs(a)
                       + 4.0 * kEps * (1.0 + std::fabs(1.0 / x)) * A
                       + 2.0 * kEps * (std::fabs(a) + std::fabs(bb));
    const double eps_f = 4.0 * ((dn / A + 1.0) * P.D + 2.0 * round);
    if (!std::isfinite(f) || !std::isfinite(eps_f)) { P.state = 2; return; }
    P.state = 1;
    P.lo = f - eps_f;
    P.hi = f + eps_f;
}

/** Lower bound of the exact objective over every grid point in [t0, t1].
 *
 *  With n0 == 0 the objective is n*log(S/(n*t)) + S + n. Two facts hold for
 *  any sample: S(t) increases with t, and S(t)/t decreases with t on the whole
 *  domain (log1p is concave and vanishes at zero, so the slope of its chord
 *  from the origin falls). Over [t0, t1] therefore S >= S(t0) and
 *  S/t >= S(t1)/t1, which bounds the objective from below using the two
 *  endpoints only. Returns -inf when the bound cannot be formed. */
inline double block_lower_bound(const Sample& s, double t0, const Screen& P0,
                                double t1, const Screen& P1) {
    if (!(P0.s_ok && P1.s_ok) || t0 == 0.0 || t1 == 0.0 || !(t0 < t1)) return -kInf;
    const double dn = static_cast<double>(s.n);
    const double ratio = (std::fabs(P1.Sa) - P1.D) / std::fabs(t1);
    if (!(ratio > 0.0) || !std::isfinite(ratio)) return -kInf;
    const double S0 = P0.Sa - P0.D;
    const double lr = std::log(ratio / dn);
    const double lb = dn * lr + S0 + dn;
    const double margin = 1.0e-12 * (dn * (std::fabs(lr) + 1.0) + std::fabs(S0) + dn);
    if (!std::isfinite(lb)) return -kInf;
    return lb - margin;
}

/** numpy.argmin(objective(t)) and the exact value there.
 *
 *  n0 > 0: the whole grid is evaluated exactly, with the vectorized Python's
 *  coupling between points. n0 == 0: points are first screened with the fast
 *  logarithm, inside a branch and bound over the ascending grid that discards
 *  whole blocks whose lower bound exceeds the best upper bound found; only
 *  the screened points whose interval could reach the minimum are then
 *  evaluated exactly. Discarded and screened-out points have an exact value
 *  STRICTLY above the exact minimum, so the index returned is the one the
 *  full exact evaluation gives, first-index rule included. */
inline std::size_t argmin_objective(const Sample& s, const Grid& t, double* f_at) {
    const std::size_t m = t.size();
    if (s.n0 > 0.0 || m < 3) {
        const std::vector<double> tv = t.all();
        std::vector<double> f(m);
        objective_exact(s, tv.data(), m, f.data());
        const std::size_t k = np_argmin(f.data(), m);
        *f_at = f[k];
        return k;
    }

    std::vector<Screen> P(m);
    double ub = kInf;
    auto visit = [&](std::size_t i) {
        if (P[i].done) return;
        screen_point(s, t[i], P[i]);
        if (P[i].state == 1 && P[i].hi < ub) ub = P[i].hi;
    };

    {
        // Coarse pass for a first upper bound, then the blocks between coarse
        // points, the most promising (lowest bound) first.
        constexpr std::size_t kStride = 32;
        std::vector<std::size_t> anchors;
        for (std::size_t i = 0; i < m; i += kStride) anchors.push_back(i);
        if (anchors.back() != m - 1) anchors.push_back(m - 1);
        for (std::size_t i : anchors) visit(i);
        std::vector<std::pair<double, std::size_t>> order;
        order.reserve(anchors.size());
        for (std::size_t q = 0; q + 1 < anchors.size(); ++q) {
            const std::size_t a = anchors[q], b = anchors[q + 1];
            order.emplace_back(block_lower_bound(s, t[a], P[a], t[b], P[b]), q);
        }
        std::sort(order.begin(), order.end());
        std::vector<std::pair<std::size_t, std::size_t>> stack;
        for (const auto& ob : order) {
            stack.emplace_back(anchors[ob.second], anchors[ob.second + 1]);
            while (!stack.empty()) {
                const std::size_t a = stack.back().first;
                const std::size_t b = stack.back().second;
                stack.pop_back();
                if (b - a <= 1) continue;
                if (block_lower_bound(s, t[a], P[a], t[b], P[b]) > ub) continue;
                const std::size_t c = a + (b - a) / 2;
                visit(c);
                stack.emplace_back(c, b);
                stack.emplace_back(a, c);
            }
        }
    }

    // Exact pass over every screened point that could hold the minimum.
    std::size_t k_best = 0;
    double f_best = kInf;
    bool have = false;
    for (std::size_t i = 0; i < m; ++i) {
        if (!P[i].done) continue;
        const bool cand = (P[i].state == 2) || (P[i].state == 1 && P[i].lo <= ub);
        if (!cand) continue;
        const double fi = objective_exact1(s, t[i]);
        if (std::isnan(fi)) { *f_at = fi; return i; }
        if (!have || fi < f_best) { f_best = fi; k_best = i; have = true; }
    }
    if (!have || !std::isfinite(f_best)) {
        // No point has a finite objective (with no finite upper bound nothing
        // was discarded, so every point was screened): every value is +inf,
        // and numpy.argmin returns the first index.
        *f_at = kInf;
        return 0;
    }
    *f_at = f_best;
    return k_best;
}

//  profile_fit
struct Fit {
    double xi;
    double sigma;
};

/** The geomspace(1e-12, 1, 1200) offsets of the negative branch; constant. */
inline const std::vector<double>& negative_offsets() {
    static const std::vector<double> v = geomspace(1.0e-12, 1.0, 1200);
    return v;
}

/** gpd_profile.profile_fit on already-filtered positive finite excesses. */
inline Fit profile_fit_clean(const double* y, std::size_t n, double n0) {
    if (n < 3)
        throw std::invalid_argument("need at least 3 positive exceedances, got "
                                    + std::to_string(n));
    const CrtMath& M = crt();
    Sample s{y, n, y[0], y[0], n0, std::vector<double>(n)};
    for (std::size_t j = 1; j < n; ++j) {
        if (y[j] > s.y_max) s.y_max = y[j];
        if (y[j] < s.y_min) s.y_min = y[j];
    }
    const double dn = static_cast<double>(n);
    const double y_mean = np_sum(y, n) / dn;

    const double f_exponential = dn * M.log(y_mean) + dn;

    // Negative branch, bounded below by existence of the estimate.
    const double t_support = -1.0 / s.y_max;
    double t_floor = t_support * (1.0 - 1.0e-12);
    const double target = dn * kXiExistenceFloor;
    if (exact_S(s, t_floor) < target) {
        double root;
        auto g = [&](double x) { return exact_S(s, x) - target; };
        if (brentq(g, t_support * (1.0 - 1.0e-12), -1.0e-15, 1.0e-18, 1.0e-15,
                   300, &root))
            t_floor = root;
    }
    const std::vector<double>& v = negative_offsets();

    // Positive branch, extended until the minimum is interior.
    double t_top = 8.0 / y_mean;
    for (int it = 0; it < 60; ++it) {
        const Grid probe({}, 1.0e-8, t_top, 64);
        double fk;
        if (argmin_objective(s, probe, &fk) < probe.size() - 1) break;
        t_top *= 4.0;
    }
    std::vector<double> t_negative;
    t_negative.reserve(v.size());
    for (double vi : v) {
        const double tn = t_floor * (1.0 - vi);
        if (tn < -1.0e-12) t_negative.push_back(tn);
    }
    const Grid t(std::move(t_negative), 1.0e-8, t_top, 1200);

    double best_f;
    const std::size_t k = argmin_objective(s, t, &best_f);
    double best_t = t[k];

    const double lo = t[k > 0 ? k - 1 : 0];
    const double hi = t[std::min(k + 1, t.size() - 1)];
    if (lo < hi) {
        BoundedResult r = bounded_brent(
            [&](double x) { return objective_exact1(s, x); }, lo, hi, 1.0e-12);
        if (std::isfinite(r.fun) && r.fun < best_f) {
            best_t = r.x;
            best_f = r.fun;
        }
    }

    if (!std::isfinite(best_f) || f_exponential < best_f) return Fit{0.0, y_mean};

    double S = exact_S(s, best_t);
    double xi;
    shape_at(&S, 1, n, n0, &xi);
    const double sigma = xi / best_t;
    if (!(std::isfinite(xi) && std::isfinite(sigma) && sigma > 0.0))
        return Fit{0.0, y_mean};
    return Fit{xi, sigma};
}

/** Keep the finite, strictly positive values, in their original order. */
inline std::vector<double> positive_finite(const double* x, std::size_t n,
                                           double shift = 0.0) {
    std::vector<double> y;
    y.reserve(n);
    for (std::size_t j = 0; j < n; ++j) {
        const double v = x[j] - shift;
        if (std::isfinite(v) && v > 0.0) y.push_back(v);
    }
    return y;
}

inline Fit profile_fit(const double* excess, std::size_t n, double n0) {
    std::vector<double> y = positive_finite(excess, n);
    return profile_fit_clean(y.data(), y.size(), n0);
}

//  scale_at_fixed_shape
inline double scale_at_fixed_shape_clean(const double* y, std::size_t n, double xi,
                                         std::vector<double>& buf) {
    if (n < 1) throw std::invalid_argument("no positive exceedances");
    const CrtMath& M = crt();
    double y_max = y[0];
    for (std::size_t j = 1; j < n; ++j) y_max = std::max(y_max, y[j]);
    const double dn = static_cast<double>(n);
    const double y_mean = np_sum(y, n) / dn;
    if (std::fabs(xi) < 1.0e-10) return y_mean;
    buf.resize(n);

    auto nll = [&](double log_sigma) -> double {
        const double sigma = M.exp(log_sigma);
        for (std::size_t j = 0; j < n; ++j) {
            const double z = 1.0 + (xi * y[j]) / sigma;
            if (z <= kTiny) return kInf;
            buf[j] = z;
        }
        for (std::size_t j = 0; j < n; ++j) buf[j] = M.log(buf[j]);
        return dn * log_sigma + (1.0 + 1.0 / xi) * np_sum(buf.data(), n);
    };
    const double lo = (xi < 0.0) ? std::fabs(xi) * y_max * (1.0 + 1.0e-12)
                                 : 1.0e-8 * std::max(y_mean, kTiny);
    double hi = 10.0 * y_max;
    if (100.0 * y_mean > hi) hi = 100.0 * y_mean;
    if (10.0 * lo > hi) hi = 10.0 * lo;
    BoundedResult r = bounded_brent(nll, M.log(lo), M.log(hi), 1.0e-13);
    if (r.status == 0 && std::isfinite(r.fun)) {
        const double sigma = M.exp(r.x);
        if (std::isfinite(sigma) && sigma > 0.0) return sigma;
    }
    return std::max(y_mean * (1.0 - xi), kTiny);
}

inline double scale_at_fixed_shape(const double* excess, std::size_t n, double xi) {
    std::vector<double> y = positive_finite(excess, n);
    std::vector<double> buf;
    return scale_at_fixed_shape_clean(y.data(), y.size(), xi, buf);
}

//  fit_gpd_clipped, method "mle"
inline Fit fit_mle_clipped(const double* data, std::size_t n, double floc,
                           double clip_low, double clip_high) {
    std::vector<double> ex = positive_finite(data, n, floc);
    if (ex.size() < 2)
        throw std::invalid_argument(
            "need at least 2 finite exceedances strictly above the location; got "
            + std::to_string(ex.size()));
    const std::size_t m = ex.size();
    Fit p = profile_fit_clean(ex.data(), m, 0.0);
    if (clip_low <= p.xi && p.xi <= clip_high)
        return Fit{p.xi, std::max(p.sigma, kTiny)};

    std::vector<double> buf;
    const double lo = std::max(clip_low, kXiExistenceFloor);
    const double hi = clip_high;
    if (!(lo < hi)) {
        const double s_edge = scale_at_fixed_shape_clean(ex.data(), m, lo, buf);
        return Fit{lo, std::max(s_edge, kTiny)};
    }
    const CrtMath& M = crt();
    const double dm = static_cast<double>(m);
    std::vector<double> zb(m);
    auto profile_nll = [&](double xi) -> double {
        const double sg = scale_at_fixed_shape_clean(ex.data(), m, xi, buf);
        if (!(sg > 0.0)) return kInf;
        for (std::size_t j = 0; j < m; ++j) {
            zb[j] = 1.0 + (xi * ex[j]) / sg;
            if (zb[j] <= 0.0) return kInf;
        }
        if (std::fabs(xi) < 1.0e-12)
            return dm * M.log(sg) + np_sum(ex.data(), m) / sg;
        for (std::size_t j = 0; j < m; ++j) zb[j] = M.log(zb[j]);
        return dm * M.log(sg) + (1.0 + 1.0 / xi) * np_sum(zb.data(), m);
    };
    std::vector<double> grid = linspace(lo, hi, 129);
    std::vector<double> vals(grid.size());
    for (std::size_t i = 0; i < grid.size(); ++i) vals[i] = profile_nll(grid[i]);
    const std::size_t j = np_argmin(vals.data(), vals.size());
    double best_c = grid[j], best_f = vals[j];
    const double a = grid[j > 0 ? j - 1 : 0];
    const double b = grid[std::min(j + 1, grid.size() - 1)];
    if (a < b) {
        BoundedResult r = bounded_brent(profile_nll, a, b, 1.0e-10);
        if (std::isfinite(r.fun) && r.fun < best_f) {
            best_c = r.x;
            best_f = r.fun;
        }
    }
    const double sc = scale_at_fixed_shape_clean(ex.data(), m, best_c, buf);
    return Fit{best_c, std::max(sc, kTiny)};
}

}  // namespace gpd
}  // namespace pst
