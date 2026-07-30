#pragma once
/**
 * @file        PSTBootstrap.hpp
 * @brief       Truncated-noise bootstrap kernel for the Probabilistic Simulation Technique.
 *
 * @author      Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
 *
 * Header-only C++ implementation of the inner Monte Carlo loop in the PST
 * Generalized Pareto Distribution (GPD) parameter-uncertainty sweep. Each
 * realization (a) resamples the descending-sorted Peaks-Over-Threshold (POT)
 * exceedances with replacement, (b) perturbs each draw by the local descending
 * spacing (delta) scaled by a truncated noise variate, and (c) re-sorts the
 * result in descending order. The kernel is symmetric by default, so the
 * displacement runs both ways and a value may exceed the sample maximum by up
 * to one spacing; this is intended. The Python orchestrator then fits a GPD to each
 * column and aggregates ICDF evaluations into a hazard-curve ensemble.
 *
 * Public API
 * ----------
 *   pst::bootstrap(pot, n_pot, n_sims, kind, lo, hi, seed)
 *       returns a flat row-major (n_pot * n_sims) std::vector<double>;
 *       element (i, j) lives at index i * n_sims + j.
 *
 * Algorithm
 * ---------
 * ONE spacing convention is used across the module. The launcher and the
 * Python path define the NON-NEGATIVE local spacing
 *
 *   s[i] = pot[i] - pot[i+1]  >= 0    (gap down to the next smaller value)
 *
 * and perturb by  x'[i] = pot[i] - s[i] * z.  This engine stores the SAME
 * quantity negated, delta[i] = -s[i] = pot[i+1] - pot[i] <= 0, so that the
 * perturbation is a single fused multiply-add, x'[i] = pot[i] + delta[i] * z.
 * The two forms are identical term by term; `delta` is simply the negated
 * spacing, never a different quantity.
 *
 * Given pot[0..n_pot-1] in **descending** order:
 *   delta[i] = pot[i+1] - pot[i] = -s[i]   for i in [0, n_pot - 1)
 *   delta[n_pot - 1] = 0                   (no successor; smallest never moves)
 * For each simulation j in [0, n_sims):
 *   For each i in [0, n_pot):
 *     idx  = U{0, ..., n_pot-1}
 *     z    = truncated_noise(lo, hi)              (Gaussian or Uniform)
 *     col[i] = pot[idx] + delta[idx] * z
 *   Sort col descending; write col into output column j.
 *
 * Notes
 * -----
 *   - Gaussian noise uses rejection sampling on N(0, 1) against [lo, hi].
 *     Acceptance is ~0.683 for [-1, +1]; expected wasted draws are negligible
 *     compared to the GPD fit cost on the Python side.
 *   - RNG is std::mt19937_64 seeded from the user-supplied seed; identical
 *     seeds produce identical matrices on the same platform.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <vector>

namespace pst {

enum class NoiseKind : int {
    Gaussian = 0,
    Uniform  = 1,
};

inline std::vector<double> bootstrap(
    const double* pot,
    std::size_t   n_pot,
    std::size_t   n_sims,
    NoiseKind     kind,
    double        trunc_lo,
    double        trunc_hi,
    std::uint64_t seed)
{
    if (n_pot == 0)
        throw std::runtime_error("pst::bootstrap: n_pot must be > 0");
    if (n_sims == 0)
        throw std::runtime_error("pst::bootstrap: n_sims must be > 0");
    if (!(trunc_lo < trunc_hi))
        throw std::runtime_error("pst::bootstrap: trunc_lo must be < trunc_hi");
    if (!std::isfinite(trunc_lo) || !std::isfinite(trunc_hi))
        throw std::runtime_error("pst::bootstrap: truncation bounds must be finite");
    // The Gaussian branch draws by REJECTION, so its cost is 1/acceptance per
    // variate and an interval the standard normal rarely reaches makes the loop
    // effectively non-terminating. Test the acceptance probability itself
    // rather than the bounds: [6, 7] sits well inside the representable range
    // yet is accepted only ~1e-9 of the time.
    //
    // P = Phi(hi) - Phi(lo), evaluated on whichever tail avoids cancellation.
    // For a right-tail interval, Phi of both bounds rounds to 1, so the
    // difference of the upper tails Q(lo) - Q(hi) is used instead; the
    // left-tail case is the mirror image. Straddling zero, P is O(1) and the
    // direct form is safe.
    if (kind == NoiseKind::Gaussian) {
        constexpr double kInvSqrt2  = 0.70710678118654752440;
        constexpr double kMinAccept = 1e-3;       // <= ~1000 draws per variate
        double accept;
        if (trunc_lo >= 0.0)            // right tail:  Q(lo) - Q(hi)
            accept = 0.5 * (std::erfc(trunc_lo * kInvSqrt2)
                            - std::erfc(trunc_hi * kInvSqrt2));
        else if (trunc_hi <= 0.0)       // left tail:   mirror of the above
            accept = 0.5 * (std::erfc(-trunc_hi * kInvSqrt2)
                            - std::erfc(-trunc_lo * kInvSqrt2));
        else                            // straddles 0: 1 - Q(hi) - Phi(lo)
            accept = 1.0 - 0.5 * std::erfc(trunc_hi * kInvSqrt2)
                         - 0.5 * std::erfc(-trunc_lo * kInvSqrt2);
        if (!(accept >= kMinAccept))
            throw std::runtime_error(
                "pst::bootstrap: gaussian truncation interval has negligible "
                "acceptance probability; rejection sampling would not terminate "
                "in reasonable time");
    }

    // n_pot * n_sims must not wrap: the product sizes the output buffer, and a
    // wrapped value would under-allocate and the write loop would run past it.
    if (n_sims > std::numeric_limits<std::size_t>::max() / n_pot)
        throw std::runtime_error(
            "pst::bootstrap: n_pot * n_sims overflows size_t");

    // Verify finiteness AND descending order. Finiteness must be checked
    // explicitly: every comparison against NaN is false, so a NaN would slip
    // through the ordering test, break the std::greater sort's strict weak
    // ordering (undefined behavior), and yield an unsorted result.
    for (std::size_t i = 0; i < n_pot; ++i) {
        if (!std::isfinite(pot[i]))
            throw std::runtime_error(
                "pst::bootstrap: pot[] must contain only finite values");
    }
    for (std::size_t i = 0; i + 1 < n_pot; ++i) {
        if (pot[i + 1] > pot[i])
            throw std::runtime_error(
                "pst::bootstrap: pot[] must be sorted in descending order");
    }

    // delta[i] = -s[i], the NEGATED non-negative spacing s[i] = pot[i]-pot[i+1];
    // stored negated so the perturbation below is one multiply-add.
    std::vector<double> delta(n_pot);
    for (std::size_t i = 0; i + 1 < n_pot; ++i)
        delta[i] = pot[i + 1] - pot[i];
    delta[n_pot - 1] = 0.0;

    std::vector<double> out(n_pot * n_sims);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t>
        idx_dist(0, n_pot - 1);

    // Noise generator dispatch: capture by reference; one draw per call.
    std::normal_distribution<double>       std_normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(trunc_lo, trunc_hi);

    std::function<double()> draw_noise;
    if (kind == NoiseKind::Gaussian) {
        draw_noise = [&]() {
            double z;
            do { z = std_normal(rng); } while (z < trunc_lo || z > trunc_hi);
            return z;
        };
    } else {
        draw_noise = [&]() { return uniform(rng); };
    }

    std::vector<double> column(n_pot);

    for (std::size_t j = 0; j < n_sims; ++j) {
        for (std::size_t i = 0; i < n_pot; ++i) {
            std::size_t idx = idx_dist(rng);
            double      z   = draw_noise();
            column[i] = pot[idx] + delta[idx] * z;
        }
        std::sort(column.begin(), column.end(), std::greater<double>());
        // Row-major write: out[i, j] = column[i].
        for (std::size_t i = 0; i < n_pot; ++i)
            out[i * n_sims + j] = column[i];
    }

    return out;
}

} // namespace pst
