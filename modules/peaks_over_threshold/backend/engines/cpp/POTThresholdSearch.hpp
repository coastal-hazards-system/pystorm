#pragma once
/**
 * @file        POTThresholdSearch.hpp
 * @brief       Iterative percentile-threshold search for POT event detection.
 *
 * @author      Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
 *
 */
#include <functional>
#include <limits>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace pot {

enum class SegmentationMethod : int {
    Hydrograph = 0,
    PeakGap    = 1,
};

struct ThresholdSearchResult {
    double                   threshold     {0.0};
    std::vector<std::size_t> peak_indices  {};       // indices into the input arrays
    bool                     converged     {false};
    int                      iterations    {0};
    double                   events_per_year{0.0};
    double                   final_percentile{0.0};
};

inline ThresholdSearchResult find_threshold_for_target(
    const double*   values,
    const double*   times_sec,
    std::size_t     n,
    double          interevent_sec,
    SegmentationMethod method,
    double          target_events_per_year,
    double          tolerance,
    double          start_percentile,
    double          step_size,
    int             max_iter,
    double          record_length_years = 0.0)   // 0 -> derive from time span
{
    for (double x : {interevent_sec, target_events_per_year, tolerance,
                     step_size, start_percentile, record_length_years})
        if (!std::isfinite(x))
            throw std::invalid_argument("search parameters must be finite");
    if (tolerance < 0 || record_length_years < 0)
        throw std::invalid_argument("negative tolerance or record length");
    for (std::size_t i = 0; i < n; ++i)
        if (!std::isfinite(values[i]) || !std::isfinite(times_sec[i]))
            throw std::invalid_argument("samples and times must be finite");
    if (n < 2)
        throw std::runtime_error("pot::find_threshold_for_target: need n >= 2");
    if (interevent_sec <= 0.0)
        throw std::runtime_error("interevent_sec must be > 0");
    if (target_events_per_year <= 0.0)
        throw std::runtime_error("target_events_per_year must be > 0");
    if (!(start_percentile >= 0.0 && start_percentile < 100.0))
        throw std::runtime_error("start_percentile must be in [0, 100)");
    if (step_size <= 0.0)
        throw std::runtime_error("step_size must be > 0");
    if (max_iter <= 0)
        throw std::runtime_error("max_iter must be > 0");

    // Verify times are sorted ascending (cheap O(n) check).
    for (std::size_t i = 1; i < n; ++i)
        if (times_sec[i] < times_sec[i - 1])
            throw std::runtime_error("times_sec must be sorted ascending");

    double duration_years;
    if (record_length_years > 0.0) {
        duration_years = record_length_years;   // caller-supplied effective duration
    } else {
        const double duration_sec = times_sec[n - 1] - times_sec[0];
        duration_years = duration_sec / (365.25 * 86400.0);
        if (duration_years <= 0.0)
            throw std::runtime_error(
                "time span must be positive (last time > first time)");
    }

    // Pre-sort values descending to evaluate percentiles in O(1) per iteration.
    std::vector<double> sorted_desc(values, values + n);
    std::sort(sorted_desc.begin(), sorted_desc.end(), std::greater<double>());

    // Build the grid forward to preserve floating-point ranks. Search backward
    // because declustering can merge groups as the threshold falls.
    std::vector<double> grid;
    for (double p = start_percentile; p < 100 && grid.size() < static_cast<std::size_t>(max_iter);
         p += step_size) {
        if (p + step_size == p)
            throw std::invalid_argument("step_size too small");
        grid.push_back(p);
    }

    ThresholdSearchResult result{};
    result.threshold = std::numeric_limits<double>::quiet_NaN();
    result.final_percentile = start_percentile;
    std::vector<std::size_t> peaks;
    double previous = sorted_desc.front();
    for (int j = static_cast<int>(grid.size()); j > 0; --j) {
        const double p = grid[j - 1];
        const auto k = static_cast<std::size_t>((1.0 - p / 100.0) * (n - 1));
        const double threshold = sorted_desc[k];
        if (threshold == previous) continue;
        previous = threshold;

        peaks.clear();
        std::size_t last = n;
        for (std::size_t i = 0; i < n; ++i) {
            if (values[i] <= threshold) continue;
            if (last == n) {
                peaks.push_back(i);
            } else {
                const double gap = times_sec[i] - times_sec[last];
                if (method == SegmentationMethod::Hydrograph) {
                    if (gap > interevent_sec) peaks.push_back(i);
                    else if (values[i] > values[peaks.back()]) peaks.back() = i;
                } else if (gap >= interevent_sec || values[i] > values[last]) {
                    peaks.push_back(i);
                }
            }
            last = i;  // PeakGap compares consecutive exceedances, including dropped rows.
        }
        if (peaks.size() <= result.peak_indices.size()) continue;
        result.peak_indices.swap(peaks);
        result.threshold = threshold;
        result.final_percentile = p;
        result.iterations = j;
        result.events_per_year = result.peak_indices.size() / duration_years;
        if (result.events_per_year >= target_events_per_year) {
            result.converged = result.events_per_year <= target_events_per_year + tolerance;
            break;
        }
    }
    return result;
}

} // namespace pot
