#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace xgb_mpc {
inline std::vector<int> select_direct_scores(
        const std::vector<double>& left, const std::vector<double>& right,
        const std::vector<double>& thresholds, int nodes, int candidates) {
    if (nodes < 1 || candidates < 1 || thresholds.size() != size_t(nodes) ||
        left.size() != size_t(nodes)*candidates || right.size() != left.size())
        throw std::invalid_argument("invalid direct selection shape");
    std::vector<int> winners(nodes, -1);
    for (int node = 0; node < nodes; ++node) {
        if (!std::isfinite(thresholds[node]))
            throw std::invalid_argument("nonfinite split threshold");
        double best = -1.;
        int winner = -1;
        for (int candidate = 0; candidate < candidates; ++candidate) {
            const size_t offset = size_t(node)*candidates+candidate;
            const double a = left[offset], b = right[offset], score = a+b;
            if (!std::isfinite(a) || !std::isfinite(b) || a < 0 || b < 0 || !std::isfinite(score))
                throw std::invalid_argument("invalid direct child score");

            if (score > best) { best = score; winner = candidate; }
        }
        if (best > thresholds[node]) winners[node] = winner;
    }
    return winners;
}
}
