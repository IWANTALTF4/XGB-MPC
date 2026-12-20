#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>
#include "random.hpp"

namespace xgb_mpc {

using i128 = __int128_t;

struct SplitArith {
    int fraction_bits = 16;
    int mask_bits = 48;
    int64_t scale = int64_t(1) << 16;
    SecureRandom rng;
    SplitArith(int fraction=16,int mask=48):fraction_bits(fraction),mask_bits(mask),scale(int64_t(1)<<fraction) {
        if (fraction<16 || fraction>24 || mask-fraction!=32)
            throw std::invalid_argument("invalid SAD fixed-point parameters");
    }

    int64_t random_mask() {

        uint64_t raw = rng();
        raw &= (uint64_t(1) << mask_bits) - 1;
        return int64_t(raw) - (int64_t(1) << (mask_bits - 1));
    }

    static double sigmoid(double margin) {
        if (margin >= 0) {
            double e = std::exp(-margin);
            return 1.0 / (1.0 + e);
        }
        double e = std::exp(margin);
        return e / (1.0 + e);
    }

    static void gradient_hessian(const std::vector<uint8_t>& labels,
                                 const std::vector<double>& margins,
                                 std::vector<double>& g, std::vector<double>& h) {
        size_t n = labels.size();
        g.resize(n);
        h.resize(n);
        #pragma omp parallel for schedule(static) if(n >= 16384)
        for (size_t i = 0; i < n; ++i) {
            double p = sigmoid(margins[i]);
            g[i] = p - labels[i];
            h[i] = p * (1.0 - p);
        }
    }

    int64_t encode(double value) const {
        if (!std::isfinite(value) || std::abs(value) >= std::exp2(61.0-fraction_bits))
            throw std::runtime_error("gradient outside fixed-point range");

        return int64_t(std::nearbyint(value * scale));
    }


    void gradient_shares(const std::vector<double>& g, const std::vector<double>& h,
                         const std::vector<int>& targets, int n, int b,
                         std::vector<int64_t>& g1, std::vector<int64_t>& h1,
                         std::vector<int64_t>& g2, std::vector<int64_t>& h2,
                         const uint8_t* active_bucket = nullptr) {
        g1.assign(n * b, 0);
        h1.assign(n * b, 0);
        g2.assign(n * b, 0);
        h2.assign(n * b, 0);
        for (int s = 0; s < n; ++s) {
            int64_t eg = encode(g[s]);
            int64_t eh = encode(h[s]);
            for (int j = 0; j < b; ++j) {
                int64_t rg = random_mask();
                int64_t rh = random_mask();
                int64_t pos = int64_t(s) * b + j;
                g1[pos] = eg + rg;
                h1[pos] = eh + rh;
                if (active_bucket ? !active_bucket[pos] : j == targets[s]) {
                    g2[pos] = -rg;
                    h2[pos] = -rh;
                } else {
                    g2[pos] = -2 * eg - rg;
                    h2[pos] = -2 * eh - rh;
                }
            }
        }
    }


    template<class BucketStorage>
    void active_histogram(const std::vector<double>& g, const std::vector<double>& h,
                          const BucketStorage& buckets,
                          const std::vector<uint8_t>& members,
                          int f, int n, int b,
                          std::vector<i128>& G, std::vector<i128>& H) {
        G.assign(f * b, 0);
        H.assign(f * b, 0);
        std::vector<int> rows;
        std::vector<int64_t> encoded_g, encoded_h;
        rows.reserve(n);
        encoded_g.reserve(n);
        encoded_h.reserve(n);
        for (int sample = 0; sample < n; ++sample) {
            if (!members[sample]) continue;
            rows.push_back(sample);
            encoded_g.push_back(encode(g[sample]));
            encoded_h.push_back(encode(h[sample]));
        }
        const int chunks = f < 4 && rows.size() >= 4096 ? 4 : 1;
        G.resize(chunks * f * b);
        H.resize(chunks * f * b);
        #pragma omp parallel for schedule(static) if(rows.size() * f * b >= 32768)
        for (int task = 0; task < f * chunks; ++task) {
            const int feature = task % f;
            const int chunk = task / f;
            const size_t end = rows.size() * (chunk + 1) / chunks;
            for (size_t index = rows.size() * chunk / chunks; index < end; ++index) {
                int sample = rows[index];
                for (int j = 0; j < b; ++j) {
                    size_t pos = (size_t(feature) * n + sample) * b + j;
                    if (buckets[pos]) {
                        G[size_t(task) * b + j] += encoded_g[index];
                        H[size_t(task) * b + j] += encoded_h[index];
                    }
                }
            }
        }
        for (size_t offset = f * b; offset < G.size(); ++offset) {
            G[offset % (f * b)] += G[offset];
            H[offset % (f * b)] += H[offset];
        }
        G.resize(f * b);
        H.resize(f * b);
    }


    void server_histogram(const std::vector<int64_t>& g_share,
                          const std::vector<int64_t>& h_share,
                          const std::vector<uint8_t>& buckets,
                          const std::vector<uint8_t>& members,
                          const std::vector<uint32_t>& index,
                          int f, int n, int b,
                          std::vector<i128>& G, std::vector<i128>& H,
                          const uint64_t* alignment = nullptr) {
        G.assign(f * b, 0);
        H.assign(f * b, 0);
        std::vector<int> member_rows;
        for (int s = 0; s < n; ++s)
            if (members[s]) member_rows.push_back(s);
        int k = int(member_rows.size());
        #pragma omp parallel for schedule(static) if(member_rows.size() * f * b >= 65536 && f > 1)
        for (int feature = 0; feature < f; ++feature) {
            for (int i = 0; i < k; ++i) {
                int s = member_rows[i];
                for (int j = 0; j < b; ++j) {
                    size_t pos = (size_t(feature) * n + s) * b + j;
                    if (!buckets[pos]) continue;
                    size_t source = alignment ? pos - j + alignment[j] : size_t(s) * b + index[pos];
                    G[size_t(feature) * b + j] += g_share[source];
                    H[size_t(feature) * b + j] += h_share[source];
                }
            }
        }
    }


    void pack(const std::vector<i128>& G, const std::vector<i128>& H, int rows, int b,
              std::vector<double>& out) {
        out.resize(size_t(rows) * b * 2);
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < b; ++j) {
                out[(size_t(r) * b + j) * 2] = double(G[size_t(r) * b + j]) / scale;
                out[(size_t(r) * b + j) * 2 + 1] = double(H[size_t(r) * b + j]) / scale;
            }
        }
    }
};

}
