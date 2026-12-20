#include <iostream>
#include "packed.hpp"
using namespace xgb_mpc;
static DenseArray columns(std::vector<uint64_t> values) {
    DenseArray a; a.shape = {uint32_t(values.size())};
    a.raw.assign(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(uint64_t));
    return a;
}
int main(int argc, char** argv) {


    const int mask_bits = argc > 1 ? std::stoi(argv[1]) : 36;
    const int scale_bits = argc > 2 ? std::stoi(argv[2]) : 40;
    if (mask_bits < 0 || mask_bits > 61) throw std::invalid_argument("mask bits out of range");
    CkksBackend keys(8192, 60, scale_bits, 60);
    keys.generate_context(true);
    CkksBackend active(8192, 60, scale_bits, 60), helper(8192, 60, scale_bits, 60);
    active.load_context(keys.public_context_bytes());
    helper.load_context(keys.secret_context_bytes());
    const int bins = 3, width = 2, candidates = width*(bins-1);
    std::vector<OwnerState> owners(1);
    owners[0].n_features = width;
    owners[0].server_col0 = columns({2, 0, 1});
    owners[0].server_col1 = columns({1, 2, 0});
    std::array<ServerHistograms, 2> encrypted;
    std::vector<double> true_g = {1.0, -0.5, 1.5, 2.0, -1.0, 1.0};
    std::vector<double> true_h = {2, 3, 4, 2.5, 2.5, 4};
    for (int side = 0; side < 2; ++side) {
        auto order = (side ? owners[0].server_col1 : owners[0].server_col0).values<uint64_t>();
        std::vector<i128> g(width*bins), h(width*bins);
        for (int f = 0; f < width; ++f) for (int b = 0; b < bins; ++b) {
            int original = f*bins+order[b];
            int64_t mask = (int64_t(1)<<mask_bits) + original*12345;
            g[f*bins+b] = side ? int64_t(std::llround(true_g[original]*65536))-mask : mask;
            h[f*bins+b] = side ? int64_t(std::llround(true_h[original]*65536))+mask : -mask;
        }
        encrypted[side].node_count = 1; encrypted[side].packing = 1; encrypted[side].bucket_num = bins;
        encrypted[side].owner_widths = {width};
        encrypted[side].ciphertexts = {encode_histogram_node(helper, g, h, width, bins, 65536, true)};
    }
    SecureRandom rng;
    std::vector<std::vector<int>> orders;
    const double lambda = 1.25, total_g = 2, total_h = 9;
    auto messages = packed_selection(active, encrypted[0], encrypted[1], owners, 1, bins, {total_g}, {total_h}, lambda, rng, orders);
    double max_error = 0, unused_max = 0;
    for (int side = 0; side < 2; ++side) {
        auto scores = decode_child_scores(helper, messages[side], side, true);
        for (int anon = 0; anon < candidates; ++anon) {
            int original = orders[0][anon], f = original/(bins-1), cut = original%(bins-1);
            double g = 0, h = 0;
            for (int b = 0; b <= cut; ++b) { g += true_g[f*bins+b]; h += true_h[f*bins+b]; }
            if (side) { g = total_g-g; h = total_h-h; }
            double expected = g*g/(h+lambda);
            max_error = std::max(max_error, std::abs(scores[anon]-expected));
        }
        auto slots = helper.decrypt(helper.ciphertext_from_bytes(messages[side].ciphertexts[0][0]));
        for (int i = 2*candidates; i < int(slots.size()); ++i) unused_max = std::max(unused_max, std::abs(slots[i]));
    }
    bool ok = max_error < 1e-3 && unused_max < 1e-3;
    try {
        active.decrypt(active.ciphertext_from_bytes(messages[0].ciphertexts[0][0]));
        ok = false;
    } catch (const std::runtime_error&) {}
    std::cout << "packed SIMD smoke " << (ok ? "PASS" : "FAIL")
              << " mask_bits=" << mask_bits << " scale_bits=" << scale_bits
              << " score_error=" << max_error << " unused_slot_max=" << unused_max << '\n';
    return ok ? 0 : 1;
}
