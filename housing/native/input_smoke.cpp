#include <cstdio>
#include <cstdlib>
#include <string>

#include "inputs.hpp"

using namespace xgb_mpc;

static bool is_permutation(const DenseArray& array) {
    if (array.rank() != 1) return false;
    size_t n = array.shape[0];
    auto values = array.values<uint64_t>();
    std::vector<char> seen(n, 0);
    for (auto value : values) {
        if (value >= n || seen[value]) return false;
        seen[value] = 1;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: input_smoke <owner.bin> <active.bin> <bucket_num>\n");
        return 2;
    }
    int bucket_num = std::atoi(argv[3]);
    bool ok = true;
    OwnerInput owner = OwnerInput::parse(0, argv[1]);
    std::printf("owner: f=%u n=%u b=%u test=%u\n", owner.n_features, owner.n_samples,
                owner.n_buckets, owner.n_test);
    ok &= owner.bucket_a_active.shape == std::vector<uint32_t>({owner.n_features, owner.n_samples, owner.n_buckets});
    ok &= is_permutation(owner.row_perm0) && is_permutation(owner.row_perm1);
    ok &= is_permutation(owner.server_col0) && is_permutation(owner.server_col1);
    auto bucket = owner.bucket_a_active.values<uint8_t>();
    for (auto value : bucket) ok &= (value == 0 || value == 1);
    std::printf("owner checks: %s\n", ok ? "PASS" : "FAIL");

    ActiveInput active = ActiveInput::parse(bucket_num, argv[2]);
    std::printf("active: parties=%u active=%u n=%u test=%u owners=%zu\n",
                active.parties, active.active, active.n_samples, active.n_test, active.owners.size());
    ok &= active.owners.size() == active.parties;
    ok &= active.y_train.shape == std::vector<uint32_t>({active.n_samples});
    ok &= active.y_test.shape == std::vector<uint32_t>({active.n_test});
    for (const auto& state : active.owners) {
        ok &= state.bucket_a_active.shape ==
              std::vector<uint32_t>({state.n_features, active.n_samples, uint32_t(bucket_num)});
        ok &= is_permutation(state.row_perm0) && is_permutation(state.row_perm1);
        ok &= is_permutation(state.server_col0) && is_permutation(state.server_col1);
    }
    std::printf("active checks: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
