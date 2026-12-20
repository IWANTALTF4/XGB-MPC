#include <cstdio>
#include <vector>

#include "arith.hpp"

using namespace xgb_mpc;

int main() {
    bool ok=true;
    for (int f : {1,3,4}) for (int fraction : {16,24}) {
    SplitArith arith(fraction,fraction+32);
    const int n = 8192, b = 8;
    std::mt19937_64 gen(7);
    auto rint = [&](int limit) { return int(gen() % limit); };


    std::vector<uint8_t> buckets(f * n * b, 0);
    for (int feature = 0; feature < f; ++feature)
        for (int s = 0; s < n; ++s)
            buckets[(size_t(feature) * n + s) * b + rint(b)] = 1;


    std::vector<uint8_t> bucket_a(f * n * b), bucket_s(f * n * b);
    for (size_t i = 0; i < buckets.size(); ++i) {
        bucket_a[i] = uint8_t(rint(2));
        bucket_s[i] = buckets[i] ^ bucket_a[i];
    }


    std::vector<int> targets(n);
    for (int s = 0; s < n; ++s) targets[s] = rint(b);
    std::vector<uint32_t> index(f * n * b);
    for (size_t pos = 0; pos < index.size(); ++pos) {
        int s = int(pos / b) % n;
        int non_target = (targets[s] + 1 + int(gen() % (b - 1))) % b;
        uint32_t value = non_target;
        if (buckets[pos] && bucket_s[pos]) value = targets[s];
        index[pos] = value;
    }

    std::vector<double> g(n), h(n);
    for (int s = 0; s < n; ++s) {
        g[s] = 0.1 * (s + 1) - 0.4;
        h[s] = 0.05 * (s + 1);
    }
    std::vector<int64_t> g1, h1, g2, h2;
    arith.gradient_shares(g, h, targets, n, b, g1, h1, g2, h2);

    std::vector<i128> Ga, Ha, Gs1, Hs1, Gs2, Hs2, Gp, Hp;
    std::vector<int64_t> first, second, first_h, second_h;
    std::vector<uint64_t> alignment(b);
    std::vector<uint8_t> rotated(f*n*b);
    for (int feature = 0; feature < f; ++feature) {
        std::vector<int64_t> grad_left, grad_right, hess_left, hess_right;
        arith.gradient_shares(g,h,{},n,b,grad_left,hess_left,grad_right,hess_right,bucket_a.data()+feature*n*b);
        first.insert(first.end(), grad_left.begin(), grad_left.end());
        second.insert(second.end(), grad_right.begin(), grad_right.end());
        first_h.insert(first_h.end(), hess_left.begin(), hess_left.end());
        second_h.insert(second_h.end(), hess_right.begin(), hess_right.end());
        for (int column = 0; column < b; ++column) {
            alignment[column] = (column+3)%b;
            for (int row = 0; row < n; ++row)
                rotated[(feature*n+row)*b+column] = bucket_s[(feature*n+row)*b+alignment[column]];
        }
    }
    for (int pattern = 0; pattern < 4; ++pattern) {
    std::vector<uint8_t> members(n);
    for (int s = 0; s < n; ++s)
        members[s] = pattern == 0 || (pattern == 1 && s%2) || (pattern == 2 && s == 3);
    arith.active_histogram(g, h, bucket_a, members, f, n, b, Ga, Ha);
    arith.server_histogram(g1, h1, bucket_s, members, index, f, n, b, Gs1, Hs1);
    arith.server_histogram(g2, h2, bucket_s, members, index, f, n, b, Gs2, Hs2);
    std::vector<i128> left, right, left_h, right_h;
    arith.server_histogram(first,first_h,rotated,members,{},f,n,b,left,left_h,alignment.data());
    arith.server_histogram(second,second_h,rotated,members,{},f,n,b,right,right_h,alignment.data());
    for (int feature = 0; feature < f; ++feature) {
        for (int column = 0; column < b; ++column) {
            size_t source = feature*b+column;
            size_t dest = feature*b+alignment[column];
            if (left[source]+right[source] != Gs1[dest]+Gs2[dest] ||
                left_h[source]+right_h[source] != Hs1[dest]+Hs2[dest]) ok = false;
        }
    }
    Gp.assign(f*b,0); Hp.assign(f*b,0);
    for (int feature = 0; feature < f; ++feature)
        for (int s = 0; s < n; ++s) if (members[s])
            for (int j = 0; j < b; ++j)
                if (buckets[(size_t(feature)*n+s)*b+j]) {
                    Gp[feature*b+j] += int64_t(std::nearbyint(g[s]*arith.scale));
                    Hp[feature*b+j] += int64_t(std::nearbyint(h[s]*arith.scale));
                }
    for (int feature = 0; feature < f; ++feature) {
        for (int j = 0; j < b; ++j) {
            size_t pos = size_t(feature) * b + j;
            i128 sum = Ga[pos] + Gs1[pos] + Gs2[pos];
            if (sum != Gp[pos]) {
                std::printf("G mismatch f=%d b=%d: %lld + %lld + %lld != %lld\n",
                            feature, j, (long long)Ga[pos], (long long)Gs1[pos],
                            (long long)Gs2[pos], (long long)Gp[pos]);
                ok = false;
            }
            i128 hsum = Ha[pos] + Hs1[pos] + Hs2[pos];
            if (hsum != Hp[pos]) ok = false;
        }
    }
    }
    }
    std::printf("SAD indexed vs no-index vs plaintext (16/24 fractional bits, four membership masks) %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
