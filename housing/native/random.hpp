#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__linux__)
#include <cerrno>
#include <sys/random.h>
#endif
namespace xgb_mpc {
class SecureRandom {
public:
    using result_type = uint64_t;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }
    result_type operator()() {
        if (offset_ == pool_.size()) {
#if defined(__APPLE__) || defined(__FreeBSD__)
            arc4random_buf(pool_.data(), sizeof(pool_));
#elif defined(__linux__)
            size_t done = 0;
            auto* bytes = reinterpret_cast<unsigned char*>(pool_.data());
            while (done < sizeof(pool_)) {
                ssize_t got = getrandom(bytes + done, sizeof(pool_) - done, 0);
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) throw std::runtime_error("OS random source failed");
                done += size_t(got);
            }
#else
#error "Provide an OS CSPRNG for this platform"
#endif
            offset_ = 0;
        }
        return pool_[offset_++];
    }
    uint64_t below(uint64_t n) {
        if (!n) throw std::invalid_argument("empty random range");
        const uint64_t reject = -n % n;
        uint64_t value;
        do { value = (*this)(); } while (value < reject);
        return value % n;
    }
    template<class T> void shuffle(std::vector<T>& values) {
        for (size_t i = values.size(); i > 1; --i)
            std::swap(values[i - 1], values[below(i)]);
    }
    double branch_alpha() {
        const double u = double((*this)() >> 11) / 9007199254740992.0;
        return std::exp2(8.0 * u - 4.0);
    }
private:
    std::array<uint64_t, 512> pool_{};
    size_t offset_ = pool_.size();
};
}
