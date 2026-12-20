#include "ckks.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace xgb_mpc;

int main() {
    CkksBackend backend(8192, 60, 40, 60);
    backend.generate_context(true);

    auto encrypted = backend.ciphertext_from_bytes(backend.encrypt_vector({1.0, 2.0}));
    auto summed = backend.ciphertext_add_plain(encrypted, {0.0, 3.0});
    auto values = backend.decrypt(summed);

    bool ok = values.size() == (size_t)backend.slot_count();
    for (int i = 0; ok && i < 4; ++i) {
        double expected = (i % 2 == 0) ? 1.0 : 5.0;
        if (std::fabs(values[i] - expected) > 1e-6) ok = false;
    }


    CkksBackend second(8192, 60, 40, 60);
    second.load_context(backend.secret_context_bytes());
    auto reloaded = second.decrypt(second.ciphertext_from_bytes(backend.ciphertext_serialize(summed)));
    for (int i = 0; ok && i < 4; ++i) {
        if (std::fabs(reloaded[i] - values[i]) > 1e-6) ok = false;
    }

    std::printf("CKKS smoke %s (slots=%d, sample=%.6f,%.6f,%.6f,%.6f)\n",
                ok ? "PASS" : "FAIL", backend.slot_count(),
                values[0], values[1], values[2], values[3]);
    return ok ? 0 : 1;
}
