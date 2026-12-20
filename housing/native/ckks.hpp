#pragma once
#include <string>
#include <vector>

#include "openfhe.h"

namespace xgb_mpc {

using namespace lbcrypto;

class CkksBackend {
public:
    struct SlotMapping { int source, destination; double factor; };
    CkksBackend(int poly_modulus_degree, int first_mod_size, int scale_mod_size,
                int last_mod_size, int multiplicative_depth=1);

    void generate_context(bool packing);
    void load_context(const std::string& bytes);

    std::string public_context_bytes() const;
    std::string secret_context_bytes() const;

    std::string encrypt_vector(const std::vector<double>& values) const;
    std::string encrypt_slots(const std::vector<double>& values) const;
    std::string encrypt_integer_slots(const std::vector<__int128_t>& values,int fraction_bits) const;
    std::vector<Ciphertext<DCRTPoly>> linear_transform_many(const Ciphertext<DCRTPoly>& ct,
                                      const std::vector<std::vector<SlotMapping>>& outputs) const;
    Ciphertext<DCRTPoly> linear_transform(const Ciphertext<DCRTPoly>& ct,
                                          const std::vector<SlotMapping>& entries) const;
    std::vector<double> decrypt(const Ciphertext<DCRTPoly>& ct) const;

    Ciphertext<DCRTPoly> ciphertext_from_bytes(const std::string& data) const;
    std::string ciphertext_serialize(const Ciphertext<DCRTPoly>& ct) const;

    Ciphertext<DCRTPoly> ciphertext_add(const Ciphertext<DCRTPoly>& a,
                                        const Ciphertext<DCRTPoly>& b) const;
    Ciphertext<DCRTPoly> ciphertext_sub(const Ciphertext<DCRTPoly>& a,
                                        const Ciphertext<DCRTPoly>& b) const;
    Ciphertext<DCRTPoly> ciphertext_add_plain(const Ciphertext<DCRTPoly>& ct,
                                              const std::vector<double>& plain) const;
    Ciphertext<DCRTPoly> ciphertext_mul_plain(const Ciphertext<DCRTPoly>& ct,
                                              const std::vector<double>& plain) const;

    CryptoContext<DCRTPoly> context() const { return context_; }
    int slot_count() const { return poly_modulus_degree_ / 2; }

private:

    std::vector<double> tile_values(const std::vector<double>& values) const;
    void check_context() const;

    CryptoContext<DCRTPoly> context_;
    PublicKey<DCRTPoly> public_key_;
    PrivateKey<DCRTPoly> secret_key_;
    int poly_modulus_degree_;
    int first_mod_size_;
    int scale_mod_size_;
    int last_mod_size_;
    int multiplicative_depth_;
    bool rotation_keys_ = false;
};

}
