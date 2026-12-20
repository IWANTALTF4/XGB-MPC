#include "ckks.hpp"
#include "precise_encoding.hpp"
#include <functional>
#include <exception>
#include <numeric>

#include <stdexcept>
#include <sstream>
#include <map>

#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

namespace xgb_mpc {

namespace {

template <class T>
std::string save(const T& value) {
    std::ostringstream stream(std::ios::binary);
    Serial::Serialize(value, stream, SerType::BINARY);
    return stream.str();
}

template <class T>
T load(const std::string& data) {
    T value;
    std::istringstream stream(data, std::ios::binary);
    Serial::Deserialize(value, stream, SerType::BINARY);
    return value;
}

void append_u64(std::string& out, uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(char((value >> (8 * i)) & 0xff));
}

uint64_t read_u64(const std::string& in, size_t& offset) {
    if (offset + 8 > in.size()) throw std::runtime_error("truncated u64");
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value |= uint64_t(uint8_t(in[offset + i])) << (8 * i);
    offset += 8;
    return value;
}

std::string read_field(const std::string& in, size_t& offset) {
    uint64_t length = read_u64(in, offset);
    if (offset + length > in.size()) throw std::runtime_error("truncated field");
    std::string field = in.substr(offset, length);
    offset += length;
    return field;
}

}

CkksBackend::CkksBackend(int poly_modulus_degree, int first_mod_size,
                         int scale_mod_size, int last_mod_size,int multiplicative_depth)
    : poly_modulus_degree_(poly_modulus_degree),
      first_mod_size_(first_mod_size),
      scale_mod_size_(scale_mod_size),
      last_mod_size_(last_mod_size),multiplicative_depth_(multiplicative_depth) {}

void CkksBackend::check_context() const {
    if (context_ == nullptr) throw std::runtime_error("CKKS context not initialized");
}

void CkksBackend::generate_context(bool packing) {
    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetRingDim(poly_modulus_degree_);
    parameters.SetFirstModSize(first_mod_size_);
    parameters.SetScalingModSize(scale_mod_size_);
    parameters.SetMultiplicativeDepth(multiplicative_depth_);
    if (multiplicative_depth_>1) parameters.SetNumLargeDigits(3);


    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetBatchSize(poly_modulus_degree_ / 2);
    parameters.SetSecurityLevel(HEStd_128_classic);
    context_ = GenCryptoContext(parameters);
    context_->Enable(PKE);
    context_->Enable(LEVELEDSHE);
    context_->Enable(ADVANCEDSHE);
    auto keys = context_->KeyGen();
    public_key_ = keys.publicKey;
    secret_key_ = keys.secretKey;
    if (packing) {
        std::vector<int32_t> shifts;
        for (int shift = 1; shift < slot_count(); shift *= 2) {
            shifts.push_back(shift);
            if (shift != slot_count() / 2) shifts.push_back(-shift);
        }
        context_->EvalRotateKeyGen(secret_key_, shifts);
        rotation_keys_ = true;
    }
}

std::vector<double> CkksBackend::tile_values(const std::vector<double>& values) const {
    if (values.empty()) throw std::runtime_error("Cannot tile empty plaintext vector");
    int slots = slot_count();
    if (slots % values.size() != 0)
        throw std::runtime_error("Plaintext length must divide the slot count");
    std::vector<double> tiled;
    tiled.reserve(slots);
    for (int i = 0; i < slots; ++i) tiled.push_back(values[i % values.size()]);
    return tiled;
}

std::string CkksBackend::public_context_bytes() const {
    check_context();
    std::string out;
    std::string context = save(context_);
    std::string key = save(public_key_);
    append_u64(out, context.size());
    out += context;
    append_u64(out, key.size());
    out += key;
    std::ostringstream rotations(std::ios::binary);
    if (rotation_keys_)
        context_->SerializeEvalAutomorphismKey(rotations, SerType::BINARY, public_key_->GetKeyTag());
    std::string serialized = rotations.str();
    append_u64(out, serialized.size());
    out += serialized;
    append_u64(out, 0);
    return out;
}

std::string CkksBackend::secret_context_bytes() const {
    check_context();

    std::string out;
    for (const auto& field : {save(context_), save(public_key_), std::string{}}) {
        append_u64(out, field.size());
        out += field;
    }
    std::string key = save(secret_key_);
    append_u64(out, key.size());
    out += key;
    return out;
}

void CkksBackend::load_context(const std::string& bytes) {
    if (bytes.empty()) throw std::runtime_error("load_context: empty bytes");
    secret_key_.reset();
    rotation_keys_ = false;
    size_t offset = 0;
    std::string context = read_field(bytes, offset);
    std::string key = read_field(bytes, offset);
    if (context.empty() || key.empty()) throw std::runtime_error("load_context: empty context/key field");
    context_ = load<CryptoContext<DCRTPoly>>(context);
    public_key_ = load<PublicKey<DCRTPoly>>(key);
    std::string rotations = read_field(bytes, offset);
    if (!rotations.empty()) {
        std::istringstream stream(rotations, std::ios::binary);
        context_->DeserializeEvalAutomorphismKey(stream, SerType::BINARY);
        rotation_keys_ = true;
    }
    std::string secret = read_field(bytes, offset);
    if (!secret.empty()) {
        secret_key_ = load<PrivateKey<DCRTPoly>>(secret);
    }
    if (offset != bytes.size()) throw std::runtime_error("trailing context bytes");
}

std::string CkksBackend::encrypt_vector(const std::vector<double>& values) const {
    check_context();
    Plaintext plaintext = context_->MakeCKKSPackedPlaintext(tile_values(values));
    return save(context_->Encrypt(public_key_, plaintext));
}

std::string CkksBackend::encrypt_slots(const std::vector<double>& values) const {
    if (values.empty() || values.size() > size_t(slot_count()))
        throw std::invalid_argument("invalid slot vector");
    std::vector<double> padded(slot_count(), 0.0);
    std::copy(values.begin(), values.end(), padded.begin());
    return encrypt_vector(padded);
}

std::string CkksBackend::encrypt_integer_slots(const std::vector<__int128_t>& values,int fraction_bits) const {
    check_context();
    auto plaintext=context_->MakeCKKSPackedPlaintext(std::vector<double>(slot_count(),0.));
    encode_integer_slots(plaintext,values,fraction_bits,poly_modulus_degree_);
    return save(context_->Encrypt(public_key_,plaintext));
}

std::vector<Ciphertext<DCRTPoly>> CkksBackend::linear_transform_many(
        const Ciphertext<DCRTPoly>& ct,const std::vector<std::vector<SlotMapping>>& outputs) const {
    using SparseMask=std::vector<std::pair<int,double>>;
    std::map<int,std::map<size_t,SparseMask>> diagonals;
    const int slots=slot_count();
    for (size_t out=0;out<outputs.size();++out) for (const auto& entry:outputs[out]) {
        if (entry.source<0 || entry.source>=slots || entry.destination<0 || entry.destination>=slots || !std::isfinite(entry.factor))
            throw std::invalid_argument("invalid multi-block linear transform");
        int shift=(entry.source-entry.destination+slots)%slots;
        if (shift>slots/2) shift-=slots;
        diagonals[shift][out].push_back({entry.destination,entry.factor});
    }
    std::vector<int> shifts;
    for (const auto& item:diagonals) shifts.push_back(item.first);
    std::sort(shifts.begin(),shifts.end(),[](int a,int b){return std::abs(a)<std::abs(b);});
    std::map<int,Ciphertext<DCRTPoly>> rotations{{0,ct}};
    const auto& cache=rotations;
    const auto& masks=diagonals;
    const std::function<Ciphertext<DCRTPoly>(int)> rotate=[&](int shift) {
        auto found=cache.find(shift);
        if (found!=cache.end()) return found->second;
        int sign=shift<0 ? -1:1, bit=1;
        while (bit<=std::abs(shift)/2) bit*=2;
        return context_->EvalRotate(rotate(shift-sign*bit),sign*bit);
    };
    std::vector<Ciphertext<DCRTPoly>> result(outputs.size());
    struct Partial {
        Ciphertext<DCRTPoly> rotation;
        std::vector<std::pair<size_t,Ciphertext<DCRTPoly>>> terms;
        std::exception_ptr error;
    };
    for (size_t start=0;start<shifts.size();) {
        const int count=int(std::min<size_t>(start ? 16 : 1,shifts.size()-start));
        std::vector<Partial> batch(count);
        #pragma omp parallel for schedule(dynamic,1) if(count>1)
        for (int index=0;index<count;++index) {
            auto& partial=batch[index];
            try {
                const int shift=shifts[start+index];
                partial.rotation=rotate(shift);
                std::vector<double> mask(slots);
                for (const auto& target:masks.at(shift)) {
                    std::fill(mask.begin(),mask.end(),0.);
                    for (const auto& entry:target.second) mask[entry.first]+=entry.second;
                    partial.terms.emplace_back(target.first,ciphertext_mul_plain(partial.rotation,mask));
                }
            } catch (...) { partial.error=std::current_exception(); }
        }
        for (int index=0;index<count;++index) {
            auto& partial=batch[index];
            if (partial.error) std::rethrow_exception(partial.error);
            if (rotations.size()<512) rotations.emplace(shifts[start+index],std::move(partial.rotation));
            for (auto& term:partial.terms) {
                auto& output=result[term.first];
                output=output ? ciphertext_add(output,term.second):std::move(term.second);
            }
        }
        start+=count;
    }
    return result;
}

Ciphertext<DCRTPoly> CkksBackend::linear_transform(
        const Ciphertext<DCRTPoly>& ct, const std::vector<SlotMapping>& entries) const {


    std::map<int, std::vector<double>> diagonals;
    int slots = slot_count();
    for (const auto& entry : entries) {
        if (entry.source < 0 || entry.source >= slots || entry.destination < 0 || entry.destination >= slots)
            throw std::invalid_argument("invalid linear transform slot");
        int shift = (entry.source - entry.destination + slots) % slots;
        if (shift > slots / 2) shift -= slots;
        auto& mask = diagonals[shift];
        if (mask.empty()) mask.resize(slots, 0.0);
        mask[entry.destination] += entry.factor;
    }
    Ciphertext<DCRTPoly> output;
    for (const auto& item : diagonals) {
        auto rotated = ct;
        int shift = std::abs(item.first);
        int sign = item.first < 0 ? -1 : 1;
        for (int bit = 1; shift; bit *= 2, shift >>= 1)
            if (shift & 1) rotated = context_->EvalRotate(rotated, sign * bit);
        auto term = ciphertext_mul_plain(rotated, item.second);
        output = output ? ciphertext_add(output, term) : term;
    }
    return output;
}

std::vector<double> CkksBackend::decrypt(const Ciphertext<DCRTPoly>& ct) const {
    check_context();
    if (!secret_key_) throw std::runtime_error("public context cannot decrypt");
    Plaintext plaintext;
    context_->Decrypt(secret_key_, ct, &plaintext);
    plaintext->SetLength(slot_count());
    auto complex_values = plaintext->GetCKKSPackedValue();
    std::vector<double> values;
    values.reserve(complex_values.size());
    for (const auto& value : complex_values) values.push_back(value.real());
    return values;
}

Ciphertext<DCRTPoly> CkksBackend::ciphertext_from_bytes(const std::string& data) const {
    check_context();
    return load<Ciphertext<DCRTPoly>>(data);
}

std::string CkksBackend::ciphertext_serialize(const Ciphertext<DCRTPoly>& ct) const {
    return save(ct);
}

Ciphertext<DCRTPoly> CkksBackend::ciphertext_add(const Ciphertext<DCRTPoly>& a,
                                                 const Ciphertext<DCRTPoly>& b) const {
    check_context();
    return context_->EvalAdd(a, b);
}

Ciphertext<DCRTPoly> CkksBackend::ciphertext_sub(const Ciphertext<DCRTPoly>& a,
                                                 const Ciphertext<DCRTPoly>& b) const {
    check_context();
    return context_->EvalSub(a, b);
}

Ciphertext<DCRTPoly> CkksBackend::ciphertext_add_plain(const Ciphertext<DCRTPoly>& ct,
                                                       const std::vector<double>& plain) const {
    check_context();
    Plaintext plaintext = context_->MakeCKKSPackedPlaintext(tile_values(plain));
    return context_->EvalAdd(ct, plaintext);
}

Ciphertext<DCRTPoly> CkksBackend::ciphertext_mul_plain(const Ciphertext<DCRTPoly>& ct,
                                                       const std::vector<double>& plain) const {
    check_context();
    Plaintext plaintext = context_->MakeCKKSPackedPlaintext(tile_values(plain));
    return context_->EvalMult(ct, plaintext);
}

}
