#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <fstream>
#include <limits>

#include "codec.hpp"
#include "plan.hpp"

namespace xgb_mpc {


struct DenseArray {
    std::vector<uint32_t> shape;
    std::string raw;

    size_t rank() const { return shape.size(); }
    size_t elements() const {
        size_t total = 1;
        for (uint32_t dim : shape) total *= dim;
        return total;
    }

    template <class T>
    const T* as() const {
        if (raw.size() != elements() * sizeof(T))
            throw std::runtime_error("array dtype/size mismatch");
        return reinterpret_cast<const T*>(raw.data());
    }


    template <class T>
    std::vector<T> values() const {
        const T* data = as<T>();
        return std::vector<T>(data, data + elements());
    }
};

class InputFile {
public:
    explicit InputFile(const std::string& path) : stream_(path,std::ios::binary) {
        if (!stream_) throw std::runtime_error("cannot open input: "+path);
    }

    uint8_t u8() { char c; read(&c,1); return uint8_t(c); }
    uint32_t u32() { uint32_t v=0; for(int i=0;i<4;++i)v|=uint32_t(u8())<<(8*i); return v; }
    uint64_t u64() { uint64_t v=0; for(int i=0;i<8;++i)v|=uint64_t(u8())<<(8*i); return v; }
    double f64() { auto bits=u64();double v;std::memcpy(&v,&bits,8);return v; }
    std::string bytes() { return raw(u64()); }

    DenseArray array(size_t dtype_size) {
        DenseArray out;
        uint32_t rank = u32();
        if(rank>16) throw std::runtime_error("invalid input array rank");
        out.shape.resize(rank);
        for (auto& dim : out.shape) dim = u32();
        size_t count = 1;
        for (auto dim : out.shape) {
            if(dim && count>std::numeric_limits<size_t>::max()/dim) throw std::runtime_error("input size overflow");
            count *= dim;
        }
        if(dtype_size && count>std::numeric_limits<size_t>::max()/dtype_size) throw std::runtime_error("input dtype size overflow");
        out.raw = raw(count * dtype_size);
        return out;
    }

private:
    std::ifstream stream_;
    void read(char* data,size_t size) {
        if(size && !stream_.read(data,size)) throw std::runtime_error("truncated binary input");
    }
    std::string raw(size_t size) {
        std::string result(size,'\0');read(result.data(),size);return result;
    }
};

struct OwnerInput {
    int party = 0;
    uint32_t n_features = 0, n_samples = 0, n_buckets = 0, n_test = 0;
    DenseArray bucket_a_active;
    DenseArray row_perm0, row_perm1;
    DenseArray server_col0, server_col1;
    DenseArray feature_indices;
    DenseArray bucket_s_s1, index_s1;
    DenseArray col_align0;
    DenseArray bucket_s_s2, index_s2;
    DenseArray col_align1;
    DenseArray thresholds;
    DenseArray x_train;
    DenseArray x_test;

    static OwnerInput parse(int party, const std::string& path) {
        InputFile in(path);
        OwnerInput out;
        out.party = party;
        out.n_features = in.u32();
        out.n_samples = in.u32();
        out.n_buckets = in.u32();
        out.n_test = in.u32();
        out.bucket_a_active = in.array(1);
        out.row_perm0 = in.array(8);
        out.row_perm1 = in.array(8);
        out.server_col0 = in.array(8);
        out.server_col1 = in.array(8);
        out.feature_indices = in.array(8);
        out.bucket_s_s1 = in.array(1);
        out.index_s1 = in.array(4);
        out.col_align0 = in.array(8);
        out.bucket_s_s2 = in.array(1);
        out.index_s2 = in.array(4);
        out.col_align1 = in.array(8);
        out.thresholds = in.array(8);
        out.x_train = in.array(8);
        out.x_test = in.array(8);
        return out;
    }
};

struct OwnerState {
    uint32_t n_features = 0;
    DenseArray bucket_a_active;
    DenseArray row_perm0, row_perm1;
    DenseArray server_col0, server_col1;
    DenseArray feature_indices;
};

struct ActiveInput {
    uint32_t parties = 0, active = 0, n_samples = 0, n_test = 0, n_buckets = 0;
    DenseArray y_train;
    DenseArray y_test;
    uint32_t n_features_active = 0;
    DenseArray thresholds_active;
    DenseArray x_train_active;
    DenseArray x_test_active;
    std::vector<OwnerState> owners;

    DenseArray active_bucket_s_s1, active_index_s1, active_col_align0;
    DenseArray active_bucket_s_s2, active_index_s2, active_col_align1;
    DenseArray targets;

    static ActiveInput parse(int bucket_num, const std::string& path) {
        InputFile in(path);
        ActiveInput out;
        out.n_buckets = bucket_num;
        out.parties = in.u32();
        out.active = in.u32();
        out.n_samples = in.u32();
        out.n_test = in.u32();
        out.y_train = in.array(8);
        out.y_test = in.array(8);
        out.n_features_active = in.u32();
        out.thresholds_active = in.array(8);
        out.x_train_active = in.array(8);
        out.x_test_active = in.array(8);
        for (uint32_t pid = 0; pid < out.parties; ++pid) {
            OwnerState state;
            state.n_features = in.u32();
            state.bucket_a_active = in.array(1);
            state.row_perm0 = in.array(8);
            state.row_perm1 = in.array(8);
            state.server_col0 = in.array(8);
            state.server_col1 = in.array(8);
            state.feature_indices = in.array(8);
            out.owners.push_back(std::move(state));
        }
        out.active_bucket_s_s1 = in.array(1);
        out.active_index_s1 = in.array(4);
        out.active_col_align0 = in.array(8);
        out.active_bucket_s_s2 = in.array(1);
        out.active_index_s2 = in.array(4);
        out.active_col_align1 = in.array(8);
        out.targets = in.array(4);
        return out;
    }
};

}
