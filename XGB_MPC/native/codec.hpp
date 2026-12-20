#pragma once
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <vector>

namespace xgb_mpc {

inline unsigned index_bits(uint32_t buckets) {
    if (!buckets) throw std::invalid_argument("zero bucket count");
    unsigned width=0;
    for (uint32_t value=buckets-1; value; value>>=1) ++width;
    return width ? width : 1;
}

class Writer {
public:
    void u8(uint8_t v) { data_.push_back(char(v)); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) data_.push_back(char((v >> (8 * i)) & 0xff)); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) data_.push_back(char((v >> (8 * i)) & 0xff)); }
    void i64(int64_t v) { u64(uint64_t(v)); }
    void f64(double v) { uint64_t bits; std::memcpy(&bits, &v, 8); u64(bits); }
    void bytes(const std::string& b) { u64(b.size()); data_ += b; }
    void string(const std::string& s) { bytes(s); }
    void f64s(const std::vector<double>& values) {
        u64(values.size());
        for (double v : values) f64(v);
    }
    void u64s(const std::vector<uint64_t>& values) {
        u64(values.size());
        for (uint64_t v : values) u64(v);
    }


    template<class T>
    void packed(const std::vector<T>& values, unsigned width, uint64_t limit) {
        static_assert(std::is_unsigned<T>::value, "unsigned values required");
        if (!width || width>32 || !limit || limit>(uint64_t(1)<<width) ||
            width>std::numeric_limits<T>::digits)
            throw std::invalid_argument("invalid packed integer width");
        u64(values.size());
        uint64_t buffer=0;
        unsigned filled=0;
        for (T value : values) {
            if (uint64_t(value)>=limit) throw std::invalid_argument("packed integer outside range");
            buffer |= uint64_t(value)<<filled;
            filled += width;
            while (filled>=8) { u8(uint8_t(buffer)); buffer>>=8; filled-=8; }
        }
        if (filled) u8(uint8_t(buffer));
    }
    std::string str() const { return data_; }
    std::string take() { return std::move(data_); }
    size_t size() const { return data_.size(); }

private:
    std::string data_;
};

class Reader {
public:
    explicit Reader(const std::string& data) : data_(data) {}
    explicit Reader(std::string&& data) : owned_(std::move(data)),data_(owned_) {}
    Reader(const Reader&)=delete;
    Reader& operator=(const Reader&)=delete;
    uint8_t u8() { return uint8_t(byte()); }
    uint32_t u32() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= uint32_t(byte()) << (8 * i);
        return v;
    }
    uint64_t u64() {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= uint64_t(byte()) << (8 * i);
        return v;
    }
    int64_t i64() { return int64_t(u64()); }
    double f64() {
        uint64_t bits = u64();
        double v;
        std::memcpy(&v, &bits, 8);
        return v;
    }
    std::string bytes() {
        uint64_t n = u64();
        if (offset_ + n > data_.size()) throw std::runtime_error("truncated bytes field");
        std::string out = data_.substr(offset_, n);
        offset_ += n;
        return out;
    }
    std::string string() { return bytes(); }
    std::string raw(size_t n) {
        if (offset_ + n > data_.size()) throw std::runtime_error("truncated raw field");
        std::string out = data_.substr(offset_, n);
        offset_ += n;
        return out;
    }
    std::vector<double> f64s() {
        uint64_t n = u64();
        std::vector<double> out(n);
        for (auto& v : out) v = f64();
        return out;
    }
    std::vector<uint64_t> u64s() {
        uint64_t n = u64();
        std::vector<uint64_t> out(n);
        for (auto& v : out) v = u64();
        return out;
    }
    bool empty() const { return offset_ >= data_.size(); }
    size_t remaining() const { return data_.size()-offset_; }
    template<class T>
    std::vector<T> packed(unsigned width, uint64_t limit) {
        static_assert(std::is_unsigned<T>::value, "unsigned values required");
        if (!width || width>32 || !limit || limit>(uint64_t(1)<<width) ||
            width>std::numeric_limits<T>::digits)
            throw std::invalid_argument("invalid packed integer width");
        uint64_t count=u64();
        if (count>(std::numeric_limits<uint64_t>::max()-7)/width ||
            (count*width+7)/8>remaining())
            throw std::runtime_error("truncated packed integer array");
        std::vector<T> values(count);
        uint64_t buffer=0, mask=(uint64_t(1)<<width)-1;
        unsigned filled=0;
        for (auto& value : values) {
            while (filled<width) { buffer |= uint64_t(u8())<<filled; filled+=8; }
            uint64_t decoded=buffer&mask;
            if (decoded>=limit) throw std::runtime_error("packed integer outside range");
            value=T(decoded); buffer>>=width; filled-=width;
        }
        if (buffer) throw std::runtime_error("nonzero packed padding bits");
        return values;
    }

private:
    uint8_t byte() {
        if (offset_ >= data_.size()) throw std::runtime_error("truncated input");
        return uint8_t(data_[offset_++]);
    }
    std::string owned_;
    const std::string& data_;
    size_t offset_ = 0;
};

}
