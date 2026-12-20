#pragma once
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/math/constants/constants.hpp>
#include <map>
#include <vector>
#include "openfhe.h"

namespace xgb_mpc {
using EncodingReal=boost::multiprecision::cpp_bin_float_quad;
struct EncodingComplex {
    EncodingReal re=0,im=0;
    EncodingComplex operator+(const EncodingComplex& b) const {return {re+b.re,im+b.im};}
    EncodingComplex operator-(const EncodingComplex& b) const {return {re-b.re,im-b.im};}
    EncodingComplex operator*(const EncodingComplex& b) const {return {re*b.re-im*b.im,re*b.im+im*b.re};}
};
inline EncodingReal encoding_integer(__int128_t x) {
    bool neg=x<0;
    __uint128_t u=neg ? __uint128_t(-(x+1))+1 : __uint128_t(x);
    EncodingReal result=ldexp(EncodingReal(uint64_t(u>>64)),64)+EncodingReal(uint64_t(u));
    return neg ? -result : result;
}
inline __int128_t encoding_round(const EncodingReal& x) {
    bool neg=x<0;
    EncodingReal rounded=floor((neg ? -x : x)+EncodingReal(.5));
    if (rounded>=ldexp(EncodingReal(1),125)) throw std::runtime_error("CKKS coefficient exceeds encoder range");
    uint64_t high=ldexp(rounded,-64).convert_to<uint64_t>();
    uint64_t low=(rounded-ldexp(EncodingReal(high),64)).convert_to<uint64_t>();
    __int128_t result=__int128_t((__uint128_t(high)<<64)|low);
    return neg ? -result : result;
}
inline void encode_integer_slots(lbcrypto::Plaintext& plaintext,
                                  const std::vector<__int128_t>& input,int fraction_bits,int ring) {
    const size_t slots=ring/2, m=2*ring;
    if (input.size()>slots || fraction_bits<0 || fraction_bits>60)
        throw std::invalid_argument("invalid precise CKKS input");
    static std::map<size_t,std::vector<EncodingComplex>> root_cache;
    auto& roots=root_cache[m];
    if (roots.empty()) {
        roots.resize(m);
        EncodingReal angle=2*boost::math::constants::pi<EncodingReal>()/m;
        EncodingComplex step{cos(angle),sin(angle)};
        roots[0]={1,0};
        for (size_t i=1;i<m;++i) roots[i]=roots[i-1]*step;
    }
    std::vector<size_t> group(slots);
    for (size_t i=0,value=1;i<slots;++i,value=(value*5)%m) group[i]=value;
    std::vector<EncodingComplex> values(slots);
    const EncodingReal factor=ldexp(EncodingReal(plaintext->GetScalingFactor()),-fraction_bits);
    for (size_t i=0;i<input.size();++i) values[i].re=encoding_integer(input[i])*factor;
    for (size_t length=slots;length>=2;length>>=1) {
        size_t half=length/2,q=4*length,gap=m/q;
        for (size_t base=0;base<slots;base+=length) for (size_t j=0;j<half;++j) {
            auto u=values[base+j]+values[base+j+half];
            auto v=(values[base+j]-values[base+j+half])*roots[(q-group[j]%q)*gap];
            values[base+j]=u; values[base+j+half]=v;
        }
    }
    for (size_t i=1,j=0;i<slots;++i) {
        size_t bit=slots>>1;
        for (;j>=bit;bit>>=1) j-=bit;
        j+=bit;
        if (i<j) std::swap(values[i],values[j]);
    }
    std::vector<__int128_t> coefficients(ring);
    for (size_t i=0;i<slots;++i) {
        coefficients[i]=encoding_round(values[i].re/slots);
        coefficients[i+slots]=encoding_round(values[i].im/slots);
    }
    auto& polynomial=plaintext->GetElement<lbcrypto::DCRTPoly>();
    polynomial.SetFormat(Format::COEFFICIENT);
    for (size_t tower=0;tower<polynomial.GetNumOfElements();++tower) {
        auto element=polynomial.GetElementAtIndex(tower);
        uint64_t modulus=element.GetModulus().ConvertToInt();
        lbcrypto::NativeVector encoded(ring,element.GetModulus());
        for (size_t i=0;i<size_t(ring);++i) {
            __int128_t residue=coefficients[i]%__int128_t(modulus);
            if (residue<0) residue+=modulus;
            encoded[i]=lbcrypto::NativeInteger(uint64_t(residue));
        }
        element.SetValues(std::move(encoded),Format::COEFFICIENT);
        polynomial.SetElementAtIndex(tower,std::move(element));
    }
    polynomial.SetFormat(Format::EVALUATION);
}
}
