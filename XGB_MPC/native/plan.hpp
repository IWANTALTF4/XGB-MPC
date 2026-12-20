#pragma once
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "codec.hpp"

namespace xgb_mpc {

struct Plan {

    std::string role;
    int party = 0;
    int parties = 0;
    int active_id = 0;


    std::string active_host = "127.0.0.1";
    int active_port = 0;
    std::string server1_host = "127.0.0.1";
    int server1_port = 0;
    std::string server2_host = "127.0.0.1";
    int server2_port = 0;


    int train_rows = 0;
    int test_rows = 0;
    int tree_num = 0;
    int tree_depth = 0;
    int bucket_num = 0;
    int candidate_bins = 0;
    int feature_count = 0;
    double learning_rate = 0.3;
    double lambda_value = 1.0;
    double gamma = 0.0;
    double score_tolerance = 0.01;
    int packing = 1;


    int poly_modulus_degree = 8192;
    int first_mod_size = 60;
    int scale_mod_size = 40;
    int last_mod_size = 60;
    bool direct_selection = true;
    bool bit_packing = true;
    bool layer_packing = false;
    int fraction_bits = 16, mask_bits = 48, multiplicative_depth = 1;

    std::string serialize() const {
        Writer w;
        w.string(role);
        w.u32(party);
        w.u32(parties);
        w.u32(active_id);
        w.string(active_host);
        w.u32(active_port);
        w.string(server1_host);
        w.u32(server1_port);
        w.string(server2_host);
        w.u32(server2_port);
        w.u32(train_rows);
        w.u32(test_rows);
        w.u32(tree_num);
        w.u32(tree_depth);
        w.u32(bucket_num);
        w.u32(candidate_bins);
        w.u32(feature_count);
        w.f64(learning_rate);
        w.f64(lambda_value);
        w.f64(gamma);
        w.f64(score_tolerance);
        w.u32(packing);
        w.u32(poly_modulus_degree);
        w.u32(first_mod_size);
        w.u32(scale_mod_size);
        w.u32(last_mod_size);
        w.u32(direct_selection);
        w.u32(bit_packing);
        w.u32(layer_packing); w.u32(fraction_bits); w.u32(mask_bits); w.u32(multiplicative_depth);
        return w.take();
    }

    static Plan parse(const std::string& data) {
        Reader r(data);
        Plan p;
        p.role = r.string();
        p.party = int(r.u32());
        p.parties = int(r.u32());
        p.active_id = int(r.u32());
        p.active_host = r.string();
        p.active_port = int(r.u32());
        p.server1_host = r.string();
        p.server1_port = int(r.u32());
        p.server2_host = r.string();
        p.server2_port = int(r.u32());
        p.train_rows = int(r.u32());
        p.test_rows = int(r.u32());
        p.tree_num = int(r.u32());
        p.tree_depth = int(r.u32());
        p.bucket_num = int(r.u32());
        p.candidate_bins = int(r.u32());
        p.feature_count = int(r.u32());
        p.learning_rate = r.f64();
        p.lambda_value = r.f64();
        p.gamma = r.f64();
        p.score_tolerance = r.f64();
        p.packing = int(r.u32());
        p.poly_modulus_degree = int(r.u32());
        p.first_mod_size = int(r.u32());
        p.scale_mod_size = int(r.u32());
        p.last_mod_size = int(r.u32());

        p.bit_packing = false;
        if (r.empty()) p.direct_selection = false;
        else {
            auto mode = r.u32();
            if (mode > 1) throw std::runtime_error("invalid selection plan");
            p.direct_selection = mode != 0;
            if (!r.empty()) {
                auto packing = r.u32();
                if (packing>1) throw std::runtime_error("invalid wire packing plan");
                p.bit_packing = packing != 0;
            }
            if (!r.empty()) {
                auto layer=r.u32();
                if (layer>1) throw std::runtime_error("invalid layer layout plan");
                p.layer_packing=layer!=0;
                p.fraction_bits=int(r.u32()); p.mask_bits=int(r.u32()); p.multiplicative_depth=int(r.u32());
                if (p.fraction_bits<16 || p.fraction_bits>24 || p.mask_bits-p.fraction_bits!=32 ||
                    p.multiplicative_depth<1 || p.multiplicative_depth>2)
                    throw std::runtime_error("invalid numeric plan");
            }
            if (!r.empty()) throw std::runtime_error("trailing plan data");
        }
        return p;
    }

    std::vector<int> passive_ids() const {
        std::vector<int> ids;
        for (int i = 0; i < parties; ++i)
            if (i != active_id) ids.push_back(i);
        return ids;
    }

    static std::string owner_identity(int party) { return "owner_" + std::to_string(party); }
};

inline std::string read_file(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open " + path);
    std::fseek(file, 0, SEEK_END);
    long size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    std::string data(size, '\0');
    if (size && std::fread(data.data(), 1, size, file) != size_t(size)) {
        std::fclose(file);
        throw std::runtime_error("cannot read " + path);
    }
    std::fclose(file);
    return data;
}

}
