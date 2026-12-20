#pragma once
#include "packed.hpp"

namespace xgb_mpc {
inline void check_columns(const std::vector<uint32_t>& values,int bins) {
    if (values.size()!=size_t(bins)) throw std::runtime_error("invalid histogram routing shape");
    std::vector<bool> seen(bins,false);
    for (auto value:values) {
        if (value>=uint32_t(bins) || seen[value]) throw std::runtime_error("histogram routing is not a permutation");
        seen[value]=true;
    }
}

inline std::vector<std::vector<uint32_t>> route_layer_histograms(
        const std::vector<OwnerState>& owners,int bins,SecureRandom& rng,
        LayerMessage& first,LayerMessage& second) {
    std::vector<std::vector<uint32_t>> common(owners.size());
    first.histogram_columns.resize(owners.size()); second.histogram_columns.resize(owners.size());
    for (size_t pid=0;pid<owners.size();++pid) {
        auto& permutation=common[pid];
        permutation.resize(bins); std::iota(permutation.begin(),permutation.end(),0);
        rng.shuffle(permutation);
        auto a=owners[pid].server_col0.values<uint64_t>();
        auto b=owners[pid].server_col1.values<uint64_t>();
        first.histogram_columns[pid].resize(bins); second.histogram_columns[pid].resize(bins);
        for (int j=0;j<bins;++j) {
            first.histogram_columns[pid][j]=permutation.at(a.at(j));
            second.histogram_columns[pid][j]=permutation.at(b.at(j));
        }
    }
    return common;
}

inline std::vector<std::string> encrypt_layer_histograms(const CkksBackend& backend,
        const std::vector<i128>& flat,int fraction_bits) {
    const size_t slots=backend.slot_count();
    std::vector<std::string> blocks;
    for (size_t start=0;start<flat.size();start+=slots) {
        auto end=std::min(flat.size(),start+slots);
        blocks.push_back(backend.encrypt_integer_slots(std::vector<i128>(flat.begin()+start,flat.begin()+end),fraction_bits));
    }
    return blocks;
}

inline std::array<ChildSelection,2> layer_selection(
        CkksBackend& backend,const ServerHistograms& first,const ServerHistograms& second,
        const std::vector<OwnerState>& owners,const std::vector<std::vector<uint32_t>>& columns,
        int nodes,int bins,const std::vector<double>& total_g,const std::vector<double>& total_h,
        double regularizer,SecureRandom& rng,std::vector<std::vector<int>>& orders) {
    int features=0;
    std::vector<size_t> feature_owner;
    if (columns.size()!=owners.size()) throw std::runtime_error("missing common histogram routing");
    for (size_t pid=0;pid<owners.size();++pid) {
        check_columns(columns[pid],bins);
        if (first.owner_widths.at(pid)!=owners[pid].n_features || second.owner_widths.at(pid)!=owners[pid].n_features)
            throw std::runtime_error("histogram feature layout mismatch");
        for (size_t f=0;f<owners[pid].n_features;++f) feature_owner.push_back(pid);
        features+=owners[pid].n_features;
    }
    const size_t slots=backend.slot_count(),capacity=slots/2;
    const int candidates=features*(bins-1);
    const size_t histogram_values=size_t(2)*nodes*features*bins;
    const size_t input_blocks=(histogram_values+slots-1)/slots;
    const size_t pairs=size_t(nodes)*candidates,output_blocks=(pairs+capacity-1)/capacity;
    if (!first.layer_layout || !second.layer_layout || first.layer_ciphertexts.size()!=input_blocks ||
        second.layer_ciphertexts.size()!=input_blocks || total_g.size()!=size_t(nodes) || total_h.size()!=size_t(nodes))
        throw std::runtime_error("invalid whole-layer histogram shape");
    std::vector<Ciphertext<DCRTPoly>> merged(input_blocks);
    for (size_t block=0;block<input_blocks;++block)
        merged[block]=backend.ciphertext_add(backend.ciphertext_from_bytes(first.layer_ciphertexts[block]),
                                          backend.ciphertext_from_bytes(second.layer_ciphertexts[block]));

    using Mapping=CkksBackend::SlotMapping;
    std::vector<std::vector<std::vector<Mapping>>> maps(input_blocks,
        std::vector<std::vector<Mapping>>(2*output_blocks));
    std::vector<std::vector<double>> offsets(2*output_blocks,std::vector<double>(slots,0.));
    orders.resize(nodes);
    for (int node=0;node<nodes;++node) {
        auto& order=orders[node]; order.resize(candidates); std::iota(order.begin(),order.end(),0); rng.shuffle(order);
        for (int anon=0;anon<candidates;++anon) {
            int original=order[anon],feature=original/(bins-1),cut=original%(bins-1);
            size_t position=size_t(node)*candidates+anon,dest_block=position/capacity,dest=2*(position%capacity);
            for (int side=0;side<2;++side) {
                const double alpha=rng.branch_alpha(),sign=side ? -1.:1.;
                const size_t target=side*output_blocks+dest_block;
                for (int b=0;b<=cut;++b) {
                    size_t source_pair=(size_t(node)*features+feature)*bins+columns[feature_owner[feature]][b];
                    size_t source=2*source_pair,source_block=source/slots,slot=source%slots;
                    maps[source_block][target].push_back({int(slot),int(dest),sign*alpha});
                    maps[source_block][target].push_back({int(slot+1),int(dest+1),sign*alpha*alpha});
                }
                offsets[target][dest]=side ? total_g[node]*alpha : 0.;
                offsets[target][dest+1]=(regularizer+(side ? total_h[node]:0.))*alpha*alpha;
            }
        }
    }
    std::vector<Ciphertext<DCRTPoly>> outputs(2*output_blocks);
    for (size_t source=0;source<input_blocks;++source) {
        auto terms=backend.linear_transform_many(merged[source],maps[source]);
        for (size_t target=0;target<outputs.size();++target) if (terms[target])
            outputs[target]=outputs[target] ? backend.ciphertext_add(outputs[target],terms[target]):terms[target];
    }
    std::array<ChildSelection,2> messages;
    for (int side=0;side<2;++side) {
        auto& message=messages[side]; message.side=side; message.packing=2;
        message.node_count=nodes; message.candidates=candidates; message.ciphertexts.resize(1);
        for (size_t block=0;block<output_blocks;++block) {
            const size_t target=side*output_blocks+block;
            if (!outputs[target]) throw std::runtime_error("empty routed candidate output");
            auto value=backend.ciphertext_add_plain(outputs[target],offsets[target]);
            message.ciphertexts[0].push_back(backend.ciphertext_serialize(value));
        }
    }
    return messages;
}
}
