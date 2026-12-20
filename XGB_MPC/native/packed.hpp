#pragma once
#include <array>
#include <numeric>
#include "arith.hpp"
#include "ckks.hpp"
#include "inputs.hpp"
#include "msg.hpp"

namespace xgb_mpc {
inline std::vector<std::vector<std::string>> encode_histogram_node(
        const CkksBackend& backend, const std::vector<i128>& g, const std::vector<i128>& h,
        int features, int bins, double scale, bool packing) {
    std::vector<std::vector<std::string>> result;
    if (!packing) {
        for (int f = 0; f < features; ++f) {
            std::vector<std::string> row;
            for (int b = 0; b < bins; ++b)
                row.push_back(backend.encrypt_vector({double(g[f*bins+b])/scale, double(h[f*bins+b])/scale}));
            result.push_back(std::move(row));
        }
    } else {
        int slots = backend.slot_count();
        for (int b = 0; b < bins; ++b) {
            std::vector<std::string> blocks;
            for (int first = 0; first < 2*features; first += slots) {
                int count = std::min(slots, 2*features-first);
                std::vector<double> values(count);
                for (int s = 0; s < count; ++s) {
                    int f = (first+s)/2;
                    values[s] = double((first+s)%2 ? h[f*bins+b] : g[f*bins+b])/scale;
                }
                blocks.push_back(backend.encrypt_slots(values));
            }
            result.push_back(std::move(blocks));
        }
    }
    return result;
}

inline std::vector<size_t> inverse_columns(const DenseArray& column, int bins) {
    auto values = column.values<uint64_t>();
    if (values.size() != size_t(bins)) throw std::runtime_error("invalid column permutation");
    std::vector<size_t> inverse(bins, size_t(bins));
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] >= size_t(bins) || inverse[values[i]] != size_t(bins))
            throw std::runtime_error("invalid column permutation");
        inverse[values[i]] = i;
    }
    return inverse;
}

inline std::array<ChildSelection, 2> packed_selection(
        CkksBackend& backend, const ServerHistograms& first, const ServerHistograms& second,
        const std::vector<OwnerState>& owners, int nodes, int bins,
        const std::vector<double>& total_g, const std::vector<double>& total_h,
        double regularizer, SecureRandom& rng, std::vector<std::vector<int>>& orders) {
    const int slots = backend.slot_count(), capacity = slots/2;
    int features = 0;
    for (const auto& owner : owners) features += owner.n_features;
    int candidates = features * (bins-1);
    using CT = Ciphertext<DCRTPoly>;


    std::vector<std::vector<std::vector<std::vector<CT>>>> prefixes(nodes);
    for (int ni = 0; ni < nodes; ++ni) {
        prefixes[ni].resize(owners.size());
        for (size_t pid = 0; pid < owners.size(); ++pid) {
            auto inv0 = inverse_columns(owners[pid].server_col0, bins);
            auto inv1 = inverse_columns(owners[pid].server_col1, bins);
            int blocks = (2*owners[pid].n_features+slots-1)/slots;
            auto& cuts = prefixes[ni][pid];
            cuts.resize(bins-1);
            for (int b = 0; b < bins-1; ++b) {
                for (int block = 0; block < blocks; ++block) {
                    auto a = backend.ciphertext_from_bytes(first.ciphertexts.at(pid).at(ni*bins+inv0[b]).at(block));
                    auto z = backend.ciphertext_from_bytes(second.ciphertexts.at(pid).at(ni*bins+inv1[b]).at(block));
                    auto value = backend.ciphertext_add(a, z);
                    if (b) value = backend.ciphertext_add(value, cuts[b-1][block]);
                    cuts[b].push_back(value);
                }
            }
        }
    }
    std::array<ChildSelection, 2> messages;
    for (int side = 0; side < 2; ++side) {
        messages[side].side = side;
        messages[side].packing = 1;
        messages[side].node_count = nodes;
        messages[side].candidates = candidates;
        messages[side].ciphertexts.resize(nodes);
    }
    orders.resize(nodes);
    for (int ni = 0; ni < nodes; ++ni) {
        auto& order = orders[ni];
        order.resize(candidates);
        std::iota(order.begin(), order.end(), 0);
        rng.shuffle(order);
        std::vector<std::array<double, 2>> alphas(candidates);
        for (auto& pair : alphas) pair = {rng.branch_alpha(), rng.branch_alpha()};
        for (int first = 0; first < candidates; first += capacity) {
            int count = std::min(capacity, candidates-first);
            std::array<CT, 2> output;
            int feature_offset = 0;
            for (size_t pid = 0; pid < owners.size(); ++pid) {
                int width = owners[pid].n_features;
                int blocks = (2*width+slots-1)/slots;
                for (int cut = 0; cut < bins-1; ++cut) {
                    for (int block = 0; block < blocks; ++block) {
                        for (int side = 0; side < 2; ++side) {
                            std::vector<CkksBackend::SlotMapping> entries;
                            for (int j = 0; j < count; ++j) {
                                int original = order[first+j];
                                int local = original/(bins-1)-feature_offset;
                                if (local < 0 || local >= width || original%(bins-1) != cut) continue;
                                int source = 2*local-block*slots;
                                if (source < 0 || source+1 >= slots) continue;
                                double alpha = alphas[first+j][side], sign = side ? -1.0 : 1.0;
                                entries.push_back({source, 2*j, sign*alpha});
                                entries.push_back({source+1, 2*j+1, sign*alpha*alpha});
                            }
                            if (entries.empty()) continue;
                            auto term = backend.linear_transform(prefixes[ni][pid][cut][block], entries);
                            output[side] = output[side] ? backend.ciphertext_add(output[side], term) : term;
                        }
                    }
                }
                feature_offset += width;
            }
            for (int side = 0; side < 2; ++side) {
                std::vector<double> offset(slots, 0.0);
                for (int j = 0; j < count; ++j) {
                    double alpha = alphas[first+j][side];
                    if (side) offset[2*j] = total_g[ni]*alpha;
                    offset[2*j+1] = (regularizer+(side ? total_h[ni] : 0.0))*alpha*alpha;
                }
                if (!output[side]) throw std::runtime_error("empty packed candidate block");
                auto value = backend.ciphertext_add_plain(output[side], offset);
                messages[side].ciphertexts[ni].push_back(backend.ciphertext_serialize(value));
            }
        }
    }
    return messages;
}

inline std::vector<double> decode_child_scores(CkksBackend& backend, const ChildSelection& child,
                                               int expected_side, bool packing) {
    if (child.side != expected_side || (child.packing != uint8_t(packing) && !(packing && child.packing==2)) || !child.node_count || !child.candidates)
        throw std::runtime_error("invalid child selection layout");
    int capacity = packing ? backend.slot_count()/2 : 1;
    size_t blocks = (child.candidates+capacity-1)/capacity;
    std::vector<double> scores;
    if (child.packing==2) {
        size_t pairs=size_t(child.node_count)*child.candidates,needed=(pairs+capacity-1)/capacity;
        if (child.ciphertexts.size()!=1 || child.ciphertexts[0].size()!=needed)
            throw std::runtime_error("invalid whole-layer child blocks");
        for (const auto& bytes:child.ciphertexts[0]) {
            auto values=backend.decrypt(backend.ciphertext_from_bytes(bytes));
            size_t count=std::min<size_t>(capacity,pairs-scores.size());
            for (size_t j=0;j<count;++j) {
                double g=values[2*j],h=values[2*j+1];
                if (!std::isfinite(g) || !std::isfinite(h) || h<=0)
                    throw std::runtime_error("invalid whole-layer masked statistics");
                scores.push_back(g*g/h);
            }
        }
        return scores;
    }
    for (const auto& row : child.ciphertexts) {
        if (row.size() != blocks) throw std::runtime_error("invalid child block count");
        for (size_t block = 0; block < row.size(); ++block) {
            auto values = backend.decrypt(backend.ciphertext_from_bytes(row[block]));
            int count = std::min<size_t>(capacity, child.candidates-block*capacity);
            for (int j = 0; j < count; ++j) {
                double g = values[2*j], denominator = values[2*j+1];
                if (!std::isfinite(g) || !std::isfinite(denominator) || denominator <= 0)
                    throw std::runtime_error("invalid masked child statistics");
                scores.push_back(g*g/denominator);
            }
        }
    }
    return scores;
}
}
