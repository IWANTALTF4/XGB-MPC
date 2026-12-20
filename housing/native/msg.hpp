#pragma once
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>

#include "codec.hpp"

namespace xgb_mpc {

enum Op : uint8_t {
    OP_START_TRAINING = 1,
    OP_TREE = 2,
    OP_LAYER = 3,
    OP_TRAINING_DONE = 4,
    OP_STOP = 5,
    OP_PREDICTION_START = 6,
    OP_SPLIT_QUERY = 7,
    OP_PREDICT_QUERY = 8,
    OP_FINISH_TRAINING = 9,
    OP_SERVER_HISTOGRAMS = 10,
    OP_CHILD_SELECTION = 11,
    OP_SELECTION_DONE = 12,
    OP_DONE = 13,
    OP_CHILD_SCORES = 14,
    OP_CONTEXT = 20,
    OP_OWNER_PAYLOAD = 21,
    OP_SERVER_PAYLOAD = 22,
    OP_TARGETS = 23,

    OP_LAYER_BITS = 43,
    OP_SPLIT_RESPONSE_BITS = 47,
    OP_PREDICT_RESPONSE_BITS = 48,
    OP_OWNER_PAYLOAD_BITS = 61,
    OP_SERVER_PAYLOAD_BITS = 62,
    OP_LAYER_ROUTED = 44,
    OP_LAYER_ROUTED_BITS = 45,
    OP_LAYER_HISTOGRAMS = 30,
    OP_TREE_OWNER = 31,
};

inline std::string op_frame(Op op) {
    Writer w;
    w.u8(op);
    return w.take();
}


struct TreeMessage {
    int owner = -1;
    std::vector<std::vector<int64_t>> g1, h1;

    std::string encode() const {
        Writer w;
        w.u8(owner<0 ? OP_TREE:OP_TREE_OWNER);
        if(owner>=0) w.u32(owner);
        w.u32(uint32_t(g1.size()));
        for (size_t owner = 0; owner < g1.size(); ++owner) {
            w.u64(g1[owner].size());
            for (auto v : g1[owner]) w.i64(v);
            w.u64(h1[owner].size());
            for (auto v : h1[owner]) w.i64(v);
        }
        return w.take();
    }

    static TreeMessage decode(const std::string& data) {
        Reader r(data);
        auto op=r.u8();
        if (op != OP_TREE && op != OP_TREE_OWNER) throw std::runtime_error("bad tree op");
        TreeMessage out;
        if(op==OP_TREE_OWNER) out.owner=int(r.u32());
        uint32_t owners = r.u32();
        if(op==OP_TREE_OWNER && owners!=1) throw std::runtime_error("invalid owner shard count");
        out.g1.resize(owners);
        out.h1.resize(owners);
        for (uint32_t owner = 0; owner < owners; ++owner) {
            uint64_t n = r.u64();
            out.g1[owner].resize(n);
            for (auto& v : out.g1[owner]) v = r.i64();
            n = r.u64();
            out.h1[owner].resize(n);
            for (auto& v : out.h1[owner]) v = r.i64();
        }
        return out;
    }
};


struct LayerMessage {
    uint32_t node_count = 0;
    std::vector<std::vector<std::vector<uint8_t>>> deltas;
    std::vector<std::vector<int64_t>> active_g, active_h;
    std::vector<std::vector<uint32_t>> histogram_columns;

    std::string encode(bool bits=true) const {
        Writer w;
        w.u8(histogram_columns.empty() ? (bits ? OP_LAYER_BITS : OP_LAYER) :
                                       (bits ? OP_LAYER_ROUTED_BITS : OP_LAYER_ROUTED));
        w.u32(node_count);
        w.u32(uint32_t(deltas.size()));
        for (size_t owner = 0; owner < deltas.size(); ++owner) {
            for (const auto& delta : deltas[owner]) {
                if (bits) w.packed(delta,1,2);
                else { w.u64(delta.size()); for (auto v : delta) w.u8(v); }
            }
            w.u64(active_g[owner].size());
            for (auto v : active_g[owner]) w.i64(v);
            w.u64(active_h[owner].size());
            for (auto v : active_h[owner]) w.i64(v);
            if (!histogram_columns.empty()) {
                w.u32(histogram_columns.at(owner).size());
                for (auto value:histogram_columns.at(owner)) w.u32(value);
            }
        }
        return w.take();
    }

    static LayerMessage decode(const std::string& data) {
        Reader r(data);
        auto op=r.u8();
        bool routed=op==OP_LAYER_ROUTED || op==OP_LAYER_ROUTED_BITS;
        bool bits=op==OP_LAYER_BITS || op==OP_LAYER_ROUTED_BITS;
        if (op != OP_LAYER && op != OP_LAYER_BITS && !routed) throw std::runtime_error("bad layer op");
        LayerMessage out;
        out.node_count = r.u32();
        uint32_t owners = r.u32();
        out.deltas.resize(owners);
        out.active_g.resize(owners);
        out.active_h.resize(owners);
        if (routed) out.histogram_columns.resize(owners);
        for (uint32_t owner = 0; owner < owners; ++owner) {
            out.deltas[owner].resize(out.node_count);
            for (auto& delta : out.deltas[owner]) {
                if (bits) delta=r.packed<uint8_t>(1,2);
                else {
                    uint64_t n = r.u64();
                    delta.resize(n);
                    for (auto& v : delta) v = r.u8();
                }
            }
            uint64_t n = r.u64();
            out.active_g[owner].resize(n);
            for (auto& v : out.active_g[owner]) v = r.i64();
            n = r.u64();
            out.active_h[owner].resize(n);
            for (auto& v : out.active_h[owner]) v = r.i64();
            if (routed) {
                out.histogram_columns[owner].resize(r.u32());
                for (auto& value:out.histogram_columns[owner]) value=r.u32();
            }
        }
        return out;
    }
};


struct ServerHistograms {
    uint32_t node_count = 0, bucket_num = 0;
    uint8_t packing = 0;
    std::vector<uint32_t> owner_widths;
    bool layer_layout = false;
    std::vector<std::string> layer_ciphertexts;
    std::vector<std::vector<std::vector<std::string>>> ciphertexts;

    std::string encode() const {
        Writer w;
        w.u8(layer_layout ? OP_LAYER_HISTOGRAMS : OP_SERVER_HISTOGRAMS);
        w.u8(packing);
        w.u32(node_count);
        w.u32(bucket_num);
        w.u32(uint32_t(owner_widths.size()));
        for (auto width : owner_widths) w.u32(width);
        if (layer_layout) {
            w.u32(layer_ciphertexts.size());
            for (const auto& ct:layer_ciphertexts) w.bytes(ct);
            return w.take();
        }
        for (const auto& owner_grid : ciphertexts) {
            w.u64(owner_grid.size());
            for (const auto& row : owner_grid) {
                w.u64(row.size());
                for (const auto& ct : row) w.bytes(ct);
            }
        }
        return w.take();
    }

    static ServerHistograms decode(const std::string& data) {
        Reader r(data);
        auto op=r.u8();
        if (op != OP_SERVER_HISTOGRAMS && op != OP_LAYER_HISTOGRAMS) throw std::runtime_error("bad histograms op");
        ServerHistograms out;
        out.layer_layout=op==OP_LAYER_HISTOGRAMS;
        out.packing = r.u8();
        out.node_count = r.u32();
        out.bucket_num = r.u32();
        uint32_t owners = r.u32();
        out.owner_widths.resize(owners);
        for (auto& width : out.owner_widths) width = r.u32();
        if (out.layer_layout) {
            auto count=r.u32();
            if (count>r.remaining()/8) throw std::runtime_error("invalid histogram block count");
            out.layer_ciphertexts.resize(count);
            for (auto& ct:out.layer_ciphertexts) ct=r.bytes();
            if (!r.empty()) throw std::runtime_error("trailing layer histograms");
            return out;
        }
        out.ciphertexts.resize(owners);
        for (auto& owner_grid : out.ciphertexts) {
            uint64_t rows = r.u64();
            owner_grid.resize(rows);
            for (auto& row : owner_grid) {
                uint64_t buckets = r.u64();
                row.resize(buckets);
                for (auto& ct : row) ct = r.bytes();
            }
        }
        return out;
    }
};


struct ChildSelection {
    uint8_t side = 0;
    uint8_t packing = 0;
    uint32_t node_count = 0, candidates = 0;
    std::vector<std::vector<std::string>> ciphertexts;

    std::string encode() const {
        Writer w;
        w.u8(OP_CHILD_SELECTION);
        w.u8(side);
        w.u8(packing);
        w.u32(node_count);
        w.u32(candidates);
        for (const auto& row : ciphertexts) {
            w.u32(uint32_t(row.size()));
            for (const auto& ct : row) w.bytes(ct);
        }
        return w.take();
    }

    static ChildSelection decode(const std::string& data) {
        Reader r(data);
        if (r.u8() != OP_CHILD_SELECTION) throw std::runtime_error("bad child op");
        ChildSelection out;
        out.side = r.u8();
        out.packing = r.u8();
        out.node_count = r.u32();
        out.candidates = r.u32();
        out.ciphertexts.resize(out.packing==2 ? 1 : out.node_count);
        for (auto& row : out.ciphertexts) {
            row.resize(r.u32());
            for (auto& ct : row) ct = r.bytes();
        }
        return out;
    }
};


struct ChildScores {
    uint8_t side = 0;
    uint32_t node_count = 0, candidates = 0;
    std::vector<double> scores;

    void check() const {
        if (side > 1 || !node_count || !candidates || scores.size() != size_t(node_count)*candidates)
            throw std::runtime_error("invalid child score shape");
        for (double value : scores)
            if (!std::isfinite(value) || value < 0) throw std::runtime_error("invalid child score");
    }
    std::string encode() const {
        check();
        Writer w;
        w.u8(OP_CHILD_SCORES); w.u8(side);
        w.u32(node_count); w.u32(candidates);
        for (double score : scores) w.f64(score);
        return w.take();
    }
    static ChildScores decode(const std::string& data) {
        Reader r(data);
        if (r.u8() != OP_CHILD_SCORES) throw std::runtime_error("bad child scores op");
        ChildScores out;
        out.side = r.u8(); out.node_count = r.u32(); out.candidates = r.u32();
        const uint64_t count = uint64_t(out.node_count)*out.candidates;
        if (data.size() < 10 || count != (data.size()-10)/8 || (data.size()-10)%8)
            throw std::runtime_error("invalid child scores length");
        out.scores.resize(count);
        for (auto& score : out.scores) score = r.f64();
        out.check();
        return out;
    }
};


struct SplitQuery {
    struct Item {
        uint32_t node_id, feature, bucket;
    };
    std::vector<Item> queries;

    std::string encode() const {
        Writer w;
        w.u8(OP_SPLIT_QUERY);
        w.u32(uint32_t(queries.size()));
        for (const auto& q : queries) {
            w.u32(q.node_id);
            w.u32(q.feature);
            w.u32(q.bucket);
        }
        return w.take();
    }

    static SplitQuery decode(const std::string& data) {
        Reader r(data);
        if (r.u8() != OP_SPLIT_QUERY) throw std::runtime_error("bad split op");
        SplitQuery out;
        uint32_t n = r.u32();
        out.queries.resize(n);
        for (auto& q : out.queries) {
            q.node_id = r.u32();
            q.feature = r.u32();
            q.bucket = r.u32();
        }
        return out;
    }
};

struct SplitResponse {
    struct Item {
        uint32_t node_id;
        std::vector<uint8_t> mask;
        double threshold;
    };
    std::vector<Item> items;

    std::string encode(bool bits=true) const {
        Writer w;
        w.u8(bits ? OP_SPLIT_RESPONSE_BITS : OP_SPLIT_QUERY);
        w.u32(uint32_t(items.size()));
        for (const auto& item : items) {
            w.u32(item.node_id);
            if (bits) w.packed(item.mask,1,2);
            else { w.u64(item.mask.size()); for (auto v : item.mask) w.u8(v); }
            w.f64(item.threshold);
        }
        return w.take();
    }

    static SplitResponse decode(const std::string& data) {
        Reader r(data);
        auto op=r.u8();
        if (op != OP_SPLIT_QUERY && op != OP_SPLIT_RESPONSE_BITS) throw std::runtime_error("bad split response");
        SplitResponse out;
        uint32_t n = r.u32();
        out.items.resize(n);
        for (auto& item : out.items) {
            item.node_id = r.u32();
            if (op==OP_SPLIT_RESPONSE_BITS) item.mask=r.packed<uint8_t>(1,2);
            else {
                uint64_t size = r.u64();
                item.mask.resize(size);
                for (auto& v : item.mask) v = r.u8();
            }
            item.threshold = r.f64();
        }
        return out;
    }
};

struct PredictResponse {
    std::vector<uint8_t> mask;
    std::string encode(bool bits=true) const {
        Writer w;
        w.u8(bits ? OP_PREDICT_RESPONSE_BITS : OP_PREDICT_QUERY);
        if (bits) w.packed(mask,1,2);
        else { w.u64(mask.size()); for (auto v : mask) w.u8(v); }
        return w.take();
    }
    static PredictResponse decode(const std::string& data) {
        Reader r(data);
        auto op=r.u8();
        PredictResponse out;
        if (op==OP_PREDICT_RESPONSE_BITS) out.mask=r.packed<uint8_t>(1,2);
        else if (op==OP_PREDICT_QUERY) {
            out.mask.resize(r.u64());
            for (auto& v : out.mask) v=r.u8();
        } else throw std::runtime_error("bad predict response");
        if (!r.empty()) throw std::runtime_error("trailing predict response");
        return out;
    }
};


struct PredictQuery {
    std::vector<uint32_t> rows;
    uint32_t feature = 0;
    double threshold = 0;

    std::string encode() const {
        Writer w;
        w.u8(OP_PREDICT_QUERY);
        w.u32(uint32_t(rows.size()));
        for (auto row : rows) w.u32(row);
        w.u32(feature);
        w.f64(threshold);
        return w.take();
    }

    static PredictQuery decode(const std::string& data) {
        Reader r(data);
        if (r.u8() != OP_PREDICT_QUERY) throw std::runtime_error("bad predict op");
        PredictQuery out;
        uint32_t n = r.u32();
        out.rows.resize(n);
        for (auto& row : out.rows) row = r.u32();
        out.feature = r.u32();
        out.threshold = r.f64();
        return out;
    }
};


struct ContextMessage {
    std::string context;

    std::string encode() const {
        Writer w;
        w.u8(OP_CONTEXT);
        w.bytes(context);
        return w.take();
    }
    static ContextMessage decode(const std::string& data) {
        Reader r(data);
        if (r.u8() != OP_CONTEXT) throw std::runtime_error("bad context op");
        ContextMessage out;
        out.context = r.bytes();
        return out;
    }
};


struct TargetsMessage {
    std::vector<std::pair<uint32_t, uint32_t>> targets;

    std::string encode() const {
        Writer w;
        w.u8(OP_TARGETS);
        w.u32(uint32_t(targets.size()));
        for (const auto& t : targets) {
            w.u32(t.first);
            w.u32(t.second);
        }
        return w.take();
    }
    static TargetsMessage decode(const std::string& data) {
        Reader r(data);
        if (r.u8() != OP_TARGETS) throw std::runtime_error("bad targets op");
        TargetsMessage out;
        uint32_t n = r.u32();
        out.targets.resize(n);
        for (auto& t : out.targets) {
            t.first = r.u32();
            t.second = r.u32();
        }
        return out;
    }
};


struct OwnerPayload {
    uint32_t n_features = 0, n_samples = 0, n_buckets = 0;
    std::vector<uint8_t> bucket_a;
    std::vector<uint64_t> row_perm0, row_perm1;
    std::vector<uint64_t> server_col0, server_col1;
    std::vector<uint64_t> feature_indices;

    std::string encode(bool bits=true) const {
        Writer w;
        w.u8(bits ? OP_OWNER_PAYLOAD_BITS : OP_OWNER_PAYLOAD);
        w.u32(n_features);
        w.u32(n_samples);
        w.u32(n_buckets);
        if (bits) w.packed(bucket_a,1,2);
        else { w.u64(bucket_a.size()); for (auto v : bucket_a) w.u8(v); }
        for (auto v : row_perm0) w.u64(v);
        for (auto v : row_perm1) w.u64(v);
        for (auto v : server_col0) w.u64(v);
        for (auto v : server_col1) w.u64(v);
        for (auto v : feature_indices) w.u64(v);
        return w.take();
    }
    static OwnerPayload decode(const std::string& data) {
        Reader r(data);
        auto op=r.u8();
        if (op != OP_OWNER_PAYLOAD && op != OP_OWNER_PAYLOAD_BITS) throw std::runtime_error("bad owner payload");
        OwnerPayload out;
        out.n_features = r.u32();
        out.n_samples = r.u32();
        out.n_buckets = r.u32();
        if (op==OP_OWNER_PAYLOAD_BITS) out.bucket_a=r.packed<uint8_t>(1,2);
        else {
            out.bucket_a.resize(r.u64());
            for (auto& v : out.bucket_a) v = r.u8();
        }
        uint64_t n = out.n_samples;
        out.row_perm0.resize(n);
        for (auto& v : out.row_perm0) v = r.u64();
        out.row_perm1.resize(n);
        for (auto& v : out.row_perm1) v = r.u64();
        n = out.n_buckets;
        out.server_col0.resize(n);
        for (auto& v : out.server_col0) v = r.u64();
        out.server_col1.resize(n);
        for (auto& v : out.server_col1) v = r.u64();
        n = out.n_features;
        out.feature_indices.resize(n);
        for (auto& v : out.feature_indices) v = r.u64();
        return out;
    }
};


struct ServerPayload {
    uint32_t n_features = 0, n_samples = 0, n_buckets = 0;
    std::vector<uint8_t> bucket_s;
    std::vector<uint32_t> index;
    std::vector<uint64_t> column_alignment;

    std::string encode(bool bits=true) const {
        Writer w;
        w.u8(bits ? OP_SERVER_PAYLOAD_BITS : OP_SERVER_PAYLOAD);
        w.u32(n_features);
        w.u32(n_samples);
        w.u32(n_buckets);
        if (bits) {
            w.packed(bucket_s,1,2);
            w.packed(index,index_bits(n_buckets),n_buckets);
        } else {
            w.u64(bucket_s.size()); for (auto v : bucket_s) w.u8(v);
            w.u64(index.size()); for (auto v : index) w.u32(v);
        }
        for (auto v : column_alignment) w.u64(v);
        return w.take();
    }
    static ServerPayload decode(const std::string& data) {
        Reader r(data);
        auto op=r.u8();
        if (op != OP_SERVER_PAYLOAD && op != OP_SERVER_PAYLOAD_BITS) throw std::runtime_error("bad server payload");
        ServerPayload out;
        out.n_features = r.u32();
        out.n_samples = r.u32();
        out.n_buckets = r.u32();
        if (op==OP_SERVER_PAYLOAD_BITS) {
            out.bucket_s=r.packed<uint8_t>(1,2);
            out.index=r.packed<uint32_t>(index_bits(out.n_buckets),out.n_buckets);
        } else {
            out.bucket_s.resize(r.u64()); for (auto& v : out.bucket_s) v=r.u8();
            out.index.resize(r.u64()); for (auto& v : out.index) v=r.u32();
        }
        uint64_t n = out.n_buckets;
        out.column_alignment.resize(n);
        for (auto& v : out.column_alignment) v = r.u64();
        return out;
    }
};

}
