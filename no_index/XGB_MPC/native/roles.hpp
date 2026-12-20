#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "arith.hpp"
#include "ckks.hpp"
#include "inputs.hpp"
#include "msg.hpp"
#include "plan.hpp"
#include "packed.hpp"
#include <fstream>
#include <iomanip>
#include "selection.hpp"
#include "direct_selection.hpp"
#include "layer_packing.hpp"
#include "wire.hpp"
#include "checkpoints.hpp"

namespace xgb_mpc {

inline int run_handshake(const Plan& plan) {
    if (plan.role == "server1" || plan.role == "server2") {
        bool first = plan.role == "server1";
        Listener listener(first ? plan.server1_host : plan.server2_host,
                          first ? plan.server1_port : plan.server2_port);
        std::set<std::string> expected{"active"};
        for (int pid : plan.passive_ids()) expected.insert(Plan::owner_identity(pid));
        std::vector<Channel> clients;
        while (!expected.empty()) {
            auto ch = listener.accept();
            if (!expected.erase(ch.recv())) throw std::runtime_error("unexpected handshake peer");
            clients.push_back(std::move(ch));
        }
        for (auto& ch : clients) ch.send(op_frame(OP_DONE));
    } else if (plan.role == "owner") {
        auto active = connect(plan.active_host, plan.active_port, Plan::owner_identity(plan.party));
        auto first = connect(plan.server1_host, plan.server1_port, Plan::owner_identity(plan.party));
        auto second = connect(plan.server2_host, plan.server2_port, Plan::owner_identity(plan.party));
        if (first.recv() != op_frame(OP_DONE) || second.recv() != op_frame(OP_DONE) || active.recv() != op_frame(OP_DONE))
            throw std::runtime_error("handshake failed");
        active.send(op_frame(OP_DONE));
    } else {
        Listener listener(plan.active_host, plan.active_port);
        std::set<std::string> expected;
        for (int pid : plan.passive_ids()) expected.insert(Plan::owner_identity(pid));
        std::vector<Channel> owners;
        while (!expected.empty()) {
            auto ch = listener.accept();
            if (!expected.erase(ch.recv())) throw std::runtime_error("unexpected handshake peer");
            owners.push_back(std::move(ch));
        }
        auto first = connect(plan.server1_host, plan.server1_port, "active");
        auto second = connect(plan.server2_host, plan.server2_port, "active");
        if (first.recv() != op_frame(OP_DONE) || second.recv() != op_frame(OP_DONE))
            throw std::runtime_error("helper handshake failed");
        for (auto& ch : owners) ch.send(op_frame(OP_DONE));
        for (auto& ch : owners) if (ch.recv() != op_frame(OP_DONE)) throw std::runtime_error("owner handshake failed");
    }
    return 0;
}

struct TreeNode {
    bool leaf = false;
    double weight = 0.0;
    int owner = -1, feature = -1, bucket = -1;
    double threshold = 0.0;
    int left = -1, right = -1;
};

inline int key_owner_of(const Plan& plan) {
    for (int pid = 0; pid < plan.parties; ++pid)
        if (pid != plan.active_id) return pid;
    return -1;
}

inline std::map<std::string, Channel> accept_any(Listener& listener, std::set<std::string> expected) {
    std::map<std::string, Channel> channels;
    while (!expected.empty()) {
        Channel channel = listener.accept();
        std::string identity = channel.recv();
        if (!expected.count(identity))
            throw std::runtime_error("unexpected identity " + identity);
        expected.erase(identity);
        channels[identity] = std::move(channel);
    }
    return channels;
}

inline std::vector<uint64_t> shuffled_rows(const std::vector<uint64_t>& perm,
                                           const std::vector<uint8_t>& values) {
    std::vector<uint64_t> out(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) out[i] = values[perm[i]];
    return out;
}

inline int run_owner(const Plan& plan, const std::string& inputs_dir) {
    double started = steady_seconds();
    std::string path = inputs_dir + "/owner_" + std::to_string(plan.party) + ".bin";
    OwnerInput in = OwnerInput::parse(plan.party, path);
    std::string identity = Plan::owner_identity(plan.party);
    Channel active = connect(plan.active_host, plan.active_port, identity);
    Channel server1 = connect(plan.server1_host, plan.server1_port, identity);
    Channel server2 = connect(plan.server2_host, plan.server2_port, identity);

    if (plan.party == key_owner_of(plan)) {
        CkksBackend backend(plan.poly_modulus_degree, plan.first_mod_size,
                            plan.scale_mod_size, plan.last_mod_size,plan.multiplicative_depth);
        backend.generate_context(plan.packing != 0);
        ContextMessage ctx;
        ctx.context = backend.public_context_bytes();
        active.send(ctx.encode());
        ctx.context = backend.secret_context_bytes();
        server1.send(ctx.encode());
        server2.send(ctx.encode());
    }

    if (in.index_s1.elements() || in.index_s2.elements()) throw std::runtime_error("unexpected index");

    OwnerPayload payload;
    payload.n_features = in.n_features;
    payload.n_samples = in.n_samples;
    payload.n_buckets = in.n_buckets;
    payload.bucket_a = in.bucket_a_active.values<uint8_t>();
    payload.row_perm0 = in.row_perm0.values<uint64_t>();
    payload.row_perm1 = in.row_perm1.values<uint64_t>();
    payload.server_col0 = in.server_col0.values<uint64_t>();
    payload.server_col1 = in.server_col1.values<uint64_t>();
    payload.feature_indices = in.feature_indices.values<uint64_t>();
    active.send(payload.encode(plan.bit_packing));

    ServerPayload s0, s1;
    s0.n_features = s1.n_features = in.n_features;
    s0.n_samples = s1.n_samples = in.n_samples;
    s0.n_buckets = s1.n_buckets = in.n_buckets;
    s0.bucket_s = in.bucket_s_s1.values<uint8_t>();
    s0.index = in.index_s1.values<uint32_t>();
    s0.column_alignment = in.col_align0.values<uint64_t>();
    s1.bucket_s = in.bucket_s_s2.values<uint8_t>();
    s1.index = in.index_s2.values<uint32_t>();
    s1.column_alignment = in.col_align1.values<uint64_t>();
    server1.send(s0.encode(plan.bit_packing));
    server2.send(s1.encode(plan.bit_packing));


    payload=OwnerPayload{};s0=ServerPayload{};s1=ServerPayload{};
    in.bucket_a_active=DenseArray{};in.bucket_s_s1=DenseArray{};in.index_s1=DenseArray{};
    in.bucket_s_s2=DenseArray{};in.index_s2=DenseArray{};
    in.row_perm0=DenseArray{};in.row_perm1=DenseArray{};

    auto count_sent = [&]() { return active.sent() + server1.sent() + server2.sent(); };
    NativeTreeMeter meter(inputs_dir,"owner_"+std::to_string(plan.party),count_sent);
    uint64_t setup_sent = count_sent(), training_sent = 0;
    double training_cpu_start = 0, training_cpu = 0;
    const double* thresholds = in.thresholds.as<double>();
    const double* x_train = in.x_train.as<double>();
    const double* x_test = in.x_test.as<double>();

    while (true) {
        std::string message = active.recv();
        if (message.empty()) throw std::runtime_error("owner: active disconnected");
        uint8_t op = uint8_t(message[0]);
        if (op == OP_START_TRAINING) { training_cpu_start = cpu_seconds(); continue; }
        if (op == OP_PREDICTION_START) { training_sent = count_sent() - setup_sent; training_cpu = cpu_seconds() - training_cpu_start; continue; }
        if (op == OP_STOP) break;
        if (op == OP_SPLIT_QUERY) {
            SplitQuery query = SplitQuery::decode(message);
            SplitResponse response;
            for (const auto& item : query.queries) {
                double threshold = thresholds[size_t(item.feature) * plan.bucket_num + item.bucket];
                std::vector<uint8_t> mask(in.n_samples);
                for (uint32_t s = 0; s < in.n_samples; ++s)
                    mask[s] = x_train[size_t(s) * in.n_features + item.feature] < threshold ? 1 : 0;
                response.items.push_back({item.node_id, std::move(mask), threshold});
            }
            active.send(response.encode(plan.bit_packing));
            continue;
        }
        if (op == OP_PREDICT_QUERY) {
            PredictQuery query = PredictQuery::decode(message);
            PredictResponse response;
            for (auto row : query.rows)
                response.mask.push_back(x_test[size_t(row) * in.n_features + query.feature] < query.threshold ? 1 : 0);
            active.send(response.encode(plan.bit_packing));
            continue;
        }
        throw std::runtime_error("owner: unknown op " + std::to_string(op));
    }
    FILE* stats = std::fopen((inputs_dir + "/owner_" + std::to_string(plan.party) + ".json").c_str(), "w");
    if (stats) {
        std::fprintf(stats,
            "{\"role\":\"owner_%d\",\"sent_bytes\":%llu,\"received_bytes\":%llu,\"wall_seconds\":%.6f,\"setup_sent_bytes\":%llu,\"training_sent_bytes\":%llu,\"training_cpu_seconds\":%.6f}\n",
            plan.party,
            (unsigned long long)(active.sent() + server1.sent() + server2.sent()),
            (unsigned long long)(active.received() + server1.received() + server2.received()),
            steady_seconds() - started, (unsigned long long)setup_sent, (unsigned long long)training_sent, training_cpu);
        std::fclose(stats);
    }
    std::printf("owner_%d done\n", plan.party);
    return 0;
}

inline int run_server(const Plan& plan, bool is_server1, const std::string& inputs_dir) {
    double started = steady_seconds();
    const std::string& host = is_server1 ? plan.server1_host : plan.server2_host;
    int port = is_server1 ? plan.server1_port : plan.server2_port;
    Listener listener(host, port);
    std::set<std::string> expected{"active"};
    for (int pid : plan.passive_ids()) expected.insert(Plan::owner_identity(pid));
    auto clients = accept_any(listener, expected);
    Channel& active = clients["active"];

    CkksBackend backend(plan.poly_modulus_degree, plan.first_mod_size,
                        plan.scale_mod_size, plan.last_mod_size,plan.multiplicative_depth);
    int key_owner = key_owner_of(plan);
    std::string ctx = ContextMessage::decode(clients[Plan::owner_identity(key_owner)].recv()).context;
    backend.load_context(ctx);

    std::map<int, ServerPayload> owner_data;
    for (int pid = 0; pid < plan.parties; ++pid) {
        Channel& channel = (pid == plan.active_id) ? active : clients[Plan::owner_identity(pid)];
        owner_data[pid] = ServerPayload::decode(channel.recv());
    }
    int feature_count = 0;
    for (const auto& entry : owner_data) feature_count += entry.second.n_features;
    active.send(op_frame(OP_DONE));
    uint64_t setup_sent = 0;
    for (const auto& entry : clients) setup_sent += entry.second.sent();

    double training_cpu_start = 0;
    uint64_t histogram_wire=0,histogram_cts=0,score_wire=0;
    SplitArith arith(plan.fraction_bits,plan.mask_bits);
    std::vector<TreeMessage> tree_shares(plan.parties);
    int next_owner = 0;
    int received_trees = 0;
    NativeTreeMeter meter(inputs_dir,is_server1 ? "server1":"server2",[&] {
        uint64_t total=0;for(const auto& item:clients)total+=item.second.sent();return total;
    });

    while (true) {
        std::string message = active.recv();
        if (message.empty()) throw std::runtime_error("server: active disconnected");
        uint8_t op = uint8_t(message[0]);
        if (op == OP_START_TRAINING) { training_cpu_start = cpu_seconds(); continue; }
        if (op == OP_TREE_OWNER) {
            auto shard = TreeMessage::decode(message);
            size_t width = size_t(owner_data.at(next_owner).n_features) * plan.train_rows * plan.bucket_num;
            if (received_trees >= plan.tree_num || shard.owner != next_owner ||
                shard.g1[0].size() != width || shard.h1[0].size() != width)
                throw std::runtime_error("invalid per-tree feature shares");
            tree_shares[next_owner] = std::move(shard);
            if (++next_owner == plan.parties) {
                next_owner = 0;
                ++received_trees;
            }
            continue;
        }
        if (op == OP_FINISH_TRAINING) {
            if (received_trees != plan.tree_num || next_owner != 0)
                throw std::runtime_error("incomplete per-tree shares");
            active.send(op_frame(OP_DONE));
            uint64_t sent = 0, received = 0;
            for (auto& entry : clients) {
                sent += entry.second.sent();
                received += entry.second.received();
            }
            std::string role = is_server1 ? "server1" : "server2";
            FILE* stats = std::fopen((inputs_dir + "/" + role + ".json").c_str(), "w");
            if (stats) {
                std::fprintf(stats,
                    "{\"role\":\"%s\",\"sent_bytes\":%llu,\"received_bytes\":%llu,\"wall_seconds\":%.6f,\"setup_sent_bytes\":%llu,\"training_sent_bytes\":%llu,\"training_cpu_seconds\":%.6f,\"histogram_wire_bytes\":%llu,\"histogram_ciphertexts\":%llu,\"score_wire_bytes\":%llu}\n",
                    role.c_str(), (unsigned long long)sent, (unsigned long long)received,
                    steady_seconds() - started, (unsigned long long)setup_sent, (unsigned long long)(sent - setup_sent), cpu_seconds()-training_cpu_start,
                    (unsigned long long)histogram_wire,(unsigned long long)histogram_cts,(unsigned long long)score_wire);
                std::fclose(stats);
            }
            std::printf("%s done\n", role.c_str());
            return 0;
        }
        if (op != OP_LAYER && op != OP_LAYER_BITS && op != OP_LAYER_ROUTED && op != OP_LAYER_ROUTED_BITS)
            throw std::runtime_error("server: unexpected op");

        if (!received_trees || next_owner != 0) throw std::runtime_error("missing per-tree shares");
        LayerMessage layer = LayerMessage::decode(message);
        int b = plan.bucket_num;
        ServerHistograms out;
        out.node_count = layer.node_count;
        out.bucket_num = b;
        out.packing = plan.packing;
        out.layer_layout=plan.layer_packing;
        if (plan.layer_packing && layer.histogram_columns.size()!=size_t(plan.parties))
            throw std::runtime_error("missing anonymous histogram routing");
        std::vector<i128> flat(plan.layer_packing ? size_t(2)*layer.node_count*feature_count*b : 0);
        int feature_offset=0;
        for (int pid = 0; pid < plan.parties; ++pid) {
            ServerPayload& sp = owner_data[pid];
            int F = sp.n_features;
            if (plan.layer_packing) check_columns(layer.histogram_columns[pid],b);
            out.owner_widths.push_back(F);
            if (!sp.index.empty()) throw std::runtime_error("unexpected server index");
            std::vector<std::vector<std::string>> grid;
            for (uint32_t node = 0; node < layer.node_count; ++node) {
                std::vector<i128> G(size_t(F) * b), H(size_t(F) * b);
                const auto& shares = tree_shares[pid];
                arith.server_histogram(shares.g1[0], shares.h1[0], sp.bucket_s, layer.deltas[pid][node],
                                       sp.index, F, plan.train_rows, b, G, H, sp.column_alignment.data());
                const int64_t* ag = layer.active_g[pid].data() + size_t(node) * F * b;
                const int64_t* ah = layer.active_h[pid].data() + size_t(node) * F * b;
                for (int r = 0; r < F; ++r) {
                    for (int j = 0; j < b; ++j) {
                        uint32_t col = sp.column_alignment[j];
                        G[size_t(r) * b + j] += ag[size_t(r) * b + col];
                        H[size_t(r) * b + j] += ah[size_t(r) * b + col];
                    }
                }
                if (plan.layer_packing) {
                    for (int f=0;f<F;++f) for (int j=0;j<b;++j) {
                        size_t dest=2*((size_t(node)*feature_count+feature_offset+f)*b+layer.histogram_columns[pid][j]);
                        flat[dest]=G[f*b+j]; flat[dest+1]=H[f*b+j];
                    }
                } else {
                    auto encoded = encode_histogram_node(backend, G, H, F, b, arith.scale, plan.packing);
                    for (auto& row : encoded) grid.push_back(std::move(row));
                }
            }
            out.ciphertexts.push_back(std::move(grid));
            feature_offset+=F;
        }
        if (plan.layer_packing) out.layer_ciphertexts=encrypt_layer_histograms(backend,flat,plan.fraction_bits);
        uint64_t before_histogram=active.sent();
        active.send(out.encode());
        histogram_wire+=active.sent()-before_histogram;
        if (out.layer_layout) histogram_cts+=out.layer_ciphertexts.size();
        else for (const auto& owner:out.ciphertexts) for (const auto& row:owner) histogram_cts+=row.size();

        ChildSelection child = ChildSelection::decode(active.recv());
        auto own_inputs = decode_child_scores(backend, child, is_server1 ? 0 : 1, plan.packing);
        if (plan.direct_selection) {
            ChildScores scores;
            scores.side = is_server1 ? 0 : 1;
            scores.node_count = child.node_count;
            scores.candidates = child.candidates;
            scores.scores = std::move(own_inputs);
            uint64_t before_scores=active.sent();
            active.send(scores.encode());
            score_wire+=active.sent()-before_scores;
            continue;
        }
        int shamir_pid = is_server1 ? 1 : 2;


        active.send(op_frame(OP_SELECTION_DONE));
        run_shamir_selection(plan, shamir_pid, child.node_count, child.candidates, inputs_dir, own_inputs);
    }
}

inline std::vector<std::string> unshuffle_list(const std::vector<std::string>& shuffled,
                                               const std::vector<uint64_t>& perm) {
    std::vector<std::string> restored(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) restored[perm[i]] = shuffled[i];
    return restored;
}

inline int run_active(const Plan& plan, const std::string& inputs_dir) {
    double started = steady_seconds();
    double setup_seconds = 0, training_seconds = 0, prediction_seconds = 0, compile_seconds = 0;
    double compile_cpu = 0, training_cpu_start = 0, training_cpu = 0;
    std::string path = inputs_dir + "/active.bin";
    ActiveInput in = ActiveInput::parse(plan.bucket_num, path);
    std::fprintf(stderr, "active: input parsed\n");

    Listener listener(plan.active_host, plan.active_port);
    std::set<std::string> expected;
    for (int pid : plan.passive_ids()) expected.insert(Plan::owner_identity(pid));
    auto owner_channels = accept_any(listener, expected);
    Channel server1 = connect(plan.server1_host, plan.server1_port, "active");
    Channel server2 = connect(plan.server2_host, plan.server2_port, "active");

    CkksBackend backend(plan.poly_modulus_degree, plan.first_mod_size,
                        plan.scale_mod_size, plan.last_mod_size,plan.multiplicative_depth);
    int key_owner = key_owner_of(plan);
    backend.load_context(ContextMessage::decode(owner_channels[Plan::owner_identity(key_owner)].recv()).context);
    std::fprintf(stderr, "active: context loaded\n");

    SecureRandom rng;
    if (in.targets.elements()) throw std::runtime_error("unexpected targets");
    uint64_t evaluated_nodes = 0;

    std::map<int, OwnerPayload> owner_payloads;
    for (auto& entry : owner_channels) {
        int pid = -1;
        for (int i = 0; i < plan.parties; ++i)
            if (Plan::owner_identity(i) == entry.first) pid = i;
        if (pid < 0) throw std::runtime_error("unknown owner identity");
        owner_payloads[pid] = OwnerPayload::decode(entry.second.recv());

        owner_payloads.erase(pid);
    }


    ServerPayload active_s0, active_s1;
    active_s0.n_features = active_s1.n_features = in.n_features_active;
    active_s0.n_samples = active_s1.n_samples = in.n_samples;
    active_s0.n_buckets = active_s1.n_buckets = in.n_buckets;
    active_s0.bucket_s = in.active_bucket_s_s1.values<uint8_t>();
    active_s0.index = in.active_index_s1.values<uint32_t>();
    active_s0.column_alignment = in.active_col_align0.values<uint64_t>();
    active_s1.bucket_s = in.active_bucket_s_s2.values<uint8_t>();
    active_s1.index = in.active_index_s2.values<uint32_t>();
    active_s1.column_alignment = in.active_col_align1.values<uint64_t>();
    server1.send(active_s0.encode(plan.bit_packing));
    server2.send(active_s1.encode(plan.bit_packing));
    active_s0=ServerPayload{};active_s1=ServerPayload{};
    in.active_bucket_s_s1=DenseArray{};in.active_index_s1=DenseArray{};
    in.active_bucket_s_s2=DenseArray{};in.active_index_s2=DenseArray{};

    if (server1.recv()[0] != OP_DONE || server2.recv()[0] != OP_DONE)
        throw std::runtime_error("servers did not become ready");
    setup_seconds = steady_seconds() - started;

    int feature_count = 0;
    std::vector<std::pair<int, int>> feature_owners;
    for (int pid = 0; pid < plan.parties; ++pid) {
        uint64_t count = in.owners[pid].n_features;
        for (uint64_t f = 0; f < count; ++f) {
            feature_owners.push_back({pid, int(f)});
            ++feature_count;
        }
    }
    int candidate_bins = plan.candidate_bins;
    int candidates = feature_count * candidate_bins;

    SplitArith arith(plan.fraction_bits,plan.mask_bits);
    auto y_train_u8 = in.y_train.values<uint8_t>();
    auto y_test_u8 = in.y_test.values<uint8_t>();
    const double* x_train_active = in.x_train_active.as<double>();
    const double* x_test_active = in.x_test_active.as<double>();
    const double* thresholds_active = in.thresholds_active.as<double>();

    auto count_sent = [&]() {
        uint64_t total = server1.sent() + server2.sent();
        for (const auto& entry : owner_channels) total += entry.second.sent();
        return total;
    };
    uint64_t setup_sent = count_sent(), training_sent = 0;
    std::vector<std::string> meter_peers{"server1","server2"};
    for(int pid:plan.passive_ids())meter_peers.push_back("owner_"+std::to_string(pid));
    NativeTreeMeter meter(inputs_dir,"active",count_sent,meter_peers,true);
    meter.start();
    training_cpu_start = cpu_seconds();
    uint64_t gradient_wire=0,layer_wire=0,candidate_wire=0,query_wire=0;
    for (auto& entry : owner_channels) entry.second.send(op_frame(OP_START_TRAINING));
    server1.send(op_frame(OP_START_TRAINING));
    server2.send(op_frame(OP_START_TRAINING));

    std::vector<double> margins(plan.train_rows, 0.0);
    std::vector<TreeNode> forest;

    double share_wall=0., histogram_wall=0., selection_wall=0., selection_cpu=0.;
    std::vector<int> tree_roots;
    for (int tree = 0; tree < plan.tree_num; ++tree) {
        std::vector<double> g, h;
        SplitArith::gradient_hessian(y_train_u8, margins, g, h);
        std::vector<double> qg(g.size()),qh(h.size());
        for (size_t i=0;i<g.size();++i) { qg[i]=double(arith.encode(g[i]))/arith.scale; qh[i]=double(arith.encode(h[i]))/arith.scale; }
        for (int pid = 0; pid < plan.parties; ++pid) {
            uint64_t before_gradients=server1.sent()+server2.sent();
            const double share_start=steady_seconds();
            TreeMessage msg1,msg2;msg1.owner=msg2.owner=pid;
            const auto& state = in.owners[pid];
            auto p0 = state.row_perm0.values<uint64_t>();
            auto p1 = state.row_perm1.values<uint64_t>();
            const size_t width = size_t(plan.train_rows) * plan.bucket_num;
            const auto* buckets = state.bucket_a_active.as<uint8_t>();
            std::vector<int64_t> s1g(width * state.n_features), s1h(s1g.size()),
                s2g(s1g.size()), s2h(s1g.size());
            std::vector<int64_t> g1, h1, g2, h2;
            for (size_t feature = 0; feature < state.n_features; ++feature) {
                const size_t offset = feature * width;
                arith.gradient_shares(g, h, {}, plan.train_rows, plan.bucket_num, g1, h1, g2, h2, buckets + offset);
                #pragma omp parallel for schedule(static) if(width >= 65536)
                for (int row = 0; row < plan.train_rows; ++row) {
                    for (int column = 0; column < plan.bucket_num; ++column) {
                        size_t dest = offset + size_t(row) * plan.bucket_num + column;
                        size_t first = p0[row] * plan.bucket_num + column;
                        size_t second = p1[row] * plan.bucket_num + column;
                        s1g[dest] = g1[first];
                        s1h[dest] = h1[first];
                        s2g[dest] = g2[second];
                        s2h[dest] = h2[second];
                    }
                }
            }
            msg1.g1.push_back(std::move(s1g));
            msg1.h1.push_back(std::move(s1h));
            msg2.g1.push_back(std::move(s2g));
            msg2.h1.push_back(std::move(s2h));
            std::vector<int64_t>().swap(g1);std::vector<int64_t>().swap(h1);
            std::vector<int64_t>().swap(g2);std::vector<int64_t>().swap(h2);
            share_wall+=steady_seconds()-share_start;
            server1.send(msg1.encode());msg1=TreeMessage{};
            server2.send(msg2.encode());
            gradient_wire+=server1.sent()+server2.sent()-before_gradients;
        }


        std::vector<uint8_t> root_members(plan.train_rows, 1);
        std::vector<int> nodes = {1};
        std::map<int, std::vector<uint8_t>> membership;
        membership[1] = root_members;
        std::map<int, int> node_index;
        int tree_root = int(forest.size());
        tree_roots.push_back(tree_root);

        for (int depth = 0; depth < plan.tree_depth - 1 && !nodes.empty(); ++depth) {
            int node_count = int(nodes.size());
            const double histogram_start=steady_seconds();

            LayerMessage layer0, layer1;
            layer0.node_count = layer1.node_count = node_count;
            std::vector<std::vector<uint32_t>> common_columns;
            if (plan.layer_packing)
                common_columns=route_layer_histograms(in.owners,plan.bucket_num,rng,layer0,layer1);
            std::vector<std::vector<int>> next_nodes;
            for (int pid = 0; pid < plan.parties; ++pid) {
                auto& state = in.owners[pid];
                int F = int(state.n_features);
                auto p0 = state.row_perm0.values<uint64_t>();
                auto p1 = state.row_perm1.values<uint64_t>();
                std::vector<std::vector<uint8_t>> d0, d1;
                std::vector<int64_t> ag0, ah0, ag1, ah1;
                for (int node : nodes) {
                    auto& members = membership[node];
                    std::vector<uint8_t> delta0(plan.train_rows), delta1(plan.train_rows);
                    #pragma omp parallel for schedule(static) if(plan.train_rows >= 32768)
                    for (int s = 0; s < plan.train_rows; ++s) {
                        delta0[s] = members[p0[s]];
                        delta1[s] = members[p1[s]];
                    }
                    d0.push_back(std::move(delta0));
                    d1.push_back(std::move(delta1));
                    std::vector<i128> G(size_t(F) * plan.bucket_num), H(size_t(F) * plan.bucket_num);
                    arith.active_histogram(g, h, state.bucket_a_active.as<uint8_t>(), members,
                                           F, plan.train_rows, plan.bucket_num, G, H);
                    for (size_t k = 0; k < G.size(); ++k) {
                        int64_t rg = arith.random_mask();
                        int64_t rh = arith.random_mask();
                        ag0.push_back(rg);
                        ah0.push_back(rh);
                        ag1.push_back(int64_t(G[k]) - rg);
                        ah1.push_back(int64_t(H[k]) - rh);
                    }
                }
                layer0.deltas.push_back(std::move(d0));
                layer1.deltas.push_back(std::move(d1));
                layer0.active_g.push_back(std::move(ag0));
                layer0.active_h.push_back(std::move(ah0));
                layer1.active_g.push_back(std::move(ag1));
                layer1.active_h.push_back(std::move(ah1));
            }
            histogram_wall+=steady_seconds()-histogram_start;
            uint64_t before_layer=server1.sent()+server2.sent();
            server1.send(layer0.encode(plan.bit_packing));
            server2.send(layer1.encode(plan.bit_packing));
            layer_wire+=server1.sent()+server2.sent()-before_layer;
            evaluated_nodes += node_count;
            std::fprintf(stderr, "active: layer sent depth=%d nodes=%d\n", depth, node_count);
            ServerHistograms enc1 = ServerHistograms::decode(server1.recv());
            std::fprintf(stderr, "active: enc1 received\n");
            ServerHistograms enc2 = ServerHistograms::decode(server2.recv());
            std::fprintf(stderr, "active: enc2 received\n");

            if (enc1.packing != plan.packing || enc2.packing != plan.packing ||
                enc1.node_count != uint32_t(node_count) || enc2.node_count != uint32_t(node_count))
                throw std::runtime_error("histogram layout mismatch");
            std::vector<double> totals_g(node_count, 0.0), totals_h(node_count, 0.0);
            std::vector<double> raw_totals_g(node_count,0.),raw_totals_h(node_count,0.);
            for (int ni = 0; ni < node_count; ++ni) {
                const auto& members = membership.at(nodes[ni]);
                for (int row = 0; row < plan.train_rows; ++row) if (members[row]) {
                    raw_totals_g[ni]+=g[row]; raw_totals_h[ni]+=h[row];
                    totals_g[ni] += plan.layer_packing ? qg[row]:g[row];
                    totals_h[ni] += plan.layer_packing ? qh[row]:h[row];
                }
            }
            std::vector<std::vector<int>> orders(node_count);
            std::vector<std::vector<std::vector<std::string>>> rows_side(2);
            if (plan.layer_packing) {
                const double selection_start=steady_seconds(), cpu_start=cpu_seconds();
                auto packed=layer_selection(backend,enc1,enc2,in.owners,common_columns,node_count,
                    plan.bucket_num,totals_g,totals_h,plan.lambda_value,rng,orders);
                selection_wall+=steady_seconds()-selection_start;
                selection_cpu+=cpu_seconds()-cpu_start;
                rows_side[0]=std::move(packed[0].ciphertexts);
                rows_side[1]=std::move(packed[1].ciphertexts);
            } else if (plan.packing) {
                auto packed = packed_selection(backend, enc1, enc2, in.owners, node_count,
                    plan.bucket_num, totals_g, totals_h, plan.lambda_value, rng, orders);
                rows_side[0] = std::move(packed[0].ciphertexts);
                rows_side[1] = std::move(packed[1].ciphertexts);
            } else {
                rows_side[0].resize(node_count); rows_side[1].resize(node_count);

            std::vector<std::vector<std::string>> prefixes(node_count);
            int flat = 0;
            for (int pid = 0; pid < plan.parties; ++pid) {
                int F = int(in.owners[pid].n_features);
                auto sc0 = in.owners[pid].server_col0.values<uint64_t>();
                auto sc1 = in.owners[pid].server_col1.values<uint64_t>();
                for (int ni = 0; ni < node_count; ++ni) {
                    int node = nodes[ni];
                    auto& members = membership[node];
                    double tg = 0, th = 0;
                    for (int s = 0; s < plan.train_rows; ++s)
                        if (members[s]) {
                            tg += g[s];
                            th += h[s];
                        }
                    totals_g[ni] = tg;
                    totals_h[ni] = th;
                    for (int r = 0; r < F; ++r) {
                        int row = ni * F + r;
                        auto first = unshuffle_list(enc1.ciphertexts[pid][row], sc0);
                        auto second = unshuffle_list(enc2.ciphertexts[pid][row], sc1);
                        std::string previous;
                        for (int bucket = 0; bucket < plan.bucket_num; ++bucket) {
                            auto ct = backend.ciphertext_add(
                                backend.ciphertext_from_bytes(first[bucket]),
                                backend.ciphertext_from_bytes(second[bucket]));
                            if (!previous.empty())
                                ct = backend.ciphertext_add(ct, backend.ciphertext_from_bytes(previous));
                            if (bucket < candidate_bins)
                                prefixes[ni].push_back(backend.ciphertext_serialize(ct));
                            previous = backend.ciphertext_serialize(ct);
                        }
                    }
                }
            }


            for (int ni = 0; ni < node_count; ++ni) {
                std::vector<int> order(candidates);
                for (int j = 0; j < candidates; ++j) order[j] = j;
                rng.shuffle(order);
                orders[ni] = order;
                auto total_ct = backend.ciphertext_from_bytes(
                    backend.encrypt_vector({totals_g[ni], totals_h[ni]}));
                for (int anonymous = 0; anonymous < candidates; ++anonymous) {
                    int original = order[anonymous];
                    auto left = backend.ciphertext_from_bytes(prefixes[ni][original]);
                    auto right = backend.ciphertext_sub(total_ct, left);
                    for (int side = 0; side < 2; ++side) {
                        double alpha = rng.branch_alpha();
                        auto value = side == 0 ? left : right;
                        value = backend.ciphertext_add_plain(value, {0.0, plan.lambda_value});
                        value = backend.ciphertext_mul_plain(value, {alpha, alpha * alpha});
                        rows_side[side][ni].push_back(backend.ciphertext_serialize(value));
                    }
                }
            }
            }
            if (!plan.direct_selection) {
                double compile_started = steady_seconds();
                double compile_cpu_started = cpu_seconds();
                ensure_selection_schedule(node_count, candidates, inputs_dir);
                compile_seconds += steady_seconds() - compile_started;
                compile_cpu += cpu_seconds() - compile_cpu_started;
            }
            ChildSelection child0, child1;
            child0.side = 0;
            child0.packing = plan.layer_packing ? 2:plan.packing;
            child0.node_count = node_count;
            child0.candidates = candidates;
            child0.ciphertexts = rows_side[0];
            child1.side = 1;
            child1.packing = plan.layer_packing ? 2:plan.packing;
            child1.node_count = node_count;
            child1.candidates = candidates;
            child1.ciphertexts = rows_side[1];
            uint64_t before_candidates=server1.sent()+server2.sent();
            server1.send(child0.encode());
            server2.send(child1.encode());
            candidate_wire+=server1.sent()+server2.sent()-before_candidates;
            std::fprintf(stderr,"LAYER_LAYOUT nodes=%d histogram_cts_per_server=%zu child_cts_per_side=%zu\n",
                         node_count,enc1.layer_ciphertexts.size(),child0.ciphertexts.size()==1 ? child0.ciphertexts[0].size():child0.ciphertexts.size());

            std::vector<double> thresholds(node_count);
            for (int ni = 0; ni < node_count; ++ni)
                thresholds[ni] = totals_g[ni] * totals_g[ni] / (totals_h[ni] + plan.lambda_value) +
                                 2 * plan.gamma + plan.score_tolerance;
            std::vector<int> positions;
            if (plan.direct_selection) {
                auto left = ChildScores::decode(server1.recv());
                auto right = ChildScores::decode(server2.recv());
                if (left.side != 0 || right.side != 1 || left.node_count != uint32_t(node_count) ||
                    right.node_count != uint32_t(node_count) || left.candidates != uint32_t(candidates) ||
                    right.candidates != uint32_t(candidates))
                    throw std::runtime_error("child score response layout mismatch");
                positions = select_direct_scores(left.scores, right.scores, thresholds, node_count, candidates);
            } else {

                if (server1.recv()[0] != OP_SELECTION_DONE || server2.recv()[0] != OP_SELECTION_DONE)
                    throw std::runtime_error("helpers did not finish selection");
                positions = run_shamir_selection(plan, 0, node_count, candidates, inputs_dir, thresholds);
            }
            for (int ni = 0; ni < node_count; ++ni) {
                if (positions[ni] >= 0) positions[ni] = orders[ni][positions[ni]];
            }


            std::vector<int> next;
            for (int ni = 0; ni < node_count; ++ni) {
                int node = nodes[ni];
                int position = positions[ni];
                if (position < 0) {

                    double tg = raw_totals_g[ni], th = raw_totals_h[ni];
                    TreeNode leaf;
                    leaf.leaf = true;
                    leaf.weight = -plan.learning_rate * tg / (th + plan.lambda_value);
                    node_index[node] = int(forest.size());
                    forest.push_back(leaf);
                    continue;
                }
                int original = position;
                int feature_position = original / candidate_bins;
                int bucket = original % candidate_bins;
                int owner = feature_owners[feature_position].first;
                int local_feature = feature_owners[feature_position].second;
                std::vector<uint8_t> mask;
                double threshold = 0;
                if (owner == plan.active_id) {
                    threshold = thresholds_active[size_t(local_feature) * plan.bucket_num + bucket];
                    mask.assign(plan.train_rows, 0);
                    for (int s = 0; s < plan.train_rows; ++s)
                        mask[s] = x_train_active[size_t(s) * in.n_features_active + local_feature] < threshold ? 1 : 0;
                } else {
                    SplitQuery query;
                    query.queries.push_back({uint32_t(node), uint32_t(local_feature), uint32_t(bucket)});
                    Channel& ch = owner_channels[Plan::owner_identity(owner)];
                    uint64_t before_query=ch.sent();
                    ch.send(query.encode());
                    query_wire+=ch.sent()-before_query;
                    SplitResponse response = SplitResponse::decode(ch.recv());
                    threshold = response.items[0].threshold;
                    mask = response.items[0].mask;
                }
                auto& members = membership[node];
                std::vector<uint8_t> left_members(plan.train_rows), right_members(plan.train_rows);
                for (int s = 0; s < plan.train_rows; ++s) {
                    left_members[s] = members[s] & mask[s];
                    right_members[s] = members[s] & (1 - mask[s]);
                }
                if (std::none_of(left_members.begin(), left_members.end(), [](uint8_t v){return v != 0;}) ||
                    std::none_of(right_members.begin(), right_members.end(), [](uint8_t v){return v != 0;}))
                    throw std::runtime_error("CKKS selected an empty child partition");
                TreeNode internal;
                internal.leaf = false;
                internal.owner = owner;
                internal.feature = local_feature;
                internal.bucket = bucket;
                internal.threshold = threshold;

                std::fprintf(stderr, "SPLIT node=%d owner=%d feature=%d bucket=%d threshold=%.6f\n",
                             node, owner, local_feature, bucket, threshold);
                node_index[node] = int(forest.size());
                forest.push_back(internal);
                membership[2 * node] = left_members;
                membership[2 * node + 1] = right_members;
                next.push_back(2 * node);
                next.push_back(2 * node + 1);
            }
            nodes = next;
        }

        for (int node : nodes) {
            auto& members = membership[node];
            double tg = 0, th = 0;
            for (int s = 0; s < plan.train_rows; ++s)
                if (members[s]) {
                    tg += g[s];
                    th += h[s];
                }
            TreeNode leaf;
            leaf.leaf = true;
            leaf.weight = -plan.learning_rate * tg / (th + plan.lambda_value);
            node_index[node] = int(forest.size());
            forest.push_back(leaf);
        }

        for (const auto& entry : node_index) {
            auto& current = forest.at(entry.second);
            if (!current.leaf) {
                current.left = node_index.at(2 * entry.first);
                current.right = node_index.at(2 * entry.first + 1);
            }
        }

        for (auto& entry : node_index) {
            int node = entry.first;
            int idx = entry.second;
            if (idx >= tree_root && forest[idx].leaf) {
                auto& members = membership[node];
                for (int s = 0; s < plan.train_rows; ++s)
                    if (members[s]) margins[s] += forest[idx].weight;
            }
        }
        meter.record(tree+1);
        std::printf("XGB_MPC native tree %d/%d\n", tree + 1, plan.tree_num);
    }

    server1.send(op_frame(OP_FINISH_TRAINING));
    server2.send(op_frame(OP_FINISH_TRAINING));
    if (server1.recv()[0] != OP_DONE || server2.recv()[0] != OP_DONE)
        throw std::runtime_error("servers did not finish training");
    training_seconds = steady_seconds() - started - setup_seconds;
    training_cpu = cpu_seconds() - training_cpu_start - compile_cpu;
    training_sent = count_sent() - setup_sent;
    for (auto& entry : owner_channels) entry.second.send(op_frame(OP_PREDICTION_START));


    std::vector<double> test_margins(plan.test_rows, 0.0);
    for (int root : tree_roots) {
        std::vector<std::pair<int, std::vector<uint32_t>>> pending;
        std::vector<uint32_t> all_rows(plan.test_rows);
        std::iota(all_rows.begin(), all_rows.end(), 0);
        pending.push_back({root, std::move(all_rows)});
        while (!pending.empty()) {
            auto item = std::move(pending.back()); pending.pop_back();
            const auto& node = forest.at(item.first);
            const auto& rows = item.second;
            if (rows.empty()) continue;
            if (node.leaf) {
                for (auto row : rows) test_margins[row] += node.weight;
                continue;
            }
            std::vector<uint8_t> mask;
            if (node.owner == plan.active_id) {
                for (auto row : rows) mask.push_back(
                    x_test_active[size_t(row)*in.n_features_active+node.feature] < node.threshold);
            } else {
                PredictQuery query;
                query.rows = rows; query.feature = node.feature; query.threshold = node.threshold;
                auto& ch = owner_channels.at(Plan::owner_identity(node.owner));
                ch.send(query.encode());
                auto reply = PredictResponse::decode(ch.recv());
                if (reply.mask.size() != rows.size())
                    throw std::runtime_error("bad predict response");
                mask = std::move(reply.mask);
            }
            std::vector<uint32_t> left, right;
            for (size_t i = 0; i < rows.size(); ++i)
                (mask[i] ? left : right).push_back(rows[i]);
            pending.push_back({node.left, std::move(left)});
            pending.push_back({node.right, std::move(right)});
        }
    }
    for (auto& entry : owner_channels) entry.second.send(op_frame(OP_STOP));
    prediction_seconds = steady_seconds() - started - setup_seconds - training_seconds;

    std::ofstream model(inputs_dir + "/model.json");
    model << std::setprecision(17) << "{\"roots\":[";
    for (size_t i = 0; i < tree_roots.size(); ++i) model << (i ? "," : "") << tree_roots[i];
    model << "],\"nodes\":[";
    for (size_t i = 0; i < forest.size(); ++i) {
        const auto& node = forest[i];
        int global_feature = node.leaf ? -1 : int(in.owners.at(node.owner).feature_indices.values<uint64_t>().at(node.feature));
        model << (i ? "," : "") << "{\"leaf\":" << (node.leaf ? "true" : "false")
              << ",\"weight\":" << node.weight << ",\"owner\":" << node.owner
              << ",\"feature\":" << node.feature << ",\"global_feature\":" << global_feature
              << ",\"bucket\":" << node.bucket << ",\"threshold\":" << node.threshold
              << ",\"left\":" << node.left << ",\"right\":" << node.right << '}';
    }
    model << "],\"train_margins\":[";
    for (size_t i = 0; i < margins.size(); ++i) model << (i ? "," : "") << margins[i];
    model << "]}\n";
    if (!model) throw std::runtime_error("cannot write model");
    FILE* predictions = std::fopen((inputs_dir + "/predictions.csv").c_str(), "w");
    if (predictions) {
        std::fprintf(predictions, "row,label,probability\n");
        for (int row = 0; row < plan.test_rows; ++row) {
            double probability = SplitArith::sigmoid(test_margins[row]);
            std::fprintf(predictions, "%d,%d,%.12f\n", row, y_test_u8[row], probability);
        }
        std::fclose(predictions);
    }
    uint64_t sent = 0, received = 0;
    for (auto& entry : owner_channels) {
        sent += entry.second.sent();
        received += entry.second.received();
    }
    sent += server1.sent() + server2.sent();
    received += server1.received() + server2.received();
    FILE* stats = std::fopen((inputs_dir + "/active.json").c_str(), "w");
    if (stats) {
        std::fprintf(stats,
            "{\"role\":\"active\",\"sent_bytes\":%llu,\"received_bytes\":%llu,"
            "\"evaluated_nodes\":%llu,\"share_prepare_seconds\":%.6f,\"layer_prepare_seconds\":%.6f,\"layer_selection_seconds\":%.6f,\"layer_selection_cpu_seconds\":%.6f,"
            "\"setup_seconds\":%.6f,\"training_seconds\":%.6f,\"prediction_seconds\":%.6f,\"selection_compile_seconds\":%.6f,\"setup_sent_bytes\":%llu,\"training_sent_bytes\":%llu,\"training_cpu_seconds\":%.6f,\"selection_compile_cpu_seconds\":%.6f,\"gradient_share_wire_bytes\":%llu,\"layer_input_wire_bytes\":%llu,\"candidate_ciphertext_wire_bytes\":%llu,\"split_query_wire_bytes\":%llu}\n",
            (unsigned long long)sent, (unsigned long long)received,
            (unsigned long long)evaluated_nodes, share_wall, histogram_wall, selection_wall, selection_cpu,
            setup_seconds, training_seconds, prediction_seconds, compile_seconds,
            (unsigned long long)setup_sent, (unsigned long long)training_sent, training_cpu, compile_cpu,
            (unsigned long long)gradient_wire,(unsigned long long)layer_wire,(unsigned long long)candidate_wire,(unsigned long long)query_wire);
        std::fclose(stats);
    }
    std::printf("XGB_MPC native active done; first margins:");
    for (int row = 0; row < std::min(plan.test_rows, 5); ++row)
        std::printf(" %.4f", test_margins[row]);
    std::printf("\n");
    return 0;
}

}
