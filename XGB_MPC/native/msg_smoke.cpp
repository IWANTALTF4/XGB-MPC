#include <cstdio>
#include <string>
#include <vector>
#include <limits>

#include "msg.hpp"
#include "plan.hpp"

using namespace xgb_mpc;

static bool codec_checks() {
    bool ok=true;


    for (unsigned width : {1,2,3,4,5,6,7,8,9,15,16,17,31,32}) {
        const uint64_t limit=uint64_t(1)<<width;
        for (size_t n : {0,1,2,7,8,9,31,32,33,257}) {
            std::vector<uint32_t> input(n);
            for (size_t i=0;i<n;++i) input[i]=uint32_t((i*2654435761ull+123)&(limit-1));
            if (n>1) { input[0]=0; input[n-1]=uint32_t(limit-1); }
            std::string expected(8+(n*width+7)/8,'\0');
            for (size_t byte=0;byte<8;++byte) expected[byte]=char(uint64_t(n)>>(8*byte));
            for (size_t i=0;i<n;++i) for (unsigned bit=0;bit<width;++bit)
                if ((uint64_t(input[i])>>bit)&1)
                    expected[8+(i*width+bit)/8] |= char(1<<((i*width+bit)%8));
            Writer w; w.packed(input,width,limit);
            ok &= w.str()==expected;
            Reader r(w.str());
            ok &= r.packed<uint32_t>(width,limit)==input && r.empty();
        }
    }
    ok &= index_bits(2)==1 && index_bits(16)==4 && index_bits(17)==5 &&
          index_bits(31)==5 && index_bits(32)==5 && index_bits(33)==6;
    for (auto invalid : std::vector<std::vector<uint32_t>>{{32},{255}}) {
        try { Writer w; w.packed(invalid,5,32); ok=false; } catch (const std::invalid_argument&) {}
    }
    try { Writer w; w.packed(std::vector<uint8_t>{0,2},1,2); ok=false; } catch (const std::invalid_argument&) {}
    Writer valid; valid.packed(std::vector<uint32_t>{31},5,32);
    auto bad_padding=valid.str(); bad_padding.back() |= char(0x80);
    for (const auto& invalid : {bad_padding,valid.str().substr(0,8),std::string(8,char(0xff))}) {
        try { Reader r(invalid); r.packed<uint32_t>(5,32); ok=false; } catch (const std::runtime_error&) {}
    }
    try { Reader r(valid.str()); r.packed<uint32_t>(5,17); ok=false; } catch (const std::runtime_error&) {}
    Plan plan;
    auto data=plan.serialize();
    auto latest=Plan::parse(data);
    auto old_direct=Plan::parse(data.substr(0,data.size()-20));
    auto old_shamir=Plan::parse(data.substr(0,data.size()-24));
    ok &= latest.bit_packing && latest.direct_selection &&
          !old_direct.bit_packing && old_direct.direct_selection &&
          !old_shamir.bit_packing && !old_shamir.direct_selection;
    plan.layer_packing=true; plan.fraction_bits=24; plan.mask_bits=56; plan.multiplicative_depth=2;
    auto layer_plan=Plan::parse(plan.serialize());
    ok &= layer_plan.layer_packing && layer_plan.fraction_bits==24 && layer_plan.mask_bits==56 && layer_plan.multiplicative_depth==2;
    return ok;
}

int main() {
    bool ok = codec_checks();

    TreeMessage tree;
    tree.g1 = {{1, -2, 3}, {4, 5, -6}};
    tree.h1 = tree.g1;
    auto tree2 = TreeMessage::decode(tree.encode());
    ok &= tree.g1 == tree2.g1 && tree.h1 == tree2.h1;

    LayerMessage layer;
    layer.node_count = 2;
    layer.deltas = {{{1, 0, 1}, {0, 1, 0}}, {{1, 1, 1}, {0, 0, 0}}};
    layer.active_g = {{10, 20, 30}, {40, 50, 60}};
    layer.active_h = layer.active_g;
    auto layer2 = LayerMessage::decode(layer.encode());
    ok &= layer.node_count == layer2.node_count && layer.deltas == layer2.deltas &&
          layer.active_g == layer2.active_g && layer.active_h == layer2.active_h;
    ok &= LayerMessage::decode(layer.encode(false)).deltas==layer.deltas;
    layer.histogram_columns={{2,0,1},{1,2,0}};
    for (bool bits:{true,false}) {
        auto routed=LayerMessage::decode(layer.encode(bits));
        ok &= routed.histogram_columns==layer.histogram_columns && routed.deltas==layer.deltas;
    }

    ServerHistograms hist;
    hist.node_count = 1;
    hist.bucket_num = 3;
    hist.owner_widths = {2, 1};
    hist.ciphertexts = {{{{"a", "b", "c"}, {"d", "e", "f"}}, {{"g", "h", "i"}}}};
    auto hist2 = ServerHistograms::decode(hist.encode());
    ok &= hist.owner_widths == hist2.owner_widths && hist.ciphertexts == hist2.ciphertexts;
    hist.layer_layout=true; hist.layer_ciphertexts={"flat0","flat1"};
    auto flat_hist=ServerHistograms::decode(hist.encode());
    ok &= flat_hist.layer_layout && flat_hist.layer_ciphertexts==hist.layer_ciphertexts;

    ChildSelection child;
    child.side = 1;
    child.node_count = 2;
    child.candidates = 3;
    child.ciphertexts = {{"x", "y", "z"}, {"p", "q", "r"}};
    auto child2 = ChildSelection::decode(child.encode());
    ok &= child.side == child2.side && child.ciphertexts == child2.ciphertexts;
    child.packing=2; child.node_count=3; child.candidates=1000; child.ciphertexts={{"packed0","packed1"}};
    auto flat_child=ChildSelection::decode(child.encode());
    ok &= flat_child.packing==2 && flat_child.node_count==3 && flat_child.ciphertexts==child.ciphertexts;

    ChildScores scores;
    scores.side=1; scores.node_count=2; scores.candidates=3;
    scores.scores={0.,1.,2.,3.,4.,std::ldexp(1.,41)};
    auto scores2=ChildScores::decode(scores.encode());
    ok &= scores2.side==1 && scores2.node_count==2 && scores2.candidates==3 && scores2.scores==scores.scores;
    for (auto invalid : {scores.encode().substr(0,12), scores.encode()+"x"}) {
        try { ChildScores::decode(invalid); ok=false; } catch (const std::runtime_error&) {}
    }
    scores.scores[0]=std::numeric_limits<double>::quiet_NaN();
    try { scores.encode(); ok=false; } catch (const std::runtime_error&) {}

    OwnerPayload owner;
    owner.n_features = 2;
    owner.n_samples = 3;
    owner.n_buckets = 2;
    owner.bucket_a = {1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0};
    owner.row_perm0 = {2, 0, 1};
    owner.row_perm1 = {1, 2, 0};
    owner.server_col0 = {1, 0};
    owner.server_col1 = {0, 1};
    owner.feature_indices = {5, 9};
    auto owner2 = OwnerPayload::decode(owner.encode());
    ok &= owner.bucket_a == owner2.bucket_a && owner.row_perm0 == owner2.row_perm0 &&
          owner.server_col0 == owner2.server_col0 && owner.feature_indices == owner2.feature_indices;
    ok &= OwnerPayload::decode(owner.encode(false)).bucket_a==owner.bucket_a;

    ServerPayload payload;
    payload.n_features = 2;
    payload.n_samples = 3;
    payload.n_buckets = 2;
    payload.bucket_s = {0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0};
    payload.index = {0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1};
    payload.column_alignment = {1, 0};
    auto payload2 = ServerPayload::decode(payload.encode());
    ok &= payload.bucket_s == payload2.bucket_s && payload.index == payload2.index &&
          payload.column_alignment == payload2.column_alignment;
    ok &= ServerPayload::decode(payload.encode(false)).index==payload.index;

    SplitResponse split;
    split.items={{7,{1,0,0,1,1,0,1,1,0},1.25}};
    PredictResponse predict;
    predict.mask=split.items[0].mask;
    for (bool bits : {false,true}) {
        auto restored=SplitResponse::decode(split.encode(bits));
        ok &= restored.items[0].node_id==7 && restored.items[0].mask==predict.mask && restored.items[0].threshold==1.25;
        ok &= PredictResponse::decode(predict.encode(bits)).mask==predict.mask;
    }


    ServerPayload large;
    large.n_features=2; large.n_samples=1024; large.n_buckets=32;
    const size_t n=size_t(large.n_features)*large.n_samples*large.n_buckets;
    large.bucket_s.resize(n); large.index.resize(n); large.column_alignment.resize(32);
    for (size_t i=0;i<n;++i) { large.bucket_s[i]=i%2; large.index[i]=i%32; }
    for (size_t i=0;i<32;++i) large.column_alignment[i]=i;
    const auto raw=large.encode(false), packed=large.encode(true);
    auto restored=ServerPayload::decode(packed);
    ok &= large.bucket_s==restored.bucket_s && large.index==restored.index;
    ok &= raw.size()==327965 && packed.size()==49437;
    std::printf("{\"bins\":32,\"elements_per_tensor\":%zu,\"mask_payload_bytes\":%zu,\"index_payload_bytes\":%zu,\"raw_server_message_bytes\":%zu,\"packed_server_message_bytes\":%zu}\n",
                n,(n+7)/8,(n*5+7)/8,raw.size(),packed.size());

    ContextMessage ctx{"context-bytes"};
    ok &= ContextMessage::decode(ctx.encode()).context == ctx.context;

    TargetsMessage targets{{{0, 1}, {1, 2}, {2, 0}}};
    ok &= TargetsMessage::decode(targets.encode()).targets == targets.targets;

    std::printf("msg smoke %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
