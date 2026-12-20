#include <iostream>
#include <cmath>
#include <chrono>
#include <ctime>
#include "layer_packing.hpp"
using namespace xgb_mpc;
static DenseArray column_array(const std::vector<uint64_t>& values) {
    DenseArray result; result.shape={uint32_t(values.size())};
    result.raw.assign(reinterpret_cast<const char*>(values.data()),values.size()*8); return result;
}
int main(int argc, char** argv) {
    const bool bank = argc == 2 && std::string(argv[1]) == "--bank";
    CkksBackend keys(8192,60,48,48,2); keys.generate_context(true);
    CkksBackend active(8192,60,48,48,2),helper(8192,60,48,48,2);
    active.load_context(keys.public_context_bytes()); helper.load_context(keys.secret_context_bytes());
    bool ok=true; const int fraction=24; const i128 scale=i128(1)<<fraction;
    std::vector<i128> a(4096),b(4096);
    for (size_t i=0;i<a.size();++i) {
        i128 mask=(i128(1)<<70)+i128(i*123456789123ull);
        if (i%3) mask=-mask;
        a[i]=mask; b[i]=-mask+i128(int(i%97)-48)*scale;
    }
    auto merged=active.ciphertext_add(active.ciphertext_from_bytes(helper.encrypt_integer_slots(a,fraction)),
                                     active.ciphertext_from_bytes(helper.encrypt_integer_slots(b,fraction)));
    auto recovered=helper.decrypt(merged); double merge_error=0.;
    for (size_t i=0;i<a.size();++i) merge_error=std::max(merge_error,std::abs(recovered[i]-(int(i%97)-48)));
    ok &= merge_error<1e-7;
    const int nodes=bank ? 2:3,bins=bank ? 16:32,features=bank ? 6:23; const double lambda=1.7;
    std::vector<OwnerState> owners(bank ? 2:4); SecureRandom rng;
    for (size_t pid=0;pid<owners.size();++pid) {
        owners[pid].n_features=bank ? (pid==0 ? 1:5) : (pid==3 ? 5:6);
        std::vector<uint64_t> p(bins),q(bins); std::iota(p.begin(),p.end(),0); std::iota(q.begin(),q.end(),0);
        rng.shuffle(p); rng.shuffle(q); owners[pid].server_col0=column_array(p); owners[pid].server_col1=column_array(q);
    }
    LayerMessage l0,l1;
    auto columns=route_layer_histograms(owners,bins,rng,l0,l1);
    std::array<ServerHistograms,2> hist;
    std::vector<double> totals_g(nodes,0.),totals_h(nodes,0.);
    std::vector<std::vector<double>> true_g(nodes,std::vector<double>(features*bins)),true_h=true_g;
    for (int node=0;node<nodes;++node) for (int f=0;f<features;++f) for (int cut=0;cut<bins;++cut) {
        int rotated=(cut+f)%bins;
        double g=(rotated%7-3)*.125*(node+1)*10000.,h=(1.+(rotated%5)*.125)*10000.;
        true_g[node][f*bins+cut]=g; true_h[node][f*bins+cut]=h;
        if (!f) { totals_g[node]+=g; totals_h[node]+=h; }
    }
    for (int side=0;side<2;++side) {
        auto& message=hist[side]; message.packing=1; message.layer_layout=true;
        message.node_count=nodes; message.bucket_num=bins;
        std::vector<i128> flat(2*nodes*features*bins);
        int offset=0;
        for (size_t pid=0;pid<owners.size();++pid) {
            int width=owners[pid].n_features; message.owner_widths.push_back(width);
            auto permutation=(side ? owners[pid].server_col1:owners[pid].server_col0).values<uint64_t>();
            const auto& route=side ? l1.histogram_columns[pid]:l0.histogram_columns[pid];
            for (int node=0;node<nodes;++node) for (int local=0;local<width;++local) for (int j=0;j<bins;++j) {
                int f=offset+local,cut=permutation[j];
                size_t original=(size_t(node)*features+f)*bins+cut;
                i128 mask=(i128(1)<<70)+i128(original*1111111111ull);
                if (original%2) mask=-mask;
                size_t target=2*((size_t(node)*features+f)*bins+route[j]);
                flat[target]=side ? i128(std::llround(true_g[node][f*bins+cut]*double(scale)))-mask:mask;
                flat[target+1]=side ? i128(std::llround(true_h[node][f*bins+cut]*double(scale)))+mask:-mask;
            }
            offset+=width;
        }
        message.layer_ciphertexts=encrypt_layer_histograms(helper,flat,fraction);
        message=ServerHistograms::decode(message.encode());
        ok &= message.layer_ciphertexts.size()==(bank ? 1:2);
    }
    std::vector<std::vector<int>> orders;
    const auto start=std::chrono::steady_clock::now();
    const auto cpu_start=std::clock();
    auto children=layer_selection(active,hist[0],hist[1],owners,columns,nodes,bins,totals_g,totals_h,lambda,rng,orders);
    const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout<<"active layer seconds="<<wall<<" cores="<<double(std::clock()-cpu_start)/CLOCKS_PER_SEC/wall<<std::endl;
    double score_error=0.,unused_max=0.;
    for (int side=0;side<2;++side) {
        auto child=ChildSelection::decode(children[side].encode());
        ok &= child.ciphertexts.size()==1 && child.ciphertexts[0].size()==(bank ? 1:2);
        auto scores=decode_child_scores(helper,child,side,true);
        for (int node=0;node<nodes;++node) for (int anon=0;anon<features*(bins-1);++anon) {
            int original=orders[node][anon],f=original/(bins-1),cut=original%(bins-1);
            double g=0,h=0;
            for (int j=0;j<=cut;++j) { g+=true_g[node][f*bins+j]; h+=true_h[node][f*bins+j]; }
            if (side) { g=totals_g[node]-g; h=totals_h[node]-h; }
            score_error=std::max(score_error,std::abs(scores[node*features*(bins-1)+anon]-g*g/(h+lambda)));
        }
        auto tail=helper.decrypt(helper.ciphertext_from_bytes(child.ciphertexts[0].back()));
        size_t used=2*(size_t(nodes)*features*(bins-1)-(bank ? 0:2048));
        for (size_t j=used;j<tail.size();++j) unused_max=std::max(unused_max,std::abs(tail[j]));
    }
    ok &= score_error<1e-3 && unused_max<1e-6;
    try { active.decrypt(merged); ok=false; } catch (const std::runtime_error&) {}
    std::cout<<"whole-layer/cross-block "<<(ok ? "PASS":"FAIL")<<" merge_error="<<merge_error
             <<" score_error="<<score_error<<" unused_slot_max="<<unused_max<<'\n';
    return ok ? 0:1;
}
