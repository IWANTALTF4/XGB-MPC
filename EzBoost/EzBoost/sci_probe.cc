#include "utils_server.hpp"
#include <random>
int main(int argc,char**argv) {
    if(argc!=4)throw runtime_error("sci_probe role port output");
    int role=stoi(argv[1]);experiment_sci_port=experiment_sci_client_port=stoi(argv[2]);
    Server server(0,nullptr,role);ofstream out(argv[3]);
    mt19937_64 rng(87123);
    for(int n:{1,7,33,257}) {
        Mymat selectors(4,n);vector<uint64_t> g(n),h(n);
        for(int j=0;j<n;++j) {
            uint64_t ga=rng(),ha=rng();
            int64_t gv=j%11-5,hv=j%7+1;
            g[j]=role==1?ga:uint64_t(gv)-ga;
            h[j]=role==1?ha:uint64_t(hv)-ha;
            for(int k=0;k<4;++k) {
                bool bit=rng()&1,truth=k==1 || (k==2 && j%2==0) || (k==3 && j%3==0);
                selectors(k,j)=role==1?bit:(bit^truth);
            }
        }
        auto result=server.F_MUX(selectors,g,h,4*n);
        for(int k=0;k<4;++k)out<<"mux "<<n<<" "<<k<<" "<<result[k].first<<" "<<result[k].second<<"\n";
    }
    config.query_num=7;
    vector<int> clear_values{-7,-1,0,1,7,23,4},clear_thresholds{-8,0,0,0,8,22,4};
    vector<int> values,thresholds;
    for(int j=0;j<7;++j) {
        int a=1000+j*31,b=700+j*17;
        values.push_back(role==1?a:clear_values[j]-a);
        thresholds.push_back(role==1?b:clear_thresholds[j]-b);
    }
    auto comparison=server.F_MILL(thresholds,values);
    for(int j=0;j<7;++j)out<<"compare "<<j<<" "<<int(comparison[j])<<"\n";
}
