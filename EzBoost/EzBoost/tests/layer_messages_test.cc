#include "../layer_messages.hpp"
#include <cassert>
#include <iostream>
using namespace ezboost_layer;
int main() {
    std::vector<Record> source={{2,std::string("1-2$5-6\n")},{3,std::string("\0\n12 4\n",7)}};
    auto encoded=encode(source);auto decoded=decode(encoded);
    assert(decoded.size()==source.size());
    for(size_t i=0;i<source.size();i++)assert(decoded[i].node==source[i].node && decoded[i].payload==source[i].payload);
    assert(decode(encode({})).empty());
    for(auto wire:std::vector<std::string>{"", "2\n", "1\n2 100\nshort", "2\n2 0\n2 0\n", "1\n0 0\n", "0\nextra", "-1\n", "1\n2 -1\n"}) {
        bool rejected=false;try{decode(wire);}catch(const std::exception&){rejected=true;}
        assert(rejected);
    }
    bool rejected=false;try{encode({{2,"a"},{2,"b"}});}catch(const std::exception&){rejected=true;}
    assert(rejected);std::cout<<"PASS layer framing, binary payloads, duplicate/missing/truncated node records\n";
}
