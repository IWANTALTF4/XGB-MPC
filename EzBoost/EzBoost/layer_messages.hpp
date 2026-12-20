#pragma once
#include <string>
#include <vector>
#include <set>
#include <stdexcept>
#include <limits>


namespace ezboost_layer {
struct Record { int node; std::string payload; };

inline std::string encode(const std::vector<Record>& records) {
    std::string out=std::to_string(records.size())+"\n";
    std::set<int> ids;
    for(const auto& record:records) {
        if(record.node<1 || !ids.insert(record.node).second)
            throw std::runtime_error("invalid/duplicate layer node");
        out+=std::to_string(record.node)+" "+std::to_string(record.payload.size())+"\n";
        out+=record.payload;
    }
    return out;
}

inline size_t number(const std::string& text) {
    if(text.empty() || text.find_first_not_of("0123456789")!=std::string::npos)
        throw std::runtime_error("invalid layer length/index");
    size_t used=0;auto value=std::stoull(text,&used);
    if(used!=text.size() || value>std::numeric_limits<size_t>::max())
        throw std::runtime_error("layer integer overflow");
    return static_cast<size_t>(value);
}

inline std::vector<Record> decode(const std::string& wire) {
    size_t end=wire.find('\n');
    if(end==std::string::npos)throw std::runtime_error("missing layer header");
    size_t count=number(wire.substr(0,end)),pos=end+1;

    if(count>(wire.size()-pos)/4)throw std::runtime_error("invalid layer record count");
    std::vector<Record> records;
    std::set<int> ids;
    for(size_t i=0;i<count;i++) {
        end=wire.find('\n',pos);
        size_t space=wire.find(' ',pos);
        if(end==std::string::npos || space==std::string::npos || space>=end)
            throw std::runtime_error("truncated layer record header");
        size_t node=number(wire.substr(pos,space-pos));
        size_t length=number(wire.substr(space+1,end-space-1));
        pos=end+1;
        if(node<1 || node>std::numeric_limits<int>::max() || !ids.insert(int(node)).second || length>wire.size()-pos)
            throw std::runtime_error("invalid/truncated layer record");
        records.push_back({int(node),wire.substr(pos,length)});pos+=length;
    }
    if(pos!=wire.size())throw std::runtime_error("extra layer bytes");
    return records;
}
}
