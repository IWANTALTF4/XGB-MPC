#pragma once
#include "wire.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <thread>
#include <map>
#include <vector>
#include <cstdlib>

namespace xgb_mpc {
class NativeTreeMeter {
    struct Sample{double cpu;uint64_t sent;};
    bool on_;std::string directory_,role_;
    std::function<uint64_t()> sent_;
    std::vector<std::string> peers_,points_;
    std::map<std::string,Sample> baseline_;
    double overhead_cpu_=0,overhead_wall_=0,start_wall_=0,initial_sync_=0;
    int last_=-1;
    static std::string read(const std::string& path){std::ifstream f(path);return std::string(std::istreambuf_iterator<char>(f),{});}
    static double field(const std::string& text,const std::string& key){
        auto pos=text.find("\""+key+"\"");if(pos==std::string::npos)throw std::runtime_error("bad checkpoint field");
        return std::stod(text.substr(text.find(':',pos)+1));
    }
    static void write(const std::string& path,const std::string& value){
        {std::ofstream f(path+".tmp");if(!f)throw std::runtime_error("cannot write checkpoint");f<<value;}
        std::filesystem::rename(path+".tmp",path);
    }
    std::map<std::string,Sample> collect(int seq){
        double wall=steady_seconds(),cpu=cpu_seconds();
        std::map<std::string,Sample> samples{{role_,{cpu-overhead_cpu_,sent_()}}};
        write(directory_+"/request.json","{\"sequence\":"+std::to_string(seq)+"}");
        for(const auto& peer:peers_){
            auto path=directory_+"/"+std::to_string(seq)+"_"+peer+".json";
            while(!std::filesystem::exists(path)){
                const char* timeout=std::getenv("VFL_SOCKET_TIMEOUT");
                if(steady_seconds()-wall>(timeout?std::stod(timeout):600.))throw std::runtime_error("tree meter timeout: "+peer);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            auto text=read(path);samples[peer]={field(text,"cpu_seconds"),uint64_t(field(text,"sent_bytes"))};
        }
        overhead_cpu_+=cpu_seconds()-cpu;overhead_wall_+=steady_seconds()-wall;
        return samples;
    }
public:
    NativeTreeMeter(const std::string& output,std::string role,std::function<uint64_t()> sent,
                    std::vector<std::string> peers={},bool coordinator=false)
        :on_(std::getenv("VFL_TREE_CHECKPOINTS") && std::string(std::getenv("VFL_TREE_CHECKPOINTS"))=="1"),
         directory_(output+"/tree_checkpoints"),role_(std::move(role)),sent_(std::move(sent)),peers_(std::move(peers)){
        if(!on_)return;std::filesystem::create_directories(directory_);
        if(!coordinator)set_checkpoint_idle([this]{poll();});
    }
    ~NativeTreeMeter(){set_checkpoint_idle({});}
    void poll(){
        double begin=cpu_seconds();
        auto request=directory_+"/request.json";
        if(std::filesystem::exists(request)){
            int seq=int(field(read(request),"sequence"));
            if(seq>last_){
                std::ostringstream text;text<<std::setprecision(17)<<"{\"cpu_seconds\":"<<begin-overhead_cpu_
                    <<",\"sent_bytes\":"<<sent_()<<",\"sequence\":"<<seq<<"}";
                write(directory_+"/"+std::to_string(seq)+"_"+role_+".json",text.str());last_=seq;
            }
        }
        overhead_cpu_+=cpu_seconds()-begin;
    }
    void start(){if(on_){baseline_=collect(0);initial_sync_=overhead_wall_;start_wall_=steady_seconds();overhead_wall_=0;}}
    void record(int trees){
        if(!on_)return;
        double wall=steady_seconds()-start_wall_-overhead_wall_;
        auto samples=collect(trees);double begin_cpu=cpu_seconds(),begin_wall=steady_seconds();
        double total_cpu=0;uint64_t total_sent=0;std::ostringstream roles;bool first=true;
        roles<<std::setprecision(17)<<'{';
        for(const auto& item:samples){
            auto base=baseline_.at(item.first);double used=item.second.cpu-base.cpu;
            if(used<0 || item.second.sent<base.sent)throw std::runtime_error("nonmonotonic tree checkpoint");
            total_cpu+=used;total_sent+=item.second.sent-base.sent;
            if(!first)roles<<',';first=false;
            roles<<'"'<<item.first<<"\":{\"cpu_seconds\":"<<used<<",\"sent_bytes\":"<<item.second.sent-base.sent<<'}';
        }
        roles<<'}';std::ostringstream point;point<<std::setprecision(17)<<"{\"trees\":"<<trees
            <<",\"training_seconds\":"<<wall<<",\"training_cpu_seconds\":"<<total_cpu
            <<",\"training_wire_bytes\":"<<total_sent<<",\"roles\":"<<roles.str()
            <<",\"measurement_pause_seconds\":"<<overhead_wall_<<'}';
        uint64_t setup=0;for(const auto& item:baseline_)setup+=item.second.sent;
        points_.push_back(point.str());std::ostringstream report;report<<std::setprecision(17)
            <<"{\"setup_wire_bytes\":"<<setup<<",\"initial_sync_seconds\":"<<initial_sync_
            <<",\"method\":\"one training; cumulative completed-tree boundaries\",\"points\":[";
        for(size_t i=0;i<points_.size();++i){if(i)report<<',';report<<points_[i];}report<<"]}";
        write(directory_+"/cumulative.json",report.str());
        overhead_cpu_+=cpu_seconds()-begin_cpu;overhead_wall_+=steady_seconds()-begin_wall;
    }
};
}
