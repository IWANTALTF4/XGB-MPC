#pragma once
#include <thread>
#include <sys/resource.h>

inline double experiment_cpu() {
    rusage r{};getrusage(RUSAGE_SELF,&r);
    return r.ru_utime.tv_sec+r.ru_utime.tv_usec/1e6+r.ru_stime.tv_sec+r.ru_stime.tv_usec/1e6;
}
inline double experiment_clock() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
double experiment_program_clock=experiment_clock(),experiment_prediction_clock=0;
uint64_t experiment_local_owner_copy_bytes=0;
double experiment_meter_cpu=0,experiment_meter_wait=0,experiment_train_clock=0;
inline void experiment_sample(int tree,bool coordinator=false) {
    if(!experiment_mode)return;
    double begin_cpu=experiment_cpu(),begin=experiment_clock();
    string prefix=experiment_output+"/tree_checkpoints/";
    filesystem::create_directories(prefix);
    string path=prefix+to_string(tree)+"_"+experiment_role+".json";
    ofstream out(path+".tmp");out<<setprecision(17)
        <<"{\"cpu_seconds\":"<<begin_cpu-experiment_meter_cpu<<",\"pid\":"<<getpid()
        <<",\"elapsed_seconds\":"<<begin-experiment_program_clock
        <<",\"local_owner_copy_bytes\":"<<experiment_local_owner_copy_bytes
        <<",\"training_seconds\":"<<(tree?begin-experiment_train_clock-experiment_meter_wait:0)<<"}\n";
    out.close();filesystem::rename(path+".tmp",path);
    if(coordinator) {
        double timeout=600;
        if(const char* value=getenv("VFL_SOCKET_TIMEOUT"))timeout=stod(value);
        while(!filesystem::exists(prefix+"ack_"+to_string(tree))) {
            if(experiment_clock()-begin>timeout)throw runtime_error("experiment meter timed out");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if(tree==0){experiment_train_clock=experiment_clock();experiment_meter_wait=0;}
        else experiment_meter_wait+=experiment_clock()-begin;
    }
    experiment_meter_cpu+=experiment_cpu()-begin_cpu;
}
inline void experiment_finish() {
    if(!experiment_mode)return;
    ofstream out(experiment_output+"/"+experiment_role+".native.json");
    out<<setprecision(17)<<"{\"pid\":"<<getpid()<<",\"cpu_seconds\":"<<experiment_cpu()-experiment_meter_cpu;
    if(experiment_role=="party")out<<",\"prediction_seconds\":"<<experiment_clock()-experiment_prediction_clock;
    out<<",\"node_batching\":\""<<(experiment_node_batching?"layer":"node")<<"\""
       <<",\"histogram_batches\":"<<experiment_histogram_batches
       <<",\"histogram_nodes\":"<<experiment_histogram_nodes
       <<",\"split_batches\":"<<experiment_split_batches<<"}\n";
}
inline void experiment_delay() {
    const char* value=std::getenv("VFL_LATENCY_MS");
    if(experiment_mode && value)std::this_thread::sleep_for(std::chrono::duration<double,std::milli>(std::stod(value)));
}
map<void*,string> experiment_reply_routes;


inline zmq::socket_t& experiment_receiver(const string& address) {
    static zmq::context_t context(1);
    static map<string,unique_ptr<zmq::socket_t>> receivers;
    auto found=receivers.find(address);
    if(found==receivers.end()) {
        auto socket=make_unique<zmq::socket_t>(context,ZMQ_ROUTER);
        int mandatory=1;socket->setsockopt(ZMQ_ROUTER_MANDATORY,&mandatory,sizeof(mandatory));
        socket->bind(address);
        experiment_reply_routes[socket->handle()]="";
        found=receivers.emplace(address,std::move(socket)).first;
    }
    return *found->second;
}
inline bool experiment_recv(zmq::socket_t& socket,zmq::message_t& message) {
    auto route=experiment_reply_routes.find(socket.handle());
    if(route==experiment_reply_routes.end())return socket.recv(&message);
    zmq::message_t identity;
    if(!socket.recv(&identity))return false;
    int more=0;size_t size=sizeof(more);socket.getsockopt(ZMQ_RCVMORE,&more,&size);
    if(!more)throw runtime_error("missing ZeroMQ request body");
    route->second=string(static_cast<const char*>(identity.data()),identity.size());
    if(!socket.recv(&message))return false;
    size=sizeof(more);socket.getsockopt(ZMQ_RCVMORE,&more,&size);
    if(more)throw runtime_error("unexpected ZeroMQ multipart request");
    return true;
}
inline bool experiment_send(zmq::socket_t& socket,zmq::message_t& message) {
    experiment_delay();
    auto route=experiment_reply_routes.find(socket.handle());
    if(route!=experiment_reply_routes.end()) {
        if(route->second.empty())throw runtime_error("reply without a sender identity");
        zmq::message_t identity(route->second.size());
        memcpy(identity.data(),route->second.data(),route->second.size());
        if(!socket.send(identity,ZMQ_SNDMORE))return false;
    }
    return socket.send(message);
}
inline void load_experiment(int argc,char**argv,const string& role) {
    experiment_role=role;string path;
    for(int i=1;i+1<argc;++i)if(string(argv[i])=="--runtime")path=argv[i+1];
    if(path.empty())return;
    ifstream input(path);if(!input)throw runtime_error("cannot open runtime configuration: "+path);
    experiment_mode=true;individual_features.clear();paths.clear();client.clear();
    string line;
    while(getline(input,line)) {
        if(line.empty() || line[0]=='#')continue;
        istringstream fields(line);string key;fields>>key;
        if(key=="samples")fields>>config.samples_num;
        else if(key=="queries")fields>>config.query_num;
        else if(key=="trees")fields>>config.max_tree_num;
        else if(key=="depth")fields>>config.max_depth;
        else if(key=="bins")fields>>config.init_threshold_num;
        else if(key=="node_batching") {
            string mode;fields>>mode;
            if(mode!="node" && mode!="layer")throw runtime_error("node_batching must be node or layer");
            experiment_node_batching=mode=="layer";
        }
        else if(key=="learning_rate")fields>>config.learning_rate;
        else if(key=="sci_port")fields>>experiment_sci_port;
        else if(key=="sci_client_port")fields>>experiment_sci_client_port;
        else if(key=="output"){fields>>quoted(experiment_output);model_path=experiment_output+"/models";filesystem::create_directories(model_path);}
        else if(key=="test")fields>>quoted(experiment_test_path);
        else if(key=="features") {
            int n;fields>>n;if(n<1 || n>23)throw runtime_error("original feature IDs support 1..23 columns");
            test_features={ID};for(int i=1;i<=n;++i)test_features.push_back(Features(i));test_features.push_back(LABEL);
        }
        else if(key=="owner") {
            int entity;string file,columns;fields>>entity>>quoted(file)>>columns;
            if(entity<int(P1) || entity>int(P6))throw runtime_error("invalid original owner entity");
            Entity owner=Entity(entity);client.push_back(owner);paths[owner]=file;
            istringstream list(columns);string column;
            while(getline(list,column,','))individual_features[owner].push_back(Features(stoi(column)));
        }
        else if(key=="listen") {int entity;string address;fields>>entity>>address;ips.at(entity)=address;}
        else if(key=="route") {string source,address;int target;fields>>source>>target>>address;if(source==role)experiment_routes[target]=address;}
        else throw runtime_error("unknown runtime option: "+key);
        if(!fields)throw runtime_error("invalid runtime line: "+line);
    }
    client_num=int(client.size());
    if(client_num<2 || client_num>6 || client.front()!=P1 || config.samples_num<2 || config.query_num<1 || config.max_depth<2)
        throw runtime_error("invalid experiment dimensions");
    cout<<"Original EzBoost C++ / SCI; role="<<role<<" samples="<<config.samples_num
        <<" parties="<<client_num<<" trees="<<config.max_tree_num<<" total_levels="<<config.max_depth<<endl;
}
