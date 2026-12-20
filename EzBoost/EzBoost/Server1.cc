#include "utils_server.hpp"
#include "utils_common.hpp"
#include "xg_boost.hpp"

string ip = ips[S1];

int main(int argc, char **argv) {
    load_experiment(argc,argv,"server1");
    ip=ips[S1];
	Server S1_demo(argc, argv, 1);

	SVBoost booster;
	string filepath = model_path+"/S1_svboost_"+to_string(config.max_tree_num)+"_"+to_string(config.max_depth)+"_"+to_string(config.learning_rate)+".boost";
	if(filesystem::exists(filepath))
	{
		booster.Jsonload_svboost(filepath);
	}
	else
	{
		Server_Boost_training(ips[S1], S1_demo, booster);


	}

	Server_predicting(ips[S1], S1_demo, booster);
	experiment_finish();

	return 0;
}
