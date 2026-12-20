#include <cstdio>
#include <string>

#include "plan.hpp"
#include "roles.hpp"

using namespace xgb_mpc;

namespace {
std::string arg_value(int argc, char** argv, const std::string& name) {
    for (int i = 1; i + 1 < argc; ++i)
        if (name == argv[i]) return argv[i + 1];
    throw std::runtime_error("missing argument " + name);
}
}

int dispatch(int argc, char** argv) {
    Plan plan = Plan::parse(read_file(arg_value(argc, argv, "--plan")));
    std::string inputs = arg_value(argc, argv, "--inputs");
    std::printf("role=%s party=%d parties=%d active=%d\n",
                plan.role.c_str(), plan.party, plan.parties, plan.active_id);
    std::fflush(stdout);
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--handshake-only") return run_handshake(plan);
    if (plan.role == "active") return run_active(plan, inputs);
    if (plan.role == "owner") return run_owner(plan, inputs);
    if (plan.role == "server1") return run_server(plan, true, inputs);
    if (plan.role == "server2") return run_server(plan, false, inputs);
    throw std::runtime_error("unknown role " + plan.role);
}

int main(int argc, char** argv) {
    try { return dispatch(argc, argv); }
    catch (const std::exception& error) {
        std::fprintf(stderr, "native role failed: %s\n", error.what());
        return 1;
    }
}
