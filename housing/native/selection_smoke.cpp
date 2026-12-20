#include <iostream>
#include <limits>
#include "selection.hpp"
#include "arith.hpp"
#include "direct_selection.hpp"
using namespace xgb_mpc;
int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "compile") {
        ensure_selection_schedule(std::stoi(argv[2]), std::stoi(argv[3]), argv[4]);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "mpc") {
        int pid = std::stoi(argv[2]), n = std::stoi(argv[3]), c = std::stoi(argv[4]);
        std::ifstream input(argv[6]);
        std::vector<double> values;
        double value;
        while (input >> value) values.push_back(value);
        auto result = run_shamir_selection(Plan{}, pid, n, c, argv[5], values);
        for (size_t i = 0; i < result.size(); ++i) std::cout << "WINNER " << i << ' ' << result[i] << '\n';
        return 0;
    }
    bool ok = true;
    const std::vector<double> left = {2,5,1,7, 1,2,3,4, 100,50,25,200,
        std::ldexp(1.,40),std::ldexp(1.,41),1,2, .1,.2,.3,.4, 3,3,1,2};
    const std::vector<double> right = {1,3,2,0, 0,0,0,0, 1,1,1,1, 10,3,2,3, .2,.1,0,0, 2,2,0,0};
    const std::vector<double> thresholds = {4,4,0,std::ldexp(1.,40),1,4};
    ok &= select_direct_scores(left,right,thresholds,6,4) == std::vector<int>({1,-1,3,1,-1,0});
    for (double bad : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        auto invalid=left; invalid[0]=bad;
        try { select_direct_scores(invalid,right,thresholds,6,4); ok=false; }
        catch (const std::invalid_argument&) {}
    }
    try { select_direct_scores({1.},{1.},{0.},2,1); ok=false; }
    catch (const std::invalid_argument&) {}
    try { select_direct_scores({1.},{1.},{std::numeric_limits<double>::quiet_NaN()},1,1); ok=false; }
    catch (const std::invalid_argument&) {}
    try { select_direct_scores({std::numeric_limits<double>::max()},
        {std::numeric_limits<double>::max()},{0.},1,1); ok=false; }
    catch (const std::invalid_argument&) {}
    std::vector<std::pair<double, std::string>> cases = {
        {0.25, "4611686018427387904"}, {0.5, "9223372036854775808"},
        {1.0, "18446744073709551616"}, {100.0, "1844674407370955161600"},
        {-0.5, "-9223372036854775808"}, {-100.0, "-1844674407370955161600"},
        {std::ldexp(1.0, 59), "10633823966279326983230456482242756608"},
        {std::ldexp(1.0, -64), "1"}, {0.0, "0"}};
    for (const auto& item : cases) ok &= encode_selection_input(item.first) == item.second;
    for (double bad : {std::ldexp(1.0, 60), std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        try { encode_selection_input(bad); ok = false; } catch (const std::invalid_argument&) {}
    }
    ok &= parse_selection_results("MPC header\nRESULT 1 -1\nRESULT 0 2\n", 2, 3) == std::vector<int>({2, -1});
    for (const std::string bad : {"", "RESULT 0 0\n", "RESULT 0 0\nRESULT 0 1\n",
                                  "RESULT 0 9\n", "RESULT 0 -2\n", "RESULT 8 1\n"}) {
        try { parse_selection_results(bad, 2, 3); ok = false; } catch (const std::runtime_error&) {}
    }
    setenv("XGB_MPC_SEED", "42", 1);
    SplitArith a, b;
    std::vector<int64_t> first, second;
    for (int i = 0; i < 8; ++i) { first.push_back(a.random_mask()); second.push_back(b.random_mask()); }
    ok &= first != second;
    ok &= a.encode(0.5/65536) == 0 && a.encode(1.5/65536) == 2;
    std::cout << "direct/Shamir selection/OS-random smoke " << (ok ? "PASS" : "FAIL") << '\n';
    return ok ? 0 : 1;
}
