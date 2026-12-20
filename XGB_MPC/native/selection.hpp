#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "plan.hpp"
#include "subprocess.hpp"

namespace xgb_mpc {
inline std::string required_env(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !*value) throw std::runtime_error(std::string(name) + " not set");
    return value;
}
inline std::string encode_selection_input(double value) {
    if (!std::isfinite(value) || std::abs(value) >= std::ldexp(1.0, 60))
        throw std::invalid_argument("invalid private selection input");

    __int128 raw = static_cast<__int128>(std::nearbyint(std::ldexp((long double)value, 64)));
    bool negative = raw < 0;
    unsigned __int128 magnitude = negative ? -raw : raw;
    std::string text;
    do { text.push_back(char('0' + magnitude % 10)); magnitude /= 10; } while (magnitude);
    if (negative) text.push_back('-');
    std::reverse(text.begin(), text.end());
    return text;
}
inline std::string selection_schedule(int n, int c) {
    if (n < 1 || c < 1) throw std::invalid_argument("empty selection");
    return required_env("XGB_MPC_SELECTION_PROGRAM") + "-" + std::to_string(n) + "-" + std::to_string(c);
}
inline void ensure_selection_schedule(int n, int c, const std::string& workdir) {
    auto mp = required_env("XGB_MPC_MP_SPDZ");
    auto name = selection_schedule(n, c);
    if (std::filesystem::exists(mp + "/Programs/Schedules/" + name + ".sch")) return;


    run_process({required_env("XGB_MPC_COMPILER_PYTHON"), mp + "/compile.py",
                 required_env("XGB_MPC_SELECTION_PROGRAM"), std::to_string(n), std::to_string(c)},
                mp, workdir + "/" + name + ".compile.log");
}
inline std::vector<int> parse_selection_results(const std::string& text, int n, int c) {
    std::vector<int> results(n, -2);
    std::istringstream input(text);
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind("RESULT ", 0)) continue;
        std::istringstream record(line);
        std::string tag, extra;
        int node, winner;
        if (!(record >> tag >> node >> winner) || (record >> extra) ||
            node < 0 || node >= n || winner < -1 || winner >= c || results[node] != -2)
            throw std::runtime_error("invalid or duplicate MPC result");
        results[node] = winner;
    }
    for (int result : results)
        if (result == -2) throw std::runtime_error("missing MPC result");
    return results;
}
inline std::vector<int> run_shamir_selection(const Plan&, int pid, int n, int c,
                                             const std::string& workdir,
                                             const std::vector<double>& own_inputs) {
    if (pid < 0 || pid > 2 || own_inputs.size() != size_t(n) * (pid ? c : 1))
        throw std::invalid_argument("invalid MPC input shape");
    static size_t sequence = 0;
    auto base = std::filesystem::absolute(workdir);
    auto dir = base / "private" / ("selection_" + std::to_string(sequence++) + "_p" + std::to_string(pid));
    if (!std::filesystem::create_directory(dir)) throw std::runtime_error("MPC workspace already used");
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all);

    std::filesystem::create_directory_symlink(required_env("XGB_MPC_TLS_DIR"), dir / "Player-Data");
    std::string prefix = (dir / "Input").string();
    std::string input_file = prefix + "-P" + std::to_string(pid) + "-0";
    std::ofstream input(input_file);
    if (!input) throw std::runtime_error("cannot write private MPC input");
    std::filesystem::permissions(input_file, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write);
    for (double value : own_inputs) input << encode_selection_input(value) << ' ';
    input << '\n';
    input.close();
    auto mp = required_env("XGB_MPC_MP_SPDZ");
    std::filesystem::create_directory_symlink(mp + "/Programs", dir / "Programs");
    std::filesystem::create_symlink(mp + "/libSPDZ.so", dir / "libSPDZ.so");
    std::string log = (dir / "shamir.log").string();
    try {
        run_process({mp + "/shamir-party.x", "-N", "3", "-T", "1", "-p", std::to_string(pid),
                     "--ip-file-name", required_env("XGB_MPC_MPC_HOSTS"), "--input-file", prefix,
                     "--output-file", ".", selection_schedule(n, c)}, dir.string(), log);
        std::filesystem::remove(input_file);
        return pid ? std::vector<int>{} : parse_selection_results(read_file(log), n, c);
    } catch (...) {
        std::filesystem::remove(input_file);
        throw;
    }
}
}
