#pragma once
#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
namespace xgb_mpc {
inline void run_process(const std::vector<std::string>& args, const std::string& cwd,
                        const std::string& log) {
    if (args.empty()) throw std::invalid_argument("empty subprocess command");
    std::vector<char*> argv;
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    int fd = ::open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) throw std::runtime_error("cannot open subprocess log: " + log);
    pid_t pid = fork();
    if (pid == 0) {
        if (chdir(cwd.c_str()) || dup2(fd, STDOUT_FILENO) < 0 || dup2(fd, STDERR_FILENO) < 0)
            _exit(126);
        close(fd);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    close(fd);
    if (pid < 0) throw std::runtime_error("fork failed");
    int status = 0;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) throw std::runtime_error("waitpid failed");
    if (!WIFEXITED(status) || WEXITSTATUS(status))
        throw std::runtime_error("subprocess failed; see " + log);
}
}
