#pragma once
#include <cstdint>
#include <string>
#include <functional>

namespace xgb_mpc {
void set_checkpoint_idle(std::function<void()> callback);


class Channel {
public:
    Channel();
    Channel(int fd);
    ~Channel();

    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;
    Channel(Channel&& other) noexcept;
    Channel& operator=(Channel&& other) noexcept;

    void send(const std::string& payload);
    std::string recv();
    void close();

    bool valid() const { return fd_ >= 0; }
    uint64_t sent() const { return sent_; }
    uint64_t received() const { return received_; }

private:
    void read_exact(char* out, size_t n,bool idle=false);

    int fd_ = -1;
    uint64_t sent_ = 0;
    uint64_t received_ = 0;
};

class Listener {
public:
    Listener(const std::string& host, int port);
    ~Listener();
    Channel accept();

private:
    int fd_ = -1;
};

Channel connect(const std::string& host, int port, const std::string& identity);

double steady_seconds();

double cpu_seconds();

}
