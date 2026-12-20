#include "wire.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <sstream>

namespace xgb_mpc {
static std::function<void()> checkpoint_idle_callback;
void set_checkpoint_idle(std::function<void()> callback){checkpoint_idle_callback=std::move(callback);}

double steady_seconds() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

double cpu_seconds() {
    struct rusage own{}, children{};
    if (getrusage(RUSAGE_SELF, &own) || getrusage(RUSAGE_CHILDREN, &children))
        throw std::runtime_error("cannot measure process CPU time");
    auto seconds = [](timeval t) { return double(t.tv_sec) + double(t.tv_usec) / 1e6; };
    return seconds(own.ru_utime) + seconds(own.ru_stime) +
           seconds(children.ru_utime) + seconds(children.ru_stime);
}

namespace {

double env_double(const char* name, double fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) return fallback;
    return std::atof(value);
}

struct Egress {
    double rate = 0.0;
    double delay = 0.0;
    std::mutex mu;
    double available = 0.0;

    Egress() {
        rate = env_double("VFL_BANDWIDTH_MBPS", 0.0) * 1'000'000.0;
        delay = env_double("VFL_LATENCY_MS", 0.0) / 1000.0;
    }

    void wait(uint64_t count) {
        if (rate <= 0) return;
        double now = steady_seconds();
        double due;
        {
            std::lock_guard<std::mutex> lock(mu);
            available = std::max(now, available) + count / rate;
            due = available;
        }
        double sleep = due - now;
        if (sleep > 0) std::this_thread::sleep_for(std::chrono::duration<double>(sleep));
    }
};

Egress& egress() {
    static Egress instance;
    return instance;
}

double socket_timeout() { return env_double("VFL_SOCKET_TIMEOUT", 600.0); }

void set_no_sigpipe(int fd) {
#ifdef SO_NOSIGPIPE
    int value = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &value, sizeof(value));
#else
    (void)fd;
#endif
}

}

Channel::Channel() = default;
Channel::Channel(int fd) : fd_(fd) { set_no_sigpipe(fd_); }
Channel::~Channel() { close(); }

Channel::Channel(Channel&& other) noexcept : fd_(other.fd_), sent_(other.sent_), received_(other.received_) {
    other.fd_ = -1;
}

Channel& Channel::operator=(Channel&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        sent_ = other.sent_;
        received_ = other.received_;
        other.fd_ = -1;
    }
    return *this;
}

void Channel::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

void Channel::send(const std::string& payload) {
    if (fd_ < 0) throw std::runtime_error("send on closed channel");
    Egress& limiter = egress();
    if (limiter.delay > 0) std::this_thread::sleep_for(std::chrono::duration<double>(limiter.delay));
    uint64_t length = payload.size();
    char header[8];
    for (int i = 0; i < 8; ++i) header[i] = char((length >> (8 * i)) & 0xff);
    const size_t total=8+payload.size();
    sent_ += total;
    size_t offset=0;
    while (offset<total) {
        size_t chunk=std::min<size_t>(total-offset,64*1024);
        limiter.wait(chunk);
        const size_t end=offset+chunk;
        while(offset<end) {
            const char* data=offset<8 ? header+offset:payload.data()+offset-8;
            size_t count=offset<8 ? std::min<size_t>(8-offset,end-offset):end-offset;
#ifdef MSG_NOSIGNAL
            ssize_t written=::send(fd_,data,count,MSG_NOSIGNAL);
#else
            ssize_t written=::send(fd_,data,count,0);
#endif
            if(written<=0) throw std::runtime_error("send failed");
            offset+=written;
        }
    }
}

void Channel::read_exact(char* out, size_t n,bool idle) {
    size_t offset = 0;
    double deadline = steady_seconds() + socket_timeout();
    while (offset < n) {
        double remaining = deadline - steady_seconds();
        if (remaining <= 0) throw std::runtime_error("timed out");
        struct pollfd pfd;
        pfd.fd = fd_;
        pfd.events = POLLIN;
        const bool meter_idle=idle && offset==0 && bool(checkpoint_idle_callback);
        int ready = ::poll(&pfd, 1, meter_idle ? std::min(10,int(remaining*1000)):int(remaining * 1000));
        if(ready==0 && meter_idle){checkpoint_idle_callback();continue;}
        if (ready == 0) throw std::runtime_error("timed out");
        if (ready < 0) throw std::runtime_error("poll failed");
        ssize_t got = ::recv(fd_, out + offset, n - offset, 0);
        if (got == 0) throw std::runtime_error("Peer disconnected during message");
        if (got < 0) throw std::runtime_error("recv failed");
        offset += got;
        received_ += got;
    }
}

std::string Channel::recv() {
    if (fd_ < 0) throw std::runtime_error("recv on closed channel");
    char header[8];
    read_exact(header, 8,true);
    uint64_t length = 0;
    for (int i = 0; i < 8; ++i) length |= uint64_t(uint8_t(header[i])) << (8 * i);
    if (length > (1ull << 34)) throw std::runtime_error("message exceeds experiment limit");
    std::string payload(length, '\0');
    if (length) read_exact(payload.data(), length);
    return payload;
}

Listener::Listener(const std::string& host, int port) {
    if (std::getenv("LOCAL_PEERS")) return;
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0) throw std::runtime_error("socket failed");
    set_no_sigpipe(fd_);
    int value = 1;
    setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &value, sizeof(value));
    struct sockaddr_in address;
    std::memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_port = htons(uint16_t(port));
    if (inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1)
        throw std::runtime_error("invalid listen host");
    if (::bind(fd_, reinterpret_cast<struct sockaddr*>(&address), sizeof(address)) < 0)
        throw std::runtime_error("bind failed");
    if (::listen(fd_, 16) < 0) throw std::runtime_error("listen failed");
}

Listener::~Listener() {
    if (fd_ >= 0) ::close(fd_);
}

Channel Listener::accept() {
    if (const char* peers = std::getenv("LOCAL_PEERS")) {
        static std::istringstream descriptors(peers);
        int descriptor;
        if (!(descriptors >> descriptor)) throw std::runtime_error("missing local peer");
        return Channel(descriptor);
    }
    int client = ::accept(fd_, nullptr, nullptr);
    if (client < 0) throw std::runtime_error("accept failed");
    return Channel(client);
}

Channel connect(const std::string& host, int port, const std::string& identity) {
    if (const char* descriptor = std::getenv(("LOCAL_PORT_" + std::to_string(port)).c_str())) {
        Channel channel(std::stoi(descriptor));
        channel.send(identity);
        return channel;
    }
    std::string destination_host = host;
    int destination_port = port;
    if (const char* configured = std::getenv("XGB_MPC_ROUTES")) {
        std::istringstream routes(configured);
        std::string route;
        bool found = false;
        while (std::getline(routes, route, ';')) {
            std::replace(route.begin(), route.end(), ',', ' ');
            std::istringstream fields(route);
            std::string real_host, proxy_host;
            int real_port, proxy_port;
            if (!(fields >> real_host >> real_port >> proxy_host >> proxy_port))
                throw std::runtime_error("invalid native relay route");
            if (real_host == host && real_port == port) {
                destination_host = proxy_host; destination_port = proxy_port; found = true;
            }
        }
        if (!found) throw std::runtime_error("missing native relay route");
    }
    struct sockaddr_in address;
    std::memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_port = htons(uint16_t(destination_port));
    if (inet_pton(AF_INET, destination_host.c_str(), &address.sin_addr) != 1)
        throw std::runtime_error("invalid connect host");
    double deadline = steady_seconds() + 60.0;
    while (true) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) throw std::runtime_error("socket failed");
        set_no_sigpipe(fd);
        if (::connect(fd, reinterpret_cast<struct sockaddr*>(&address), sizeof(address)) == 0) {
            Channel channel(fd);
            channel.send(identity);
            return channel;
        }
        ::close(fd);
        if (steady_seconds() > deadline) throw std::runtime_error("cannot connect");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

}
