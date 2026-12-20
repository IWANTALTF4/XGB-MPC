#include "wire.hpp"

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using namespace xgb_mpc;

int main(int argc, char** argv) {
    int port = argc > 1 ? std::atoi(argv[1]) : 31700;
    const size_t size = 200 * 1024;

    Listener listener("127.0.0.1", port);
    std::thread server([&]() {
        Channel channel = listener.accept();
        std::string identity = channel.recv();
        std::string payload = channel.recv();
        if (identity != "client" || payload.size() != size)
            std::printf("server: bad frame (identity=%s payload=%zu)\n", identity.c_str(), payload.size());
        channel.send(payload);
    });

    Channel client = connect("127.0.0.1", port, "client");
    std::string payload(size, 'x');
    double started = steady_seconds();
    client.send(payload);
    std::string echoed = client.recv();
    double elapsed = steady_seconds() - started;

    server.join();
    bool ok = echoed == payload;
    std::printf("wire smoke %s (roundtrip %.3fs, sent=%llu recv=%llu)\n",
                ok ? "PASS" : "FAIL", elapsed,
                (unsigned long long)client.sent(), (unsigned long long)client.received());
    return ok ? 0 : 1;
}
