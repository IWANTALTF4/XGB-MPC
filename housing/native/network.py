from pathlib import Path
import socket
import socketserver
import threading
import time
from distributed.network import Egress


class NativeNetwork:
    def __init__(self, roles, output, bandwidth_MBps=20.0, latency_ms=0.0):
        self.roles = list(roles)
        self.output = Path(output)
        self.limiters = [Egress(bandwidth_MBps * 1_000_000) for _ in roles]
        self.delay = latency_ms / 1000
        self.sent = {kind: [0] * len(roles) for kind in ("application", "mpc")}
        self.received = {kind: [0] * len(roles) for kind in ("application", "mpc")}
        self.lock = threading.Lock()
        self.servers, self.threads, self.sockets, self.workers = [], [], [], []
        self.errors = []
        self.closed = False

    def __enter__(self):
        return self

    def route(self, source, target, address, kind):
        owner = self
        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True
        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                with owner.lock:
                    owner.workers.append(threading.current_thread())
                    owner.sockets.append(self.request)
                upstream = socket.socket()
                with owner.lock:
                    owner.sockets.append(upstream)
                deadline = time.monotonic() + 30
                try:
                    while not owner.closed:
                        try:
                            upstream.connect(tuple(address))
                            break
                        except (ConnectionRefusedError, ConnectionResetError):
                            upstream.close()
                            upstream = socket.socket()
                            with owner.lock:
                                owner.sockets.append(upstream)
                            if time.monotonic() > deadline:
                                raise TimeoutError(f"route target did not listen: {address}")
                            time.sleep(.02)
                    if owner.closed:
                        return
                    for sock in (self.request, upstream):
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    def forward(left, right, sender, receiver):
                        try:
                            while not owner.closed:
                                data = left.recv(64 * 1024)
                                if not data:
                                    break
                                if kind == "mpc" and owner.delay:
                                    time.sleep(owner.delay)
                                owner.limiters[sender].send(right, data)
                                with owner.lock:
                                    owner.sent[kind][sender] += len(data)
                                    owner.received[kind][receiver] += len(data)
                        except OSError as error:
                            if not owner.closed:
                                with owner.lock:
                                    owner.errors.append(f"{kind} {sender}->{receiver}: {error}")
                        finally:
                            try:
                                right.shutdown(socket.SHUT_WR)
                            except OSError:
                                pass
                    back = threading.Thread(target=forward, args=(upstream, self.request, target, source), daemon=True)
                    back.start()
                    forward(self.request, upstream, source, target)
                    back.join()
                except OSError as error:
                    if not owner.closed:
                        with owner.lock:
                            owner.errors.append(str(error))
                finally:
                    upstream.close()
        server = Server(("127.0.0.1", 0), Handler)
        self.servers.append(server)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        self.threads.append(thread)
        return server.server_address

    def configure(self, config, mpc_enabled=True):

        active = f"active_{config['active']}"
        helpers = ["server1_0", "server2_0"]
        index = {role: i for i, role in enumerate(self.roles)}
        destinations = {active: config["active_address"],
                        helpers[0]: config["xgb_mpc"]["server1_address"],
                        helpers[1]: config["xgb_mpc"]["server2_address"]}
        rewrites = {}
        for source in self.roles:
            routes = []
            for target, address in destinations.items():
                if source.startswith("server") or source == target:
                    continue
                proxy_host, proxy_port = self.route(index[source], index[target], address, "application")
                routes.append(f"{address[0]},{address[1]},{proxy_host},{proxy_port}")
            rewrites[source] = ";".join(routes)
        if not mpc_enabled:
            return rewrites, {}


        reservations = [socket.socket() for _ in range(3)]
        try:
            for sock in reservations:
                sock.bind(("127.0.0.1", 0))
            ports = [sock.getsockname()[1] for sock in reservations]
            principals = [active, *helpers]
            hosts = {}
            for pid, source in enumerate(principals):
                addresses = []
                for other, target in enumerate(principals):
                    address = ("127.0.0.1", ports[other])
                    if pid != other:
                        address = self.route(index[source], index[target], address, "mpc")
                    addresses.append(f"{address[0]}:{address[1]}")
                path = self.output / f"mpc_hosts_P{pid}"
                path.write_text("\n".join(addresses) + "\n")
                hosts[source] = str(path.resolve())
        finally:
            for sock in reservations:
                sock.close()
        return rewrites, hosts

    def drain(self, timeout=10):
        deadline = time.monotonic() + timeout
        while True:
            with self.lock:
                pending = [worker for worker in self.workers if worker.is_alive()]
            if not pending:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("native relay did not drain")
            pending[0].join(min(.1, remaining))
        if self.errors:
            raise RuntimeError(f"native relay failed: {self.errors}")

    def __exit__(self, *args):
        self.closed = True
        for sock in self.sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=1)
        for worker in self.workers:
            worker.join(timeout=1)
