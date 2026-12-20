import os
import pickle
import socket
import time
from .network import dumps, loads, send_frame
from . import checkpoints
import select


class Channel:
    def __init__(self, sock):
        self.sock = sock
        sock.settimeout(float(os.getenv("VFL_SOCKET_TIMEOUT", "600")))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sent = 0
        self.received = 0

    def send(self, obj):
        payload = dumps(obj)
        header = len(payload).to_bytes(8, "big")
        send_frame(self.sock, header + payload)
        self.sent += 8 + len(payload)

    def recv_exact(self, n, idle=False):
        out = bytearray()
        timeout=self.sock.gettimeout()
        deadline=None if timeout is None else time.monotonic()+timeout
        while len(out) < n:
            if deadline is not None and time.monotonic()>deadline:
                raise TimeoutError('channel receive timed out')
            if idle and not out and checkpoints.enabled():
                if not select.select([self.sock],[],[],.01)[0]:
                    checkpoints.idle()
                    continue
            block = self.sock.recv(min(n - len(out), 4 * 1024 * 1024))
            if not block:
                raise ConnectionError("Peer disconnected during message")
            out.extend(block)
            self.received += len(block)
        return bytes(out)

    def recv(self):
        n = int.from_bytes(self.recv_exact(8,idle=True), "big")
        if n > 2**34:
            raise ValueError("Message exceeds experiment limit")
        return loads(self.recv_exact(n))

    def close(self):
        self.sock.close()


def connect(address, identity, deadline=None):
    if deadline is None:
        deadline = float(os.getenv('VFL_SOCKET_TIMEOUT', '60'))
    end = time.monotonic() + deadline
    while True:
        sock = socket.socket()
        try:
            sock.settimeout(3)
            sock.connect(tuple(address))
            ch = Channel(sock)
            ch.send(identity)
            return ch
        except (ConnectionRefusedError, TimeoutError):
            sock.close()
            if time.monotonic() > end:
                raise TimeoutError(f"Cannot connect to {address}")
            time.sleep(0.05)


def listen(address):
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(tuple(address))
    sock.listen()
    sock.settimeout(float(os.getenv('VFL_SOCKET_TIMEOUT', '60')))
    return sock


def accept_all(listener, expected):
    expected = set(expected)
    out = {}
    while set(out) != expected:
        sock, _ = listener.accept()
        ch = Channel(sock)
        identity = ch.recv()
        if identity not in expected or identity in out:
            ch.close()
            raise ValueError(f"Unexpected/duplicate peer: {identity}")
        out[identity] = ch
    return out


def counts(channels):
    return dict(
        sent_bytes=sum(c.sent for c in channels),
        received_bytes=sum(c.received for c in channels),
    )
