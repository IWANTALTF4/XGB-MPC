import os
import pickle
import threading
import time

import numpy as np


class PackedBits:
    def __init__(self, array):
        self.shape = array.shape
        self.dtype = array.dtype.str
        self.data = np.packbits(array, axis=None)


def _encode(value):
    if isinstance(value, np.ndarray):
        if value.size >= 256 and (value.dtype == np.bool_ or (
            value.dtype == np.uint8 and np.all(value <= 1)
        )):
            return PackedBits(value)
        return value
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_encode(v) for v in value)
    return value


def _decode(value):
    if isinstance(value, PackedBits):
        count = int(np.prod(value.shape))
        return np.unpackbits(value.data, count=count).reshape(value.shape).astype(value.dtype)
    if isinstance(value, dict):
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_decode(v) for v in value)
    return value


def dumps(value):
    return pickle.dumps(_encode(value) if os.getenv("VFL_WIRE_CODEC") == "bits" else value, protocol=5)


def loads(payload):
    return _decode(pickle.loads(payload))


class Egress:
    def __init__(self, rate, delay_ms=0):
        self.rate = rate
        self.delay = delay_ms / 1000
        self.available = 0.0
        self.lock = threading.Lock()

    def reserve(self, count, earliest):
        with self.lock:
            self.available = max(earliest, self.available) + (count / self.rate if self.rate else 0)
            return self.available

    def send(self, sock, payload):
        if self.delay:
            time.sleep(self.delay)
        view = memoryview(payload)

        for start in range(0, len(view), 64 * 1024):
            chunk = view[start:start + 64 * 1024]
            if self.rate:
                due = self.reserve(len(chunk), time.monotonic())
                time.sleep(max(0, due - time.monotonic()))
            sock.sendall(chunk)


_egress = None
_async_transports = []


async def drain_async():

    import asyncio
    while any(t.pending for t in _async_transports):
        due = max(t.last_due for t in _async_transports if t.pending)
        await asyncio.sleep(max(0, due - time.monotonic()) + 0.001)


def egress():
    global _egress
    if _egress is None:
        _egress = Egress(float(os.getenv("VFL_BANDWIDTH_MBPS", "20")) * 1_000_000,
                         float(os.getenv("VFL_LATENCY_MS", "0")))
    return _egress


def send_frame(sock, frame):
    egress().send(sock, frame)


def shape_transport(transport):

    import asyncio
    from collections import deque
    limiter = egress()
    if not (limiter.rate or limiter.delay):
        return transport
    loop = asyncio.get_event_loop()

    class ShapedTransport:
        def __init__(self):
            self.last_due = 0.0
            self.pending = 0
            self.queue = deque()
            self.timer = None
            self.closing = False

        def _schedule(self):
            if self.queue and self.timer is None:
                self.timer = loop.call_later(max(0, self.queue[0][0] - time.monotonic()), self._flush)

        def _flush(self):
            self.timer = None


            while self.queue and self.queue[0][0] <= time.monotonic():
                _, chunk = self.queue.popleft()
                self.pending -= len(chunk)
                transport.write(chunk)
            self._schedule()
            if self.closing and not self.queue:
                transport.close()

        def write(self, data):
            if self.closing:
                raise ConnectionError("Write after transport close")
            earliest = max(time.monotonic() + limiter.delay, self.last_due)
            for start in range(0, len(data), 64 * 1024):
                chunk = bytes(data[start:start + 64 * 1024])
                due = limiter.reserve(len(chunk), earliest)
                self.last_due = due
                self.pending += len(chunk)
                self.queue.append((due, chunk))
                earliest = due
            self._schedule()

        def writelines(self, lines):
            self.write(b"".join(lines))

        def close(self):
            self.closing = True
            if not self.queue:
                transport.close()

        def abort(self):
            self.closing = True
            if self.timer:
                self.timer.cancel()
                self.timer = None
            self.queue.clear()
            self.pending = 0
            transport.abort()

        def is_closing(self):
            return self.closing or transport.is_closing()

        def get_write_buffer_size(self):
            return self.pending + transport.get_write_buffer_size()

        def __getattr__(self, name):
            return getattr(transport, name)

    shaped = ShapedTransport()
    _async_transports.append(shaped)
    return shaped
