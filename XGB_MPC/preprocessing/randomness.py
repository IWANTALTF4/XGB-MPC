import secrets
import numpy as np

SYSTEM_RANDOM = secrets.SystemRandom()


def random_below(high, count):


    if not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    bounds = np.asarray(high)
    if bounds.dtype.kind not in "iu" or np.any(bounds < 1) or np.any(bounds > 2**32):
        raise ValueError("bounds must be integers in [1, 2**32]")
    bounds = np.broadcast_to(bounds, (count,)).astype(np.uint64, copy=False)
    if count == 0:
        return np.empty(0, dtype=np.uint32)
    threshold = np.uint64(2**32) % bounds
    values = np.frombuffer(secrets.token_bytes(4 * count), dtype="<u4").astype(np.uint64)
    rejected = values < threshold
    while np.any(rejected):
        positions = np.flatnonzero(rejected)
        values[positions] = np.frombuffer(
            secrets.token_bytes(4 * len(positions)), dtype="<u4"
        )
        rejected = values < threshold
    return (values % bounds).astype(np.uint32)


def random_bits(shape):
    count = int(np.prod(shape))
    raw = secrets.token_bytes((count + 7) // 8)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:count].reshape(shape)


def permutation(size):
    values = list(range(size))
    SYSTEM_RANDOM.shuffle(values)
    return np.asarray(values, dtype=np.int64)
