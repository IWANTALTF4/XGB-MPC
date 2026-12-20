import numpy as np


def compression_mode(config):
    import os
    mode = os.getenv("VFL_SGBOOST_COMPRESSION", config.get("sgboost_plus", {}).get("compression", "packed"))
    if mode not in ("none", "packed"):
        raise ValueError("Unknown SGBoost+ ciphertext compression mode")
    return mode


def pack_masked_aggregates(entries, capacity):


    from tenseal import sealapi as seal
    if capacity < 1:
        raise ValueError("Positive packing capacity required")
    order, blocks, sizes = [], [], []
    evaluator = encoder = keys = first_slot = None
    pending, used = [], 0

    def combine():
        right_size, right = pending.pop()
        left_size, left = pending.pop()
        if left_size == slots // 2:
            evaluator.rotate_columns_inplace(right, keys)
        else:
            evaluator.rotate_rows_inplace(right, -left_size, keys)
        evaluator.add_inplace(left, right)
        pending.append((left_size + right_size, left))

    def flush():
        while len(pending) > 1:
            combine()
        size, ciphertext = pending.pop()
        blocks.append(_save_seal_ciphertext(ciphertext))
        sizes.append(size)


    for owner, candidate, gradient, hessian in entries:
        if gradient.size() != 1 or hessian.size() != 1:
            raise ValueError("Expected scalar masked aggregates")
        order.append((owner, candidate))
        if evaluator is None:
            context = gradient.context()
            seal_context = context.data.seal_context()
            encoder, evaluator = seal.BatchEncoder(seal_context), seal.Evaluator(seal_context)
            slots = encoder.slot_count()
            if capacity > slots:
                raise ValueError("Capacity exceeds BFV slot count")
            first_slot = seal.Plaintext()
            encoder.encode([1] + [0] * (slots - 1), first_slot)
            keys = context.data.galois_keys()
        for vector in (gradient, hessian):
            value = _move_scalar(evaluator, keys, slots, first_slot, vector, 0)
            pending.append((1, value))
            while len(pending) > 1 and pending[-2][0] == pending[-1][0]:
                combine()
            used += 1
            if used == capacity:
                flush()
                used = 0
    if used:
        flush()
    return dict(layout="bfv_masked_scalars_v1", order=order, blocks=blocks, sizes=sizes)


def node_batching(config):
    mode = config.get("sgboost_plus", {}).get("node_batching", "layer")
    if mode not in ("node", "layer"):
        raise ValueError("SGBoost+ node_batching must be node or layer")
    return mode


def pack_layer_aggregates(entries, capacity):

    message = pack_masked_aggregates(
        (((node, owner), candidate, g, h) for node, owner, candidate, g, h in entries),
        capacity,
    )
    message["layout"] = "bfv_layer_masked_scalars_v1"
    return message


def unpack_layer_aggregates(private_context, message):
    if message.get("layout") != "bfv_layer_masked_scalars_v1":
        raise ValueError("Unknown layer aggregate packing layout")
    base = dict(message, layout="bfv_masked_scalars_v1")
    return [(node, owner, candidate, g, h)
            for (node, owner), candidate, g, h in unpack_masked_aggregates(private_context, base)]

def _move_scalar(evaluator, keys, slots, first_slot, vector, position):
    if not 0 <= position < slots:
        raise ValueError("Invalid BFV destination slot")
    value = vector.ciphertext()[0]
    evaluator.multiply_plain_inplace(value, first_slot)
    row, column = divmod(position, slots // 2)
    if column:
        evaluator.rotate_rows_inplace(value, -column, keys)
    if row:
        evaluator.rotate_columns_inplace(value, keys)
    return value


def unpack_masked_aggregates(private_context, message):

    from tenseal import sealapi as seal
    if message.get("layout") != "bfv_masked_scalars_v1":
        raise ValueError("Unknown aggregate packing layout")
    if len(message["blocks"]) != len(message["sizes"]):
        raise ValueError("Invalid aggregate block count")
    values = []
    context = private_context.data.seal_context()
    encoder = seal.BatchEncoder(context)
    decryptor = private_context.data.decryptor()
    for payload, size in zip(message["blocks"], message["sizes"]):
        if not 1 <= size <= encoder.slot_count():
            raise ValueError("Invalid aggregate block size")
        ciphertext = _load_seal_ciphertext(context, payload)
        if decryptor.invariant_noise_budget(ciphertext) <= 0:
            raise ArithmeticError("BFV packing exhausted noise budget")
        plaintext = seal.Plaintext()
        decryptor.decrypt(ciphertext, plaintext)
        values.extend(map(int, encoder.decode_int64(plaintext)[:size]))
    if len(values) != 2 * len(message["order"]) or len(set(map(tuple, message["order"]))) != len(message["order"]):
        raise ValueError("Invalid aggregate candidate mapping")
    return [(owner, candidate, values[2*i], values[2*i+1])
            for i, (owner, candidate) in enumerate(message["order"])]


def _save_seal_ciphertext(ciphertext):


    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory(prefix="sgboost-bfv-") as directory:
        path = Path(directory) / "ciphertext.seal"
        ciphertext.save(str(path))
        return path.read_bytes()


def _load_seal_ciphertext(context, payload):
    import tempfile
    from pathlib import Path
    from tenseal import sealapi as seal
    with tempfile.TemporaryDirectory(prefix="sgboost-bfv-") as directory:
        path = Path(directory) / "ciphertext.seal"
        path.write_bytes(payload)
        ciphertext = seal.Ciphertext()
        ciphertext.load(context, str(path))
        return ciphertext


def encrypt_aggregate_inputs(context, values, degree, *, compact=False):


    import tenseal as ts
    row_size = degree // 2
    if degree <= 0 or degree % 2 or len(values) == 0:
        raise ValueError("Expected a positive even BFV degree and nonempty inputs")
    if compact and len(values) < row_size:
        row_size = 1 << (len(values) - 1).bit_length()
    blocks = []
    for start in range(0, len(values), row_size):
        block = values[start:start + row_size].tolist()
        block.extend([0] * (row_size - len(block)))
        blocks.append(ts.bfv_vector(context, block).serialize())
    return blocks


def masked_dot(chunks, shares, degree, mask):


    row_size = degree // 2
    if degree <= 0 or degree % 2 or not chunks or not shares.ndim == 1:
        raise ValueError("Expected BFV blocks and a one-dimensional share vector")
    if len(shares) == 0 or (len(shares) + row_size - 1) // row_size != len(chunks):
        raise ValueError("Sample shares do not match the encrypted block count")
    if len(chunks) == 1 and chunks[0].size() == 1 << (len(shares) - 1).bit_length():
        row_size = chunks[0].size()
    result = None
    for i, encrypted in enumerate(chunks):
        if encrypted.size() != row_size:
            raise ValueError("Encrypted sample blocks must be padded to one BFV row")
        block = shares[i*row_size:(i+1)*row_size].tolist()
        block.extend([0] * (row_size - len(block)))
        product = encrypted * block
        if result is None:
            result = product
        else:
            result += product
    return result.sum() + [mask]


def add_local_aggregate(masked_cloud_sum, scaled_values, bucket_share, modulus):

    return (int(masked_cloud_sum) + sum(int(x) * int(b) for x, b in zip(scaled_values, bucket_share))) % modulus


def local_modular_aggregates(scaled_values, bucket_shares, modulus):


    values = np.asarray(scaled_values, dtype=np.int64)
    shares = np.asarray(bucket_shares, dtype=np.int64)
    limit = np.iinfo(np.int64).max
    if values.ndim != 1 or shares.ndim != 2 or len(values) != shares.shape[0]:
        raise ValueError("Expected a sample vector and aligned candidate shares")
    if not 1 < modulus <= limit // 2:
        raise ValueError("Modulus must allow adding two residues in int64")
    result = np.zeros(shares.shape[1], dtype=np.int64)
    if not len(values) or not shares.shape[1]:
        return result
    magnitude = max(abs(int(values.min())), abs(int(values.max())))
    share_magnitude = max(abs(int(shares.min())), abs(int(shares.max())))
    bound = magnitude * share_magnitude
    if bound == 0:
        return result
    block_rows = limit // bound
    if block_rows == 0:
        return np.array([
            sum(int(x)*int(y) for x, y in zip(values, column)) % modulus
            for column in shares.T
        ], dtype=np.int64)
    for start in range(0, len(values), block_rows):
        partial = values[start:start+block_rows] @ shares[start:start+block_rows]
        result = (result + partial % modulus) % modulus
    return result


def complete_masked_aggregate(
    private_context,
    encrypted_sum: bytes,
    scaled_values: np.ndarray,
    local_bucket_share: np.ndarray,
    plaintext_modulus: int,
) -> int:


    import tenseal as ts

    masked_cloud_sum = int(
        ts.bfv_vector_from(private_context, encrypted_sum).decrypt()[0]
    )
    return add_local_aggregate(masked_cloud_sum, scaled_values, local_bucket_share, plaintext_modulus)


def decode_signed(value, plaintext_modulus):
    value = int(value) % plaintext_modulus
    return value - plaintext_modulus if value > plaintext_modulus // 2 else value


def compute_split_gains(
    left_gradients, left_hessians, total_gradient, total_hessian, parameters
):
    right_gradients = total_gradient - left_gradients
    right_hessians = total_hessian - left_hessians
    gain_scores = (
        0.5
        * (
            left_gradients**2 / (left_hessians + parameters["reg_lambda"])
            + right_gradients**2 / (right_hessians + parameters["reg_lambda"])
            - total_gradient
            * total_gradient
            / (total_hessian + parameters["reg_lambda"])
        )
        - parameters["gamma"]
    )
    gain_scores[(left_hessians <= 1e-10) | (right_hessians <= 1e-10)] = -np.inf
    return gain_scores
