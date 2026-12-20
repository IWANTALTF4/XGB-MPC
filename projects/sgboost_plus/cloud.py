from __future__ import annotations
from .runtime.checkpoints import TreeMeter

from argparse import Namespace
from contextlib import ExitStack
import os
from .candidates import CandidatePool
import secrets
import time
import numpy as np
from .runtime.results import save_role
from .runtime.wire import listen, accept_all, counts
from .bfv import decode_signed, compute_split_gains, compression_mode, pack_masked_aggregates, masked_dot, node_batching, pack_layer_aggregates


def run_cloud(args: Namespace, config: dict) -> None:
    with ExitStack() as stack:
        _run_cloud(args, config, stack)


def _run_cloud(args, config, stack):

    import tenseal as ts

    parameters = config["parameters"]
    mode = compression_mode(config)
    batching = node_batching(config)
    packing_stats = dict(candidates=0, uncompressed_result_ciphertexts=0, result_ciphertexts=0,
                         result_ciphertext_bytes=0)
    plaintext_modulus = config["bfv_plain_modulus"]
    started_at = time.perf_counter()

    expected = ["active"] + [
        f"owner_{i}" for i in range(config["parties"]) if i != config["active"]
    ]
    listener = listen(config["cloud_address"])
    channels = accept_all(listener, expected)
    active_channel = channels["active"]
    cloud_bucket_shares = {}
    alignment_hash = None
    for party_id in range(config["parties"]):
        if party_id == config["active"]:
            continue
        message = channels[f"owner_{party_id}"].recv()
        cloud_bucket_shares[party_id] = message["share"]
        if alignment_hash is None:
            alignment_hash = message["meta"]["alignment"]
        if message["meta"]["alignment"] != alignment_hash:
            raise ValueError("Unaligned owners")
    init = active_channel.recv()
    if init["alignment"] != alignment_hash:
        raise ValueError("Active/owner sample mismatch")

    public_context = ts.context_from(init["public_context"], n_threads=1)
    if public_context.is_private():
        raise ValueError("Cloud received a secret BFV key")
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    workers = min(int(os.getenv('VFL_BFV_WORKERS', '1')), max(1, available - 1),
                  sum(share.shape[1] for share in cloud_bucket_shares.values()))
    pool = CandidatePool(stack, workers, init['public_context']) if workers > 1 else None
    active_channel.send("ready")
    setup_seconds = time.perf_counter() - started_at
    setup_traffic = counts(channels.values())
    meter=TreeMeter(args.output,'cloud',lambda:list(channels.values()))
    if pool:
        meter.worker_cpu = pool.cpu_seconds
    timer = None
    encrypted_gradients = None
    encrypted_hessians = None
    while True:
        command = active_channel.recv()
        if command["op"] == "train_start":
            timer = time.perf_counter()
            continue
        if command["op"] == "tree":


            if pool:
                pool.load_tree(command['g'], command['h'])
                encrypted_gradients = encrypted_hessians = []
                continue
            encrypted_gradients = [
                ts.bfv_vector_from(public_context, p) for p in command["g"]
            ]
            encrypted_hessians = [
                ts.bfv_vector_from(public_context, p) for p in command["h"]
            ]
            continue
        if command["op"] == "training_done":
            training_seconds = time.perf_counter() - timer
            active_channel.send("done")
            training_end_traffic = counts(channels.values())
            continue
        if command["op"] == "stop":
            break
        if command["op"] not in ("node", "layer"):
            raise ValueError(command["op"])
        is_layer = command["op"] == "layer"
        if is_layer != (batching == "layer"):
            raise ValueError("Active/cloud node batching configuration mismatch")
        commands = command["nodes"] if is_layer else [command]
        node_ids = [node["node"] for node in commands]
        if not commands or len(set(node_ids)) != len(node_ids):
            raise ValueError("Empty/duplicate layer node IDs")
        if encrypted_gradients is None or encrypted_hessians is None:
            raise ValueError("Node arrived before tree gradients")
        masks = {}
        def candidates_for_layer():
            for node in commands:
                node_id = node["node"]
                members = np.asarray(node["members"], dtype=bool)
                masks[node_id] = {}
                for party_id, train_buckets in cloud_bucket_shares.items():
                    gradient_masks, hessian_masks = [], []
                    for j in range(train_buckets.shape[1]):
                        rg, rh = secrets.randbelow(plaintext_modulus), secrets.randbelow(plaintext_modulus)
                        gradient_masks.append(rg)
                        hessian_masks.append(rh)
                        yield (node_id, party_id, j), train_buckets[:, j] * members, rg, rh
                    masks[node_id][party_id] = (gradient_masks, hessian_masks)
        def encrypted_items():
            degree = config['bfv_poly_degree']
            if pool:
                yield from pool.evaluate(candidates_for_layer(), public_context, degree)
                return
            for key, column, rg, rh in candidates_for_layer():
                yield (*key, masked_dot(encrypted_gradients, column, degree, rg),
                       masked_dot(encrypted_hessians, column, degree, rh))
        candidates = len(commands) * sum(share.shape[1] for share in cloud_bucket_shares.values())
        packing_stats["candidates"] += candidates
        packing_stats["uncompressed_result_ciphertexts"] += 2 * candidates
        if mode == "packed":
            if is_layer:
                message = pack_layer_aggregates(encrypted_items(), config["bfv_poly_degree"])
            else:
                message = pack_masked_aggregates(((p, j, g, h) for _, p, j, g, h in encrypted_items()), config["bfv_poly_degree"])
            packing_stats["result_ciphertexts"] += len(message["blocks"])
            packing_stats["result_ciphertext_bytes"] += sum(map(len, message["blocks"]))
        else:
            message = [((n, p) if is_layer else p, j, g.serialize(), h.serialize()) for n, p, j, g, h in encrypted_items()]
            packing_stats["result_ciphertexts"] += 2 * candidates
            packing_stats["result_ciphertext_bytes"] += sum(len(g) + len(h) for _, _, g, h in message)
        active_channel.send(message)
        combined = active_channel.recv()
        completed = combined if is_layer else {commands[0]["node"]: combined}
        if set(completed) != set(node_ids):
            raise ValueError("Missing/duplicate node completions")
        decisions = {}
        for node in commands:
            node_id = node["node"]
            aggregates = completed[node_id]
            if set(aggregates) != set(cloud_bucket_shares):
                raise ValueError("Missing/unknown owner completion")
            best = dict(node["own_best"])
            for party_id, (masked_g, masked_h) in aggregates.items():
                rg, rh = masks[node_id][party_id]
                if len(masked_g) != len(rg) or len(masked_h) != len(rh):
                    raise ValueError("Missing/extra candidate completions")
                left_g = np.array([decode_signed(x-r, plaintext_modulus) / parameters["scale"]
                                   for x, r in zip(masked_g, rg)])
                left_h = np.array([decode_signed(x-r, plaintext_modulus) / parameters["scale"]
                                   for x, r in zip(masked_h, rh)])
                scores = compute_split_gains(left_g, left_h, node["total_g"], node["total_h"], parameters)
                if len(scores):
                    j = int(np.argmax(scores))
                    if float(scores[j]) > best["gain"]:
                        best = dict(owner=party_id, candidate=j, gain=float(scores[j]))
            if best["owner"] != config["active"] and best["gain"] > 0:
                best["share"] = cloud_bucket_shares[best["owner"]][:, best["candidate"]]
            decisions[node_id] = best
        active_channel.send(decisions if is_layer else decisions[commands[0]["node"]])
    save_role(
        args.output,
        "cloud",
        dict(
            **counts(channels.values()),
            setup_seconds=setup_seconds,
            training_seconds=training_seconds,
            prediction_seconds=0,
            features_held=0,
            labels_held=False,
            opened_files=[],
            secret_key_received=public_context.is_private(),
            ciphertext_compression=mode,
            packing_stats=packing_stats,
            candidate_workers=workers,
            node_batching=batching,
            setup_traffic=setup_traffic,
            training_end_traffic=training_end_traffic,
        ),
    )
    for channel in channels.values():
        channel.close()
    listener.close()
