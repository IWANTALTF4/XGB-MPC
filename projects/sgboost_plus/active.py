from __future__ import annotations
from .runtime.checkpoints import TreeMeter

from argparse import Namespace
import json
import time
import numpy as np
from .runtime.math import sigmoid
from .runtime.data import load_partition, local_candidates, transform, alignment
from .runtime.results import save_role, evaluate
from .runtime.wire import connect, listen, accept_all, counts
from .bfv import (compute_split_gains, compression_mode,
                  unpack_masked_aggregates, encrypt_aggregate_inputs,
                  local_modular_aggregates, node_batching, unpack_layer_aggregates)


def run_active(args: Namespace, config: dict) -> None:

    import tenseal as ts

    parameters = config["parameters"]
    mode = compression_mode(config)
    batching = node_batching(config)
    result_stats = dict(result_ciphertexts=0, result_ciphertext_bytes=0)
    party_id = config["active"]
    plaintext_modulus = config["bfv_plain_modulus"]
    gradient_scale = parameters["scale"]
    if parameters["min_leaf"] != 1:
        raise ValueError(
            "Distributed BFV path requires min_leaf=1; no extra count disclosure"
        )
    if config["train_rows"] * gradient_scale >= plaintext_modulus // 4:
        raise ValueError("Increase BFV modulus or reduce scale/rows")

    started_at = time.perf_counter()
    partition = load_partition(args.partition, active=True)
    if partition["meta"]["party"] != party_id or not partition["meta"]["active"]:
        raise ValueError("Wrong active partition")
    candidate_descriptors, train_buckets = local_candidates(
        partition["x_train"], partition["meta"]["feature_names"], parameters["bins"]
    )
    test_buckets = transform(partition["x_test"], candidate_descriptors)
    (args.output / f"party_{party_id}.candidates.json").write_text(
        json.dumps(candidate_descriptors, indent=2)
    )

    listener = listen(config["active_address"])
    cloud_channel = connect(config["cloud_address"], "active")
    owner_channels = accept_all(
        listener, [f"owner_{i}" for i in range(config["parties"]) if i != party_id]
    )
    active_bucket_shares = {}
    for i in range(config["parties"]):
        if i == party_id:
            continue
        message = owner_channels[f"owner_{i}"].recv()
        if message["meta"]["alignment"] != alignment(partition["train_ids"]):
            raise ValueError("Sample IDs differ")
        active_bucket_shares[i] = message["share"]
    private_context = ts.context(
        ts.SCHEME_TYPE.BFV,
        poly_modulus_degree=config["bfv_poly_degree"],
        plain_modulus=plaintext_modulus,
        n_threads=1,
    )
    private_context.generate_galois_keys()
    cloud_channel.send(
        dict(
            public_context=private_context.serialize(save_secret_key=False),
            alignment=alignment(partition["train_ids"]),
        )
    )
    assert cloud_channel.recv() == "ready"
    setup_seconds = time.perf_counter() - started_at
    setup_traffic = counts([cloud_channel, *owner_channels.values()])
    for channel in [cloud_channel, *owner_channels.values()]:
        channel.send(dict(op="train_start"))
    meter=TreeMeter(args.output,'active',lambda:[cloud_channel,*owner_channels.values()],['cloud',*[f'owner_{i}' for i in range(config['parties']) if i!=party_id]])
    meter.start()
    training_started_at = time.perf_counter()
    train_margin = np.zeros(len(partition["y_train"]))
    forest = []
    node_calls = 0

    def grow_tree(gradients, hessians, members, depth, update):


        nonlocal node_calls
        root = {}
        frontier = [(1, root, members, depth)]

        def finish_leaf(node, rows, total_g, total_h):
            weight = -total_g / (total_h + parameters["reg_lambda"])
            update[rows] = weight
            node.update(weight=weight, samples=len(rows))

        while frontier:
            pending = []
            for node_id, node, membership, current_depth in frontier:
                rows = np.flatnonzero(membership)
                total_g = float(gradients[rows].sum() / gradient_scale)
                total_h = float(hessians[rows].sum() / gradient_scale)
                if current_depth >= parameters["depth"] or len(rows) < 2:
                    finish_leaf(node, rows, total_g, total_h)
                    continue
                node_g, node_h = gradients * membership, hessians * membership
                scores = compute_split_gains(node_g @ train_buckets / gradient_scale,
                                             node_h @ train_buckets / gradient_scale,
                                             total_g, total_h, parameters)
                j = int(np.argmax(scores)) if len(scores) else 0
                command = dict(node=node_id, members=membership, total_g=total_g,
                               total_h=total_h, own_best=dict(owner=party_id, candidate=j,
                               gain=float(scores[j]) if len(scores) else -float("inf")))
                pending.append((command, node, rows, current_depth))
            next_frontier = []
            groups = [pending] if batching == "layer" else [[item] for item in pending]
            for group in groups:
                if not group:
                    continue
                commands = [item[0] for item in group]
                if batching == "layer":
                    cloud_channel.send(dict(op="layer", nodes=commands))
                else:
                    cloud_channel.send(dict(commands[0], op="node"))
                message = cloud_channel.recv()
                if mode == "packed":
                    if batching == "layer":
                        entries = unpack_layer_aggregates(private_context, message)
                    else:
                        entries = [(commands[0]["node"], pid, j, g, h)
                                   for pid, j, g, h in unpack_masked_aggregates(private_context, message)]
                    result_stats["result_ciphertexts"] += len(message["blocks"])
                    result_stats["result_ciphertext_bytes"] += sum(map(len, message["blocks"]))
                else:
                    result_stats["result_ciphertexts"] += 2 * len(message)
                    result_stats["result_ciphertext_bytes"] += sum(len(g) + len(h) for _, _, g, h in message)
                    entries = []
                    for key, j, g, h in message:
                        node_id, pid = key if batching == "layer" else (commands[0]["node"], key)
                        entries.append((node_id, pid, j,
                                        ts.bfv_vector_from(private_context, g).decrypt()[0],
                                        ts.bfv_vector_from(private_context, h).decrypt()[0]))
                expected = {(cmd["node"], pid, j) for cmd in commands
                            for pid, share in active_bucket_shares.items() for j in range(share.shape[1])}
                if {(n, p, j) for n, p, j, _, _ in entries} != expected or len(entries) != len(expected):
                    raise ValueError("Missing/duplicate layer aggregate candidates")
                completed = {}
                by_node_owner = {}
                for node_id, pid, j, g, h in entries:
                    by_node_owner.setdefault((node_id, pid), []).append((j, g, h))
                for command in commands:
                    node_id = command["node"]


                    aggregates = {pid: ([0]*share.shape[1], [0]*share.shape[1])
                                  for pid, share in active_bucket_shares.items()}
                    node_g = gradients * command["members"]
                    node_h = hessians * command["members"]
                    for pid in active_bucket_shares:
                        items = by_node_owner.get((node_id, pid), [])
                        if not items:
                            continue
                        indices = [item[0] for item in items]
                        share = active_bucket_shares[pid][:, indices]
                        local_g = local_modular_aggregates(node_g, share, plaintext_modulus)
                        local_h = local_modular_aggregates(node_h, share, plaintext_modulus)
                        for pos, (j, g, h) in enumerate(items):
                            aggregates[pid][0][j] = (int(g) + int(local_g[pos])) % plaintext_modulus
                            aggregates[pid][1][j] = (int(h) + int(local_h[pos])) % plaintext_modulus
                    completed[node_id] = aggregates
                cloud_channel.send(completed if batching == "layer" else completed[commands[0]["node"]])
                response = cloud_channel.recv()
                results = response if batching == "layer" else {commands[0]["node"]: response}
                if set(results) != {cmd["node"] for cmd in commands}:
                    raise ValueError("Missing/duplicate layer split decisions")
                for command, node, rows, current_depth in group:
                    node_id = command["node"]
                    best = results[node_id]
                    node_calls += 1
                    if best["gain"] <= 0 or not np.isfinite(best["gain"]):
                        finish_leaf(node, rows, command["total_g"], command["total_h"])
                        continue
                    pid, j = best["owner"], best["candidate"]
                    membership = command["members"]
                    if pid == party_id:
                        left = membership & train_buckets[:, j]
                    else:
                        recovered = (active_bucket_shares[pid][:, j] + best["share"]) % plaintext_modulus
                        if not np.isin(recovered, [0, 1]).all():
                            raise AssertionError("Invalid recovered bucket")
                        left = membership & recovered.astype(bool)
                    if not left.any() or left.sum() == len(rows):
                        raise AssertionError("Empty winning child")
                    left_node, right_node = {}, {}
                    node.update(owner=pid, candidate=j, samples=len(rows), gain=best["gain"],
                                left=left_node, right=right_node)
                    next_frontier.extend([(node_id*2, left_node, left, current_depth+1),
                                          (node_id*2+1, right_node, membership & ~left, current_depth+1)])
            frontier = next_frontier
        return root


    for t in range(parameters["trees"]):
        probabilities = sigmoid(train_margin)
        gradients = np.rint(
            (probabilities - partition["y_train"]) * gradient_scale
        ).astype(np.int64)
        hessians = np.rint(probabilities * (1 - probabilities) * gradient_scale).astype(
            np.int64
        )


        cloud_channel.send(
            dict(
                op="tree",
                g=encrypt_aggregate_inputs(private_context, gradients, config["bfv_poly_degree"], compact=True),
                h=encrypt_aggregate_inputs(private_context, hessians, config["bfv_poly_degree"], compact=True),
            )
        )
        update = np.zeros(len(train_margin))
        forest.append(
            grow_tree(gradients, hessians, np.ones(len(train_margin), bool), 0, update)
        )
        train_margin += parameters["learning_rate"] * update
        meter.record(t+1)
        print(f'BFV distributed tree {t+1}/{parameters["trees"]}', flush=True)
    training_seconds = time.perf_counter() - training_started_at
    cloud_channel.send(dict(op="training_done"))
    assert cloud_channel.recv() == "done"
    training_end_traffic = counts([cloud_channel, *owner_channels.values()])
    for channel in owner_channels.values():
        channel.send(dict(op="prediction_start"))
    prediction_start = time.perf_counter()
    margin = np.zeros(len(partition["test_ids"]))

    def predict_tree(node, rows):

        if "weight" in node:
            return np.full(len(rows), node["weight"])
        owner_id, candidate_index = node["owner"], node["candidate"]
        if owner_id == party_id:
            left = test_buckets[rows, candidate_index]
        else:
            channel = owner_channels[f"owner_{owner_id}"]
            channel.send(dict(op="predict", candidate=candidate_index, rows=rows))
            left = channel.recv()
        result = np.empty(len(rows))
        result[left] = predict_tree(node["left"], rows[left])
        result[~left] = predict_tree(node["right"], rows[~left])
        return result

    for tree in forest:
        margin += parameters["learning_rate"] * predict_tree(
            tree, np.arange(len(margin))
        )
    prediction_seconds = time.perf_counter() - prediction_start
    for channel in [cloud_channel, *owner_channels.values()]:
        channel.send(dict(op="stop"))
    report = dict(
        algorithm="SGBoost+",
        execution_mode="distributed_real_bfv",
        parameters=parameters,
        train_rows=config["train_rows"],
        test_rows=config["test_rows"],
        data_parties=config["parties"],
        processes=config["parties"] + 1,
        source_sha256=config["source_sha256"],
        setup_seconds=setup_seconds,
        training_seconds=training_seconds,
        prediction_seconds=prediction_seconds,
        node_calls=node_calls,
        ciphertext_compression=mode,
        compression_scope="homomorphic candidate G/H sum-then-pack; separate integer G/H joint encoding not implemented",
        packing_stats=result_stats,
        node_batching=batching,
        inference="distributed_owner_local_predicates; not oblivious Algorithm 2",
        limitations=[
            "G/H encrypted separately; no integer joint encoding",
            "fixed-point quantization",
            "owner routing reveals paths",
            "plaintext node membership disclosed to cloud (existing protocol variant)",
        ],
    )
    evaluate(
        args.output, partition["test_ids"], partition["y_test"], sigmoid(margin), report
    )
    (args.output / "model.routing.json").write_text(
        json.dumps(
            dict(trees=forest, learning_rate=parameters["learning_rate"]), indent=2
        )
    )
    save_role(
        args.output,
        "active",
        dict(
            **counts([cloud_channel, *owner_channels.values()]),
            setup_seconds=setup_seconds,
            training_seconds=training_seconds,
            prediction_seconds=prediction_seconds,
            features_held=partition["x_train"].shape[1],
            labels_held=True,
            opened_files=[
                str(args.partition / f)
                for f in ["metadata.json", "features.npz", "labels.npz"]
            ],
            setup_traffic=setup_traffic,
            training_end_traffic=training_end_traffic,
        ),
    )
    for channel in [cloud_channel, *owner_channels.values()]:
        channel.close()
    listener.close()
