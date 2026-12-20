from __future__ import annotations
from .runtime.checkpoints import TreeMeter

from argparse import Namespace
import json
import secrets
import time
import numpy as np
from .runtime.data import load_partition, local_candidates, alignment
from .runtime.results import save_role
from .runtime.wire import connect, counts


def run_passive(args: Namespace, config: dict) -> None:

    parameters = config["parameters"]
    party_id = args.party
    plaintext_modulus = config["bfv_plain_modulus"]
    started_at = time.perf_counter()
    partition = load_partition(args.partition)
    if partition["meta"]["party"] != party_id or partition["meta"]["active"]:
        raise ValueError("Wrong owner partition")
    candidate_descriptors, train_buckets = local_candidates(
        partition["x_train"], partition["meta"]["feature_names"], parameters["bins"]
    )


    order = list(range(len(candidate_descriptors)))
    secrets.SystemRandom().shuffle(order)
    candidate_descriptors = [candidate_descriptors[j] for j in order]
    train_buckets = train_buckets[:, order]
    (args.output / f"party_{party_id}.candidates.json").write_text(
        json.dumps(candidate_descriptors, indent=2)
    )

    cloud_bucket_share = np.array(
        [secrets.randbelow(plaintext_modulus) for _ in range(train_buckets.size)],
        dtype=np.int64,
    ).reshape(train_buckets.shape)
    active_bucket_share = (
        train_buckets.astype(np.int64) - cloud_bucket_share
    ) % plaintext_modulus
    active_channel = connect(config["active_address"], f"owner_{party_id}")
    cloud_channel = connect(config["cloud_address"], f"owner_{party_id}")
    metadata = dict(
        candidates=train_buckets.shape[1],
        rows=len(train_buckets),
        alignment=alignment(partition["train_ids"]),
    )
    active_channel.send(dict(meta=metadata, share=active_bucket_share))
    cloud_channel.send(dict(meta=metadata, share=cloud_bucket_share))
    setup_seconds = time.perf_counter() - started_at
    setup_traffic = counts([active_channel, cloud_channel])
    meter=TreeMeter(args.output,f'owner_{party_id}',lambda:[active_channel,cloud_channel])
    training_start = None
    training_seconds = prediction_seconds = 0
    while True:
        command = active_channel.recv()
        if command["op"] == "train_start":
            training_start = time.perf_counter()
        elif command["op"] == "prediction_start":
            training_seconds = time.perf_counter() - training_start
            prediction_start = time.perf_counter()
            training_end_traffic = counts([active_channel, cloud_channel])
        elif command["op"] == "predict":
            descriptor = candidate_descriptors[command["candidate"]]
            rows = command["rows"]
            active_channel.send(
                partition["x_test"][rows, descriptor["local_feature"]]
                < descriptor["threshold"]
            )
        elif command["op"] == "stop":
            prediction_seconds = time.perf_counter() - prediction_start
            break
        else:
            raise ValueError(command["op"])
    save_role(
        args.output,
        f"owner_{party_id}",
        dict(
            **counts([active_channel, cloud_channel]),
            setup_seconds=setup_seconds,
            training_seconds=training_seconds,
            prediction_seconds=prediction_seconds,
            features_held=partition["x_train"].shape[1],
            labels_held=False,
            opened_files=[
                str(args.partition / "features.npz"),
                str(args.partition / "metadata.json"),
            ],
            setup_traffic=setup_traffic,
            training_end_traffic=training_end_traffic,
        ),
    )
    active_channel.close()
    cloud_channel.close()
