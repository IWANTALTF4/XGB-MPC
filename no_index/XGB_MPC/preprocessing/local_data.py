from dataclasses import dataclass
import json
import numpy as np
from distributed.data import alignment, load_partition
from .mixing import OwnerMixing
from .data import (
    bucketing,
    index_generator,
)


@dataclass
class LocalData:
    partition: dict
    bucket_a: np.ndarray
    bucket_s: np.ndarray
    index: np.ndarray | None
    thresholds: np.ndarray
    targets: list
    mixing: OwnerMixing

    def active_payload(self):
        return dict(
            bucket_a=self.mixing.to_active(self.bucket_a),
            row_permutations=self.mixing.rows,
            server_columns=self.mixing.server_columns,
            feature_indices=self.partition["meta"]["global_feature_indices"],
            train_alignment=alignment(self.partition["train_ids"]),
            test_alignment=alignment(self.partition["test_ids"]),
        )

    def server_payload(self, helper):
        return dict(
            bucket_s=self.mixing.to_server(self.bucket_s, helper),
            index=np.empty(0, dtype=np.uint32) if self.index is None else self.mixing.to_server(self.index, helper),
            column_alignment=self.mixing.alignment(helper),
            train_alignment=alignment(self.partition["train_ids"]),
            feature_count=self.bucket_a.shape[0],
        )


def prepare_local_data(cfg, targets, active=False):
    partition = load_partition(cfg.partition, active=active)
    if (
        partition["meta"]["party"] != cfg.party_id
        or partition["meta"]["active"] != active
    ):
        raise ValueError("The participant loaded an incorrect partition")
    true_bucket, bucket_a, bucket_s, thresholds = bucketing(
        partition["x_train"], cfg.bucket_num
    )
    rows = len(partition["train_ids"])
    index = None
    if targets is not None:
        targets = [(int(row), int(column)) for row, column in targets]
        if (
            len(targets) != rows
            or [row for row, _ in targets] != list(range(rows))
            or any(column < 0 or column >= cfg.bucket_num for _, column in targets)
        ):
            raise ValueError("Invalid active-generated target index vector")
        index = index_generator(bucket_s, true_bucket, targets, seed=None)
    result = LocalData(
        partition=partition,
        bucket_a=bucket_a,
        bucket_s=bucket_s,
        index=index,
        thresholds=thresholds,
        targets=targets,
        mixing=OwnerMixing.generate(rows, cfg.bucket_num),
    )
    descriptors = [
        dict(local_feature=j, feature=name, thresholds=thresholds[j].tolist())
        for j, name in enumerate(partition["meta"]["feature_names"])
    ]
    (cfg.output / f"party_{cfg.party_id}.candidates.json").write_text(
        json.dumps(descriptors, indent=2)
    )
    return result
