"""实验后独立复算 XGB_MPC；此程序会读全部分片，不属于训练角色。"""

from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment import sigmoid
from common.paths import ROOT, PARTITIONS, RESULTS
from distributed.data import load_partition
from XGB_MPC.preprocessing.data import bucketing
from XGB_MPC.preprocessing.objective import split_gain


def validate(experiment, output, private_parameters=None):
    config = json.loads(Path(experiment).read_text())
    parameters = dict(config["parameters"])
    if private_parameters is None and (Path(output) / "private/active_parameters.json").exists():
        private_parameters = Path(output) / "private/active_parameters.json"
    if private_parameters is not None:
        parameters.update(json.loads(Path(private_parameters).read_text()))
    if "reg_lambda" not in parameters:
        raise ValueError("Offline audit requires active-only --private-parameters")
    metrics = json.loads((Path(output) / "metrics.json").read_text())
    approximate = metrics.get("selection_mode") == "split_score"

    score_tolerance = metrics.get("selection_parameters", {}).get("score_tolerance", metrics.get("score_tolerance", 0))
    gain_tolerance = max(1e-5, score_tolerance / 2) if approximate else 1e-5
    data_root = Path(experiment).parent
    partitions = [
        load_partition(data_root / f"party_{i}", active=i == config["active"])
        for i in range(config["parties"])
    ]
    all_columns = [
        j for part in partitions for j in part["meta"]["global_feature_indices"]
    ]
    if len(set(all_columns)) != len(all_columns):
        raise AssertionError("Feature ownership overlaps")
    train = np.zeros((config["train_rows"], max(all_columns) + 1))
    test = np.zeros((config["test_rows"], max(all_columns) + 1))
    for i, part in enumerate(partitions):
        columns = part["meta"]["global_feature_indices"]
        train[:, columns] = part["x_train"]
        test[:, columns] = part["x_test"]
        if i != config["active"] and (data_root / f"party_{i}/labels.npz").exists():
            raise AssertionError("Passive partition contains labels")
    buckets, _, _, thresholds = bucketing(train, parameters["bins"])
    labels = partitions[config["active"]]["y_train"]
    native_model = None
    if metrics.get("execution_mode", "").startswith("distributed_ckks_native"):
        native_model = json.loads((Path(output) / "model.json").read_text())
        used = set()
        def encode(index):
            if not isinstance(index, int) or index < 0 or index >= len(native_model["nodes"]) or index in used:
                raise AssertionError("Invalid, reused or cyclic native tree pointer")
            used.add(index)
            node = native_model["nodes"][index]
            if node["leaf"]:
                if not np.isfinite(node["weight"]):
                    raise AssertionError("Nonfinite native leaf")
                return dict(weight=node["weight"])
            return dict(owner=node["owner"], local_feature=node["feature"],
                        global_feature=node["global_feature"], bucket=node["bucket"],
                        threshold=node["threshold"], left=encode(node["left"]), right=encode(node["right"]))
        model = dict(trees=[encode(root) for root in native_model["roots"]], base_margin=0.0)
        if len(used) != len(native_model["nodes"]):
            raise AssertionError("Unreachable native model nodes")
    else:
        model = json.loads((Path(output) / "model.routing.json").read_text())
    train_margin = np.full(len(labels), model["base_margin"])
    test_margin = np.full(len(test), model["base_margin"])
    node_count = 0
    max_weight_error = 0.0
    max_gain_gap = 0.0
    owners = set()
    for tree in model["trees"]:
        probabilities = sigmoid(train_margin)
        gradients = probabilities - labels
        hessians = probabilities * (1 - probabilities)
        update = np.zeros(len(train))
        test_update = np.zeros(len(test))

        def walk(node, rows, test_rows, depth=0):
            nonlocal node_count, max_weight_error, max_gain_gap
            total_g = gradients[rows].sum()
            total_h = hessians[rows].sum()
            if "weight" in node:
                if depth < parameters["depth"] and len(rows) >= 2:
                    gl = np.cumsum(
                        np.einsum("n,fnb->fb", gradients[rows], buckets[:, rows, :]),
                        axis=1,
                    )
                    hl = np.cumsum(
                        np.einsum("n,fnb->fb", hessians[rows], buckets[:, rows, :]),
                        axis=1,
                    )
                    gains = split_gain(
                        gl, hl, total_g, total_h, parameters["reg_lambda"]
                    ) - parameters.get("gamma", 0.0)
                    gains[(hl <= 1e-6) | (total_h - hl <= 1e-6)] = -np.inf
                    if float(np.max(gains)) > gain_tolerance:
                        raise AssertionError(
                            "Premature leaf despite a positive valid split gain"
                        )
                expected = (
                    -parameters["learning_rate"]
                    * total_g
                    / (total_h + parameters["reg_lambda"])
                )
                error = abs(node["weight"] - expected)
                max_weight_error = max(max_weight_error, error)
                if error > 1e-8:
                    raise AssertionError(f"Leaf differs by {error}")
                update[rows] = node["weight"]
                test_update[test_rows] = node["weight"]
                return
            node_count += 1
            owners.add(node["owner"])
            if (
                partitions[node["owner"]]["meta"]["global_feature_indices"][
                    node["local_feature"]
                ]
                != node["global_feature"]
            ):
                raise AssertionError(
                    "Owner/local/global feature mapping is inconsistent"
                )
            histogram_g = np.einsum("n,fnb->fb", gradients[rows], buckets[:, rows, :])
            histogram_h = np.einsum("n,fnb->fb", hessians[rows], buckets[:, rows, :])
            left_g = np.cumsum(histogram_g, axis=1)
            left_h = np.cumsum(histogram_h, axis=1)
            scores = split_gain(
                left_g, left_h, total_g, total_h, parameters["reg_lambda"]
            )
            scores[(left_h <= 1e-10) | (total_h - left_h <= 1e-10)] = -np.inf
            score = float(scores[node["global_feature"], node["bucket"]])
            gap = float(scores.max() - score)
            max_gain_gap = max(max_gain_gap, gap)
            if gap > max(gain_tolerance, abs(float(scores.max())) * 1e-6):
                raise AssertionError(f"CKKS chosen gain differs from maximum by {gap}")
            expected_threshold = thresholds[node["global_feature"], node["bucket"]]
            if node["threshold"] != expected_threshold:
                raise AssertionError("Wrong owner threshold")
            left = train[rows, node["global_feature"]] < node["threshold"]
            test_left = test[test_rows, node["global_feature"]] < node["threshold"]
            if not left.any() or left.all():
                raise AssertionError("Empty child")
            walk(node["left"], rows[left], test_rows[test_left], depth + 1)
            walk(node["right"], rows[~left], test_rows[~test_left], depth + 1)

        walk(tree, np.arange(len(train)), np.arange(len(test)))
        train_margin += update
        test_margin += test_update
    if native_model is not None:
        np.testing.assert_allclose(train_margin, native_model["train_margins"], rtol=0, atol=1e-8)
    with (Path(output) / "predictions.csv").open() as handle:
        predictions = list(csv.DictReader(handle))
    actual = np.array([float(row["probability"]) for row in predictions])
    if actual.shape != test_margin.shape or np.any(~np.isfinite(actual)):
        raise AssertionError("Invalid prediction count or probability")
    error = float(np.max(np.abs(actual - sigmoid(test_margin))))
    if error > 1e-10:
        raise AssertionError(f"Distributed prediction differs by {error}")
    report = dict(
        verified_internal_nodes=node_count,
        max_leaf_error=max_weight_error,
        max_selected_gain_gap=max_gain_gap,
        max_prediction_error=error,
        selection_mode=metrics.get("selection_mode", "field_mpc"),
        gain_tolerance=gain_tolerance,
        winning_owner_ids=sorted(owners),
        validation="offline post-experiment; reads all partitions",
    )
    (Path(output) / "numerical_validation.json").write_text(
        json.dumps(report, indent=2)
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=PARTITIONS / "config.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "XGB_MPC/distributed")
    parser.add_argument("--private-parameters", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            validate(args.experiment, args.output, args.private_parameters), indent=2
        )
    )


if __name__ == "__main__":
    main()
