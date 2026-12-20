"""POST-EXPERIMENT numerical audit. Only this offline checker reads all partitions.

Reconstructs debug model shares after the experiment to check every selected split,
leaf weight and final prediction against direct local calculations. Never used by workers.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.experiment import sigmoid
from distributed.data import load_partition, local_candidates, transform

ROOT = Path(__file__).resolve().parents[1]


def scalar_reconstruct(values, modulus, fraction_bits):
    z = 0
    for i, value in enumerate(values):
        xi = i + 1
        coefficient = 1
        for j in range(len(values)):
            xj = j + 1
            if j != i:
                coefficient = coefficient * (-xj) * pow(xi - xj, -1, modulus) % modulus
        z = (z + int(value) * coefficient) % modulus
    if z > modulus // 2:
        z -= modulus
    return z / 2**fraction_bits


def decode_shared_trees(output, count):
    files = [
        json.loads((output / f"party_{i}.model_shares.json").read_text())
        for i in range(count)
    ]
    modulus = int(files[0]["field_modulus"])
    fraction = files[0]["fraction_bits"]

    def decode(nodes):
        if "weight_share" in nodes[0]:
            return dict(
                weight=scalar_reconstruct(
                    [n["weight_share"] for n in nodes], modulus, fraction
                )
            )
        vector = np.array(
            [
                scalar_reconstruct(
                    [n["selector_shares"][j] for n in nodes], modulus, fraction
                )
                for j in range(len(nodes[0]["selector_shares"]))
            ]
        )
        expected = np.eye(len(vector))[np.argmax(vector)]
        np.testing.assert_allclose(vector, expected, atol=1e-8)
        return dict(
            candidate=int(np.argmax(vector)),
            left=decode([n["left"] for n in nodes]),
            right=decode([n["right"] for n in nodes]),
        )

    return [
        decode([f["trees"][i] for f in files]) for i in range(len(files[0]["trees"]))
    ]


def check(name, output, cfg, data):
    p = cfg["parameters"]
    parts = []
    bs = []
    bts = []
    offsets = {}
    offset = 0
    for pid in range(cfg["parties"]):
        part = load_partition(data / f"party_{pid}", active=pid == cfg["active"])
        parts.append(part)
        desc = json.loads((output / f"party_{pid}.candidates.json").read_text())
        b = transform(part["x_train"], desc)
        offsets[pid] = offset
        offset += b.shape[1]
        bs.append(b)
        bts.append(transform(part["x_test"], desc))
        if pid != cfg["active"]:
            assert not (data / f"party_{pid}/labels.npz").exists()
    b = np.concatenate(bs, axis=1)
    bt = np.concatenate(bts, axis=1)
    y = parts[cfg["active"]]["y_train"]
    raw = np.zeros(len(y))
    margin = np.zeros(cfg["test_rows"])
    if name == "SGBoost+":
        trees = json.loads((output / "model.routing.json").read_text())["trees"]
    else:
        trees = decode_shared_trees(output, (cfg["parties"] - 1) // 2 + 1)
    checked_nodes = 0
    max_leaf_error = 0
    for tree in trees:
        prob = sigmoid(raw)
        g = prob - y
        h = prob * (1 - prob)
        if name == "SGBoost+":
            g = np.rint(g * p["scale"]) / p["scale"]
            h = np.rint(h * p["scale"]) / p["scale"]
        update = np.zeros(len(y))
        test_update = np.zeros(cfg["test_rows"])

        def walk(node, rows, test_rows):
            nonlocal checked_nodes, max_leaf_error
            total_g = g[rows].sum()
            total_h = h[rows].sum()
            if "weight" in node:
                expected = -total_g / (total_h + p["reg_lambda"])
                error = abs(node["weight"] - expected)
                max_leaf_error = max(max_leaf_error, error)
                if error > 1e-6:
                    raise AssertionError(f"{name} leaf differs by {error}")
                update[rows] = node["weight"]
                test_update[test_rows] = node["weight"]
                return
            checked_nodes += 1
            gl = g[rows] @ b[rows]
            hl = h[rows] @ b[rows]
            gr = total_g - gl
            hr = total_h - hl
            if name == "SGBoost+":
                scores = (
                    0.5
                    * (
                        gl**2 / (hl + p["reg_lambda"])
                        + gr**2 / (hr + p["reg_lambda"])
                        - total_g**2 / (total_h + p["reg_lambda"])
                    )
                    - p["gamma"]
                )
                scores[(hl <= 1e-10) | (hr <= 1e-10)] = -np.inf
                j = offsets[node["owner"]] + node["candidate"]
            else:
                scores = (
                    gl**2 * (2 * total_h - hl) ** 2 + gr**2 * (2 * total_h - hr) ** 2
                )
                counts = b[rows].sum(axis=0)
                scores[
                    (counts < p["min_leaf"]) | (len(rows) - counts < p["min_leaf"])
                ] = -1
                j = node["candidate"]
            if not np.isclose(scores[j], scores.max(), rtol=1e-8, atol=1e-6):
                raise AssertionError(
                    f"{name} selected gain {scores[j]}, maximum {scores.max()}"
                )
            left = b[rows, j]
            test_left = bt[test_rows, j]
            walk(node["left"], rows[left], test_rows[test_left])
            walk(node["right"], rows[~left], test_rows[~test_left])

        walk(tree, np.arange(len(y)), np.arange(cfg["test_rows"]))
        raw += p["learning_rate"] * update
        margin += p["learning_rate"] * test_update
    with (output / "predictions.csv").open() as f:
        records = list(csv.DictReader(f))
        pred = np.array([float(r["probability"]) for r in records])
    error = float(np.max(np.abs(pred - sigmoid(margin))))
    if error > 1e-7:
        raise AssertionError(f"{name} network predictions differ by {error}")
    report = dict(
        algorithm=name,
        verified_internal_nodes=checked_nodes,
        max_leaf_error=max_leaf_error,
        max_prediction_error=error,
        validation="post-experiment reconstruction; not a training role",
    )
    (output / "numerical_validation.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "data/partitions/default/config.json"
    )
    parser.add_argument("--run-name", default="distributed")
    a = parser.parse_args()
    cfg = json.loads(a.experiment.read_text())
    reports = [
        check(
            name,
            ROOT / "artifacts/results" / name / a.run_name,
            cfg,
            a.experiment.parent,
        )
        for name in ["SGBoost+"]
    ]
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
