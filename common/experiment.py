from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, f1_score

ROOT = Path(__file__).resolve().parents[1]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


class Candidates:
    def __init__(self, x, names, parties, bins):


        self.features, self.thresholds, self.owners = [], [], []
        self.names = names

        groups = np.array_split(np.arange(x.shape[1]), parties)
        self.groups = [g.tolist() for g in groups]
        for owner, group in enumerate(groups):
            for j in group:
                values = np.unique(x[:, j])
                if len(values) < 2:
                    continue
                if len(values) <= bins:
                    cuts = values[:-1] + (values[1:] - values[:-1]) / 2
                else:
                    cuts = np.unique(np.quantile(x[:, j], np.arange(1, bins) / bins))
                for threshold in cuts:
                    b = x[:, j] < threshold
                    if b.any() and not b.all():
                        self.features.append(int(j))
                        self.thresholds.append(float(threshold))
                        self.owners.append(owner)
        self.features = np.array(self.features, dtype=int)
        self.thresholds = np.array(self.thresholds)
        self.owners = np.array(self.owners, dtype=int)
        if not len(self.features):
            raise ValueError("No valid candidate split in training data")
        self.matrix = self.transform(x)

    def transform(self, x):
        return x[:, self.features] < self.thresholds

    def metadata(self):
        return [
            {
                "feature": self.names[j],
                "feature_index": int(j),
                "threshold": float(t),
                "owner": int(o),
            }
            for j, t, o in zip(self.features, self.thresholds, self.owners)
        ]


def parser(name):
    p = argparse.ArgumentParser(description=name)
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data/raw/default of credit card clients.csv",
    )
    p.add_argument("--label", default=None, help="Defaults to last column")
    p.add_argument(
        "--rows",
        type=int,
        default=0,
        help="0 = all rows; stratified subsampling otherwise",
    )
    p.add_argument("--trees", type=int, default=10)
    p.add_argument(
        "--depth", type=int, default=3, help="Number of split levels; leaves at depth D"
    )
    p.add_argument("--bins", type=int, default=16)
    p.add_argument("--parties", type=int, default=4)
    p.add_argument("--features", type=int, default=0, help="0 = all; first N source features")
    p.add_argument("--learning-rate", type=float, default=0.3)
    p.add_argument("--reg-lambda", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.0)
    p.add_argument("--min-leaf", type=int, default=5)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path, default=None)
    return p


def load_data(args):
    if args.trees < 1 or args.depth < 0 or args.bins < 2 or args.min_leaf < 1:
        raise ValueError("trees >= 1, depth >= 0, bins >= 2, min-leaf >= 1 required")
    if args.reg_lambda <= 0 or args.learning_rate <= 0 or not 0 < args.test_size < 1:
        raise ValueError("Positive lambda/learning-rate and 0 < test-size < 1 required")
    with args.data.open(encoding="utf-8-sig", newline="") as f:
        sample = f.read(8192)
        f.seek(0)
        delimiter = ";" if sample.splitlines()[0].count(";") > sample.splitlines()[0].count(",") else ","
        reader = csv.reader(f, delimiter=delimiter)
        header = next(reader)
    try:
        data = np.loadtxt(args.data, delimiter=delimiter, skiprows=1, encoding="utf-8-sig", ndmin=2)
        categorical = False
    except ValueError:
        with args.data.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, delimiter=delimiter)
            next(reader)
            data = np.asarray(list(reader))
        categorical = True
    label = args.label or header[-1]
    target = header.index(label)
    cols = [
        i
        for i, name in enumerate(header)
        if i != target and name.strip().lower() != "id"
    ]
    features = getattr(args, "features", 0)
    if features < 0 or features > len(cols):
        raise ValueError("features must be 0 or at most the source feature count")
    if features:
        cols = cols[:features]
    names = [header[i] for i in cols]
    if args.parties < 2 or args.parties > len(cols):
        raise ValueError("parties must be between 2 and the number of features")
    x, y = data[:, cols], data[:, target]
    if categorical:
        if set(np.unique(y)) == {"no", "yes"}:
            y = (y == "yes").astype(float)
        else:
            y = y.astype(float)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Only binary labels 0/1 are supported")
    ids = np.arange(len(y))
    if args.rows:
        if args.rows < 10 or args.rows > len(y):
            raise ValueError("rows must be 0 or between 10 and dataset size")
        if args.rows < len(y):
            ids, _ = train_test_split(
                ids, train_size=args.rows, random_state=args.seed, stratify=y
            )
    train, test = train_test_split(
        ids, test_size=args.test_size, random_state=args.seed, stratify=y[ids]
    )
    x_train, x_test = x[train], x[test]
    encoding = {}
    if categorical:
        numeric_train = np.empty(x_train.shape, dtype=float)
        numeric_test = np.empty(x_test.shape, dtype=float)
        for j, name in enumerate(names):
            try:
                numeric_train[:, j] = x_train[:, j].astype(float)
                numeric_test[:, j] = x_test[:, j].astype(float)
            except ValueError:
                vocabulary = sorted(set(x_train[:, j]))
                mapping = {value: i for i, value in enumerate(vocabulary)}
                numeric_train[:, j] = [mapping[v] for v in x_train[:, j]]
                numeric_test[:, j] = [mapping.get(v, -1) for v in x_test[:, j]]
                encoding[name] = mapping
        x_train, x_test = numeric_train, numeric_test
    if not all(np.isfinite(v).all() for v in (x_train, x_test, y)):
        raise ValueError("Missing/nonfinite numeric values require an explicit policy")
    args.preprocessing = dict(delimiter=delimiter, categorical_encoding="train-only sorted ordinal; unseen=-1",
                              categories=encoding, feature_names=names)
    return x_train, x_test, y[train], y[test], names, train, test


def predict_tree(node, matrix):
    if "weight" in node:
        return np.full(len(matrix), node["weight"])
    left = matrix[:, node["split"]]
    out = np.empty(len(matrix))
    out[left] = predict_tree(node["left"], matrix[left])
    out[~left] = predict_tree(node["right"], matrix[~left])
    return out


def finish(
    args,
    name,
    model,
    candidates,
    x_test,
    y_test,
    train_ids,
    test_ids,
    elapsed,
    extra=None,
):
    output = args.output or ROOT / "artifacts/results" / name / "reference"
    output.mkdir(parents=True, exist_ok=True)
    prob = model.predict_proba(x_test)
    report = dict(
        algorithm=name,
        execution_mode=model.execution_mode,
        train_rows=len(train_ids),
        test_rows=len(test_ids),
        features=len(candidates.names),
        candidates=len(candidates.features),
        seed=args.seed,
        accuracy=float(accuracy_score(y_test, prob >= 0.5)),
        auc=float(roc_auc_score(y_test, prob)),
        f1=float(f1_score(y_test, prob >= 0.5, zero_division=0)),
        log_loss=float(log_loss(y_test, prob)),
        training_seconds=elapsed,
        source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        parameters={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    )
    if extra:
        report.update(extra)
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )

    (output / "model.debug.json").write_text(
        json.dumps(
            dict(
                trees=model.trees,
                learning_rate=args.learning_rate,
                candidates=candidates.metadata(),
                artifact="PLAINTEXT LOCAL DEBUG MODEL; contains split metadata",
            ),
            indent=2,
        )
    )
    np.savez_compressed(output / "split.npz", train=train_ids, test=test_ids)
    with (output / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_row", "label", "probability"])
        writer.writerows(zip(test_ids.tolist(), y_test.tolist(), prob.tolist()))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report
