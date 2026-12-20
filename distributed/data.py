from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np


def bins_for_paper_splits(max_splits):


    max_splits = int(max_splits)
    if max_splits < 1:
        raise ValueError("max_splits must be at least 1")
    return max_splits + 1


def local_candidates(x, names, bins):


    descriptors = []
    for j, name in enumerate(names):
        values = np.unique(x[:, j])
        if len(values) < 2:
            continue
        cuts = (
            values[:-1] + (values[1:] - values[:-1]) / 2
            if len(values) <= bins
            else np.unique(np.quantile(x[:, j], np.arange(1, bins) / bins))
        )
        for cut in cuts:
            b = x[:, j] < cut
            if b.any() and not b.all():
                descriptors.append(
                    dict(local_feature=j, feature=name, threshold=float(cut))
                )
    return descriptors, transform(x, descriptors)


def transform(x, descriptors):
    if not descriptors:
        return np.empty((len(x), 0), dtype=bool)
    return np.column_stack(
        [x[:, d["local_feature"]] < d["threshold"] for d in descriptors]
    )


def load_partition(path, active=False):
    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text())
    with np.load(path / "features.npz") as f:
        out = dict(
            meta=meta,
            x_train=f["train"],
            x_test=f["test"],
            train_ids=f["train_ids"],
            test_ids=f["test_ids"],
        )
    if active:
        with np.load(path / "labels.npz") as f:
            out.update(y_train=f["train"], y_test=f["test"])
    return out


def alignment(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def guard_partition(partition, labels=False):

    root = Path(partition).resolve() if partition else None
    opened = []

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.suffix not in (".npz", ".csv"):
            return
        flags = args[2]
        if flags is not None and (flags & os.O_ACCMODE) == os.O_WRONLY:
            return
        if (
            root is None
            or not path.is_relative_to(root)
            or (path.name == "labels.npz" and not labels)
        ):
            raise PermissionError(
                f"Worker cannot read data outside its partition: {path}"
            )
        opened.append(str(path))

    sys.addaudithook(audit)
    return opened
