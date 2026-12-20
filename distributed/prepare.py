"""Offline data dealer: creates aligned, disjoint feature files; labels only at active party."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import numpy as np
from common.experiment import parser, load_data


def main():
    p = parser(__doc__)
    p.set_defaults(rows=64, trees=1, depth=1, bins=3, min_leaf=1)
    p.add_argument(
        "--directory",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/partitions/default",
    )
    p.add_argument("--base-port", type=int, default=16400)
    p.add_argument("--scale", type=int, default=1000)
    p.add_argument("--active-feature-count",type=int,default=None)
    p.add_argument("--xgb-backend", choices=["ckks", "plain"], default="ckks")
    a = p.parse_args()
    x, xt, y, yt, names, train, test = load_data(a)
    active = a.parties - 1
    groups = np.array_split(np.arange(x.shape[1]), a.parties)
    if a.active_feature_count is not None:
        if not 0<a.active_feature_count<x.shape[1] or a.parties-1>x.shape[1]-a.active_feature_count:
            p.error('invalid fixed active feature allocation')
        boundary=x.shape[1]-a.active_feature_count
        groups=[*np.array_split(np.arange(boundary),a.parties-1),np.arange(boundary,x.shape[1])]
    a.directory.mkdir(parents=True, exist_ok=True)
    for pid, cols in enumerate(groups):
        dest = a.directory / f"party_{pid}"
        dest.mkdir(exist_ok=True)

        if pid != active and (dest / "labels.npz").exists():
            raise ValueError(
                "Use a new directory: inactive partition already contains labels"
            )
        np.savez_compressed(
            dest / "features.npz",
            train=x[:, cols],
            test=xt[:, cols],
            train_ids=train,
            test_ids=test,
        )
        if pid == active:
            np.savez_compressed(dest / "labels.npz", train=y, test=yt)
        (dest / "metadata.json").write_text(
            json.dumps(
                dict(
                    party=pid,
                    active=pid == active,
                    feature_names=[names[i] for i in cols],
                    global_feature_indices=cols.tolist(),
                ),
                indent=2,
            )
        )
    cfg = dict(
        parties=a.parties,
        active=active,
        train_rows=len(y),
        test_rows=len(yt),
        features=len(names),
        preprocessing=a.preprocessing,
        source_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
        parameters={
            k: getattr(a, k)
            for k in [
                "trees",
                "depth",
                "bins",
                "min_leaf",
                "learning_rate",
                "reg_lambda",
                "gamma",
                "seed",
                "scale",
            ]
        },
        mpc_addresses=[f"127.0.0.1:{a.base_port+i}" for i in range(a.parties)],
        active_address=["127.0.0.1", a.base_port + 20],
        cloud_address=["127.0.0.1", a.base_port + 21],
        bfv_plain_modulus=1099511480321,
        bfv_poly_degree=8192,
        xgb_mpc=dict(
            backend=a.xgb_backend,
            server1_address=["127.0.0.1", a.base_port + 30],
            server2_address=["127.0.0.1", a.base_port + 31],
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[60, 26, 60],
            global_scale=2**26,
        ),
        sgboost=dict(
            organizer_address=["127.0.0.1", a.base_port + 40],
            csp_address=["127.0.0.1", a.base_port + 41],

            fe_security_param=2048,
            she_k0=1024,
            she_k1=50,
            she_k2=200,
            max_gh=100,
        ),
        ezboost=dict(
            server1_address=["127.0.0.1", a.base_port + 50],
            server2_address=["127.0.0.1", a.base_port + 51],
            mpc_address=["127.0.0.1", a.base_port + 52],
            active_address=["127.0.0.1", a.base_port + 53],
        ),
    )
    if a.active_feature_count is not None:
        cfg['partitioning']={'active_feature_count':a.active_feature_count,'policy':'fixed active columns; redistribute remaining columns across passive owners'}
    (a.directory / "config.json").write_text(json.dumps(cfg, indent=2))
    np.savez_compressed(a.directory / "split.npz", train=train, test=test)
    print(a.directory.resolve() / "config.json")


if __name__ == "__main__":
    main()
