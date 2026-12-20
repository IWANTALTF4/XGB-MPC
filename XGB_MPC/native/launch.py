"""Supervised native XGB_MPC; direct score disclosure to A is the default."""

import argparse
import json
import os
import struct
import subprocess
import sys
import hashlib
import math
import signal
import time
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "artifacts/build/xgb_mpc_native/xgb_mpc_role"


def put_u32(out, value):
    out.write(struct.pack("<I", value))


def put_u64(out, value):
    out.write(struct.pack("<Q", value))


def put_f64(out, value):
    out.write(struct.pack("<d", value))


def put_str(out, value):
    data = value.encode()
    put_u64(out, len(data))
    out.write(data)


def write_plan(path, plan):
    with open(path, "wb") as out:
        put_str(out, plan["role"])
        put_u32(out, plan["party"])
        put_u32(out, plan["parties"])
        put_u32(out, plan["active"])
        put_str(out, plan["active_host"])
        put_u32(out, plan["active_port"])
        put_str(out, plan["server1_host"])
        put_u32(out, plan["server1_port"])
        put_str(out, plan["server2_host"])
        put_u32(out, plan["server2_port"])
        put_u32(out, plan["train_rows"])
        put_u32(out, plan["test_rows"])
        put_u32(out, plan["tree_num"])
        put_u32(out, plan["tree_depth"])
        put_u32(out, plan["bucket_num"])
        put_u32(out, plan["candidate_bins"])
        put_u32(out, plan["feature_count"])
        put_f64(out, plan["learning_rate"])
        put_f64(out, plan["lambda_value"])
        put_f64(out, plan["gamma"])
        put_f64(out, plan["score_tolerance"])
        put_u32(out, plan["packing"])
        put_u32(out, plan["poly_modulus_degree"])
        put_u32(out, plan["first_mod_size"])
        put_u32(out, plan["scale_mod_size"])
        put_u32(out, plan["last_mod_size"])
        put_u32(out, int(plan.get("direct_selection", True)))
        put_u32(out, int(plan.get("bit_packing", True)))
        put_u32(out, int(plan.get('layer_packing',False)))
        put_u32(out, plan.get('fraction_bits',16)); put_u32(out,plan.get('mask_bits',48))
        put_u32(out, plan.get('multiplicative_depth',1))


def put_u8(out, value):
    out.write(struct.pack("<B", value))


def put_array(out, dtype, values):
    """Serialize a numpy array as rank, dims, then raw little-endian bytes."""
    import numpy as np

    values = np.asarray(values)
    names = {"u8": "uint8", "u32": "uint32", "u64": "uint64", "i32": "int32", "f64": "float64"}
    put_u32(out, values.ndim)
    for dim in values.shape:
        put_u32(out, int(dim))
    out.write(np.ascontiguousarray(values).astype(names[dtype]).tobytes())


def prepare_inputs(experiment, output, private_file=None, seed=None):
    """Offline role inputs; reuses the Python bucketing/index/mixing code.

    owner_<pid>.bin and active.bin mirror the payloads that the Python roles
    exchange over the wire (active_payload / server_payload(helper)).
    """
    sys.path.insert(0, str(ROOT))
    import numpy as np

    from XGB_MPC.preprocessing.config import Config
    from XGB_MPC.preprocessing.data import generate_random_indices
    from XGB_MPC.preprocessing.private_config import role_configurations
    from XGB_MPC.preprocessing.local_data import prepare_local_data

    config = json.loads(experiment.read_text())
    data_dir = experiment.parent
    public_config, private_params = role_configurations(config, output, private_file)
    parties, active = config["parties"], config["active"]
    bucket_num = config["parameters"]["bins"]
    targets = generate_random_indices(config["train_rows"], bucket_num)

    datas = {}
    for pid in range(parties):
        cfg = Config(
            Path(public_config), output, party_id=pid,
            partition=data_dir / f"party_{pid}",
            private_parameters=Path(private_params),
        )
        datas[pid] = prepare_local_data(cfg, targets, active=(pid == active))

    owner_files = {}
    for pid in range(parties):
        if pid == active:
            continue
        data = datas[pid]
        n_features, n_samples, n_buckets = data.bucket_a.shape
        payload = data.active_payload()
        share0, share1 = data.server_payload(0), data.server_payload(1)
        with open(output / f"owner_{pid}.bin", "wb") as out:
            put_u32(out, n_features)
            put_u32(out, n_samples)
            put_u32(out, n_buckets)
            put_u32(out, len(data.partition["test_ids"]))
            put_array(out, "u8", payload["bucket_a"])
            put_array(out, "u64", payload["row_permutations"][0])
            put_array(out, "u64", payload["row_permutations"][1])
            put_array(out, "u64", payload["server_columns"][0])
            put_array(out, "u64", payload["server_columns"][1])
            put_array(out, "u64", payload["feature_indices"])
            put_array(out, "u8", share0["bucket_s"])
            put_array(out, "u32", share0["index"])
            put_array(out, "u64", share0["column_alignment"])
            put_array(out, "u8", share1["bucket_s"])
            put_array(out, "u32", share1["index"])
            put_array(out, "u64", share1["column_alignment"])
            put_array(out, "f64", data.thresholds)
            put_array(out, "f64", data.partition["x_train"])
            put_array(out, "f64", data.partition["x_test"])
        owner_files[pid] = output / f"owner_{pid}.bin"
        owner_files[pid].chmod(0o600)

    active_data = datas[active]
    with open(output / "active.bin", "wb") as out:
        put_u32(out, parties)
        put_u32(out, active)
        put_u32(out, config["train_rows"])
        put_u32(out, config["test_rows"])
        put_array(out, "u8", active_data.partition["y_train"])
        put_array(out, "u8", active_data.partition["y_test"])
        put_u32(out, active_data.bucket_a.shape[0])
        put_array(out, "f64", active_data.thresholds)
        put_array(out, "f64", active_data.partition["x_train"])
        put_array(out, "f64", active_data.partition["x_test"])
        for pid in range(parties):
            payload = datas[pid].active_payload()
            put_u32(out, datas[pid].bucket_a.shape[0])
            put_array(out, "u8", payload["bucket_a"])
            put_array(out, "u64", payload["row_permutations"][0])
            put_array(out, "u64", payload["row_permutations"][1])
            put_array(out, "u64", payload["server_columns"][0])
            put_array(out, "u64", payload["server_columns"][1])
            put_array(out, "u64", payload["feature_indices"])


        for helper in (0, 1):
            share = active_data.server_payload(helper)
            put_array(out, "u8", share["bucket_s"])
            put_array(out, "u32", share["index"])
            put_array(out, "u64", share["column_alignment"])


        put_array(out, "u32", np.asarray([t[1] for t in targets], dtype=np.uint32))

    (output / "active.bin").chmod(0o600)
    return owner_files, output / "active.bin"


def effective_config(experiment, output, private_parameters=None, histogram_layout=None):
    from XGB_MPC.preprocessing.config import Config
    from XGB_MPC.preprocessing.private_config import role_configurations
    config = json.loads(Path(experiment).read_text())
    public, private = role_configurations(config, output, private_parameters)
    cfg = Config(public, output, party_id=config["active"],
                 partition=Path(experiment).parent / f"party_{config['active']}", private_parameters=private)
    layout=histogram_layout if histogram_layout is not None else config['xgb_mpc'].get('native_histogram_layout','layer' if cfg.ciphertext_packing else 'bucket')
    if layout not in ('layer','bucket') or (layout=='layer' and not cfg.ciphertext_packing):
        raise ValueError('layer histogram layout requires ciphertext packing')
    cfg.histogram_layout=layout
    cfg.multiplicative_depth=2 if layout=='layer' else 1
    if layout=='layer':
        if cfg.ckks_parameters['poly_modulus_degree']!=8192:
            raise ValueError('whole-layer layout uses fixed ring dimension 8192')
        cfg.real_fraction_bits,cfg.real_mask_bits=24,56
        cfg.ckks_parameters=dict(poly_modulus_degree=8192,coeff_mod_bit_sizes=[60,48,48],global_scale=2**48)
    if cfg.crypto_backend != "ckks" or not cfg.approximate:
        raise ValueError("native backend requires CKKS split_score")
    if (cfg.real_fraction_bits,cfg.real_mask_bits) not in ((16,48),(24,56)):
        raise ValueError('unsupported native fixed-point parameters')
    bits = cfg.ckks_parameters["coeff_mod_bit_sizes"]
    if len(bits) != 3 or (layout=='bucket' and bits[0] != bits[2]) or cfg.ckks_parameters["global_scale"] != 2**bits[1]:
        raise ValueError("native CKKS requires [first, scale, first] bits and global_scale=2^scale")
    if not 0 <= config["active"] < config["parties"] or not 2 <= config["parties"] <= config["features"]:
        raise ValueError("native backend requires at least one feature per data party")
    if not 1 <= cfg.tree_num <= 1000 or not 0 <= cfg.tree_depth - 1 <= 12:
        raise ValueError("native bounds: 1..1000 trees and 0..12 split levels")
    return config, cfg


def native_selection(config, override=None):
    mode = override if override is not None else config['xgb_mpc'].get('native_split_selection', 'direct')
    if mode not in ('direct', 'shamir'):
        raise ValueError('native_split_selection must be direct or shamir')
    return mode


def native_wire_codec(config, override=None):
    codec = override if override is not None else config['xgb_mpc'].get('native_wire_codec', 'bits')
    if codec not in ('bits','none'):
        raise ValueError('native_wire_codec must be bits or none')
    return codec


def build_plans(experiment, output, private_parameters=None, split_selection=None, wire_codec=None,histogram_layout=None):
    config, cfg = effective_config(experiment, output, private_parameters,histogram_layout)
    bits = cfg.ckks_parameters["coeff_mod_bit_sizes"]
    common = dict(parties=cfg.parties, active=cfg.active_id,
        active_host=cfg.active_host, active_port=cfg.port_active,
        server1_host=cfg.server1_host, server1_port=cfg.port_server1,
        server2_host=cfg.server2_host, server2_port=cfg.port_server2,
        train_rows=cfg.train_rows, test_rows=cfg.test_rows, tree_num=cfg.tree_num,
        tree_depth=cfg.tree_depth, bucket_num=cfg.bucket_num, candidate_bins=cfg.candidate_bins,
        feature_count=config["features"], learning_rate=cfg.learning_rate,
        lambda_value=0.0, gamma=0.0, score_tolerance=cfg.score_tolerance,
        packing=int(cfg.ciphertext_packing), poly_modulus_degree=cfg.ckks_parameters["poly_modulus_degree"],
        first_mod_size=bits[0], scale_mod_size=bits[1], last_mod_size=bits[2],
        direct_selection=native_selection(config, split_selection)=='direct',
        bit_packing=native_wire_codec(config,wire_codec)=='bits',layer_packing=cfg.histogram_layout=='layer',
        fraction_bits=cfg.real_fraction_bits,mask_bits=cfg.real_mask_bits,multiplicative_depth=cfg.multiplicative_depth)
    roles = [dict(role="active", party=cfg.active_id, **common)]
    roles[0].update(lambda_value=cfg.lambda_value, gamma=cfg.gamma)
    roles += [dict(role="owner", party=pid, **common) for pid in cfg.passive_ids]
    roles += [dict(role=role, party=0, **common) for role in ("server1", "server2")]
    plans = {}
    for index, plan in enumerate(roles):
        parent = output / "private" if plan["role"] == "active" else output
        path = parent / f"plan_{index}_{plan['role']}_{plan['party']}.bin"
        write_plan(path, plan)
        path.chmod(0o600)
        plans[f"{plan['role']}_{plan['party']}"] = path
    return plans


def compile_selection_schedules(experiment):
    """Content-addressed source prevents reuse of stale selection circuits.

    Later layer shapes are compiled by A as needed, including partial layers.
    All compilation time is reported separately from protocol training time.
    """
    mp = ROOT / "tools/native/MP-SPDZ-0.4.3"
    source = (ROOT / "XGB_MPC/native/programs/selection.mpc").read_bytes()
    name = "xgb_select_" + hashlib.sha256(source).hexdigest()[:16]
    destination = mp / "Programs/Source" / (name + ".mpc")
    if not destination.exists():
        destination.write_bytes(source)
    config = json.loads(Path(experiment).read_text())
    c = config["features"] * (config["parameters"]["bins"] - 1)
    if config["parameters"]["depth"] and not (mp / "Programs/Schedules" / f"{name}-1-{c}.sch").exists():
        subprocess.run([str(ROOT / ".venv-crypto/bin/python"), "compile.py", name, "1", str(c)],
                       cwd=mp, check=True, stdout=subprocess.DEVNULL)
    return name


def collect_metrics(experiment, output, network=None, timings=None, private_parameters=None, split_selection=None, wire_codec=None,histogram_layout=None):
    import numpy as np
    from sklearn.metrics import roc_auc_score, f1_score, log_loss
    config, cfg = effective_config(experiment, output, private_parameters,histogram_layout)
    selection = native_selection(config, split_selection)
    codec = native_wire_codec(config,wire_codec)
    bits = codec=='bits'
    index_width = max(1,(cfg.bucket_num-1).bit_length()) if bits else 32
    with np.load(Path(experiment).parent / f"party_{cfg.active_id}" / "labels.npz") as handle:
        labels = handle["test"]
    data = np.atleast_1d(np.genfromtxt(output / "predictions.csv", delimiter=",", names=True))
    p = np.asarray(data["probability"], dtype=float)
    if (p.shape != labels.shape or not np.array_equal(data["row"], np.arange(len(labels)))
        or not np.array_equal(data["label"], labels) or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1))):
        raise ValueError("invalid or misaligned native predictions")
    roles = [json.loads((output / "active.json").read_text()),
             *[json.loads((output / f"owner_{pid}.json").read_text()) for pid in cfg.passive_ids],
             json.loads((output / "server1.json").read_text()), json.loads((output / "server2.json").read_text())]
    app_sent = sum(r["sent_bytes"] for r in roles)
    app_received = sum(r["received_bytes"] for r in roles)
    if app_sent != app_received:
        raise RuntimeError("native application send/receive counts disagree")
    mpc_sent = mpc_received = 0
    if network is not None:
        if app_sent != sum(network.sent["application"]):
            raise RuntimeError("application counter disagrees with relay")
        if [r["sent_bytes"] for r in roles] != network.sent["application"]:
            raise RuntimeError("per-role native counters disagree with relay")
        mpc_sent, mpc_received = sum(network.sent["mpc"]), sum(network.received["mpc"])
        if mpc_sent != mpc_received:
            raise RuntimeError("MPC send/receive counters disagree")
        if selection=='direct' and mpc_sent:
            raise RuntimeError('direct selection unexpectedly used MPC traffic')
        for i, role in enumerate(roles):
            role.update(mpc_sent_bytes=network.sent["mpc"][i], mpc_received_bytes=network.received["mpc"][i])
            (output / f"{role['role']}.json").write_text(json.dumps(role, indent=2))
    timings = timings or {}
    active = roles[0]
    setup_bytes = sum(r.get("setup_sent_bytes", 0) for r in roles)
    training_bytes = sum(r.get("training_sent_bytes", 0) for r in roles) + mpc_sent
    breakdown=dict(gradient_shares=active.get('gradient_share_wire_bytes',0),
        layer_inputs=active.get('layer_input_wire_bytes',0),
        histogram_ciphertexts=sum(r.get('histogram_wire_bytes',0) for r in roles),
        candidate_ciphertexts=active.get('candidate_ciphertext_wire_bytes',0),
        candidate_scores=sum(r.get('score_wire_bytes',0) for r in roles),
        split_queries=active.get('split_query_wire_bytes',0),
        split_masks=sum(r.get('training_sent_bytes',0) for r in roles if r['role'].startswith('owner_')),
        mpc=mpc_sent)
    breakdown['other_control']=training_bytes-sum(breakdown.values())
    if breakdown['other_control']<0: raise RuntimeError('training communication categories overlap')
    dynamic_compile = active.get("selection_compile_seconds", 0.0)


    parameters = {k: v for k, v in config["parameters"].items() if k not in ("reg_lambda", "gamma")}
    execution = (f'distributed_ckks_native_split_score_{selection}_bits_v4' if bits else
                 'distributed_ckks_native_split_score_direct_v3' if selection=='direct' else
                 'distributed_ckks_native_split_score_v2')
    if cfg.histogram_layout=='layer': execution=f'distributed_ckks_native_split_score_{selection}_layer_v5'
    metrics = dict(algorithm="XGB_MPC", execution_mode=execution,
        selection_mode="split_score", ciphertext_packing=cfg.ciphertext_packing,
        split_selection=selection,
        security_backend=("OpenFHE CKKS + local argmax at active" if selection=='direct'
                          else "OpenFHE CKKS + MP-SPDZ 3-party Shamir, threshold 1"),
        active_score_disclosure=("all left/right candidate child scores; A knows candidate mapping"
                                 if selection=='direct' else "anonymous winner or stop marker only"),
        crypto_parameters=cfg.ckks_parameters,real_fraction_bits=cfg.real_fraction_bits,real_mask_bits=cfg.real_mask_bits,
        histogram_layout=cfg.histogram_layout,multiplicative_depth=cfg.multiplicative_depth,
        hybrid_large_digits=3 if cfg.multiplicative_depth>1 else 'OpenFHE default',
        training_message_breakdown=breakdown,
        histogram_ciphertexts=sum(r.get('histogram_ciphertexts',0) for r in roles),
        histogram_encoding='113-bit FFT from integer shares' if cfg.histogram_layout=='layer' else 'double',
        histogram_routing='fresh anonymous per-owner column permutation; independent original server spaces preserved' if cfg.histogram_layout=='layer' else 'per-bucket ciphertexts',
        histogram_protocol="indexed SAD with per-tree gradient-share reuse",
        index_sampling="uniform legal permutation without replacement per sample-feature row",
        wire_codec=codec,
        wire_encoding=dict(bucket_shares="1-bit packed" if bits else "dense uint8; uncompressed",
                           index_matrix=f"{index_width}-bit packed" if bits else "dense uint32; uncompressed",
                           membership_masks="1-bit packed" if bits else "dense uint8; uncompressed",
                           split_and_prediction_masks="1-bit packed" if bits else "dense uint8; uncompressed",
                           bucket_bits_per_element=1 if bits else 8,
                           index_bits_per_element=index_width,
                           packing_order="LSB-first; zero padding only at final byte" if bits else None),
        ckks_scaling_technique="FLEXIBLEAUTO", ckks_security_check="HEStd_128_classic",
        protocol_randomness="OS CSPRNG; dataset seed never seeds protocol secrets",
        score_tolerance=cfg.score_tolerance, parameters=parameters,
        private_parameters="private/active_parameters.json", data_parties=cfg.parties,
        protocol_roles=cfg.parties+2, native_role_processes=cfg.parties+2,
        mpc_subprocesses_peak=3 if mpc_sent else 0,
        processes=cfg.parties+2+(3 if mpc_sent else 0),
        train_rows=cfg.train_rows, test_rows=cfg.test_rows,
        accuracy=float(((p > .5).astype(int) == labels).mean()),
        auc=float(roc_auc_score(labels, p)) if len(np.unique(labels)) > 1 else None,
        f1=float(f1_score(labels, p > .5, zero_division=0)),
        log_loss=float(log_loss(labels, np.clip(p, 1e-15, 1-1e-15), labels=[0, 1])),
        preprocessing_seconds=timings.get("preprocessing_seconds", 0),
        protocol_setup_seconds=active["setup_seconds"],
        setup_seconds=active["setup_seconds"] + timings.get("preprocessing_seconds", 0) + timings.get("tls_setup_seconds", 0),
        tls_setup_seconds=timings.get("tls_setup_seconds", 0),
        training_seconds=active["training_seconds"] - dynamic_compile,
        training_wall_seconds=active["training_seconds"],
        training_cpu_seconds=sum(r.get("training_cpu_seconds", 0.0) for r in roles),
        training_cpu_by_role={r["role"]: r.get("training_cpu_seconds") for r in roles},
        training_cpu_definition="sum of role process CPU and their reaped MPC child CPU; excludes compiler CPU and blocked/sleep time; includes serialization and network processing",
        compilation_seconds=timings.get("compilation_seconds", 0) + dynamic_compile,
        prediction_seconds=active["prediction_seconds"],
        launcher_wall_seconds=timings.get("launcher_wall_seconds", 0),
        end_to_end_seconds=timings.get("end_to_end_seconds", 0),
        application_wire_bytes=app_sent + mpc_sent, total_received_bytes=app_received + mpc_received,
        setup_wire_bytes=setup_bytes, training_wire_bytes=training_bytes,
        post_training_wire_bytes=app_sent+mpc_sent-setup_bytes-training_bytes,
        transport_breakdown=dict(application_frames=app_sent, native_mpc=mpc_sent),
        byte_definition="sum of sends; application frames plus raw MPC relay bytes; excludes TCP/IP headers",
        network=timings.get("network", {}))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output / "complete.json").write_text(json.dumps(dict(status="success"), indent=2))
    return metrics


def terminate_groups(processes):
    from distributed.process_groups import signal_groups

    signal_groups({process.pid for _,process,_ in processes},signal.SIGTERM)
    deadline = time.monotonic() + 3
    for _, process, _ in processes:
        try:
            process.wait(timeout=max(.01, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    signal_groups({process.pid for _,process,_ in processes},signal.SIGKILL)
    for _, process, _ in processes:
        process.wait()


def prepare_tls(output):
    """Fresh run identities; do not reuse MP-SPDZ's global Player-Data keys."""
    openssl = Path("/opt/homebrew/opt/openssl@3/bin/openssl")
    if not openssl.exists():
        openssl = shutil.which("openssl")
    if not openssl:
        raise FileNotFoundError("OpenSSL executable is required for MPC TLS")
    directories = []
    for pid in range(3):
        directory = output / "private" / f"tls_P{pid}"
        directory.mkdir(mode=0o700)
        subprocess.run([str(openssl), "req", "-newkey", "rsa:2048", "-nodes", "-x509", "-days", "1",
            "-subj", f"/CN=P{pid}", "-out", str(directory / f"P{pid}.pem"),
            "-keyout", str(directory / f"P{pid}.key")], check=True, capture_output=True)
        (directory / f"P{pid}.key").chmod(0o600)
        directories.append(directory)
    for directory in directories:
        for pid, source in enumerate(directories):
            if directory != source:
                shutil.copy2(source / f"P{pid}.pem", directory / f"P{pid}.pem")
        subprocess.run([str(openssl), "rehash", str(directory)], check=True, capture_output=True)
    return directories


def launch(experiment, output, private_parameters=None, timeout=900,
           bandwidth_MBps=20, latency_ms=0, handshake_only=False, seed=None, split_selection=None, wire_codec=None,histogram_layout=None):
    from .network import NativeNetwork
    experiment, output = Path(experiment).resolve(), Path(output).resolve()
    if not math.isfinite(timeout) or timeout <= 0 or not math.isfinite(bandwidth_MBps) or bandwidth_MBps < 0 or not math.isfinite(latency_ms) or latency_ms < 0:
        raise ValueError("invalid native timeout or network configuration")
    if not BINARY.exists():
        raise FileNotFoundError(f"Build XGB_MPC/native first: {BINARY}")
    if (output / "run_manifest.json").exists() or (output / "metrics.json").exists() or (output / "active.bin").exists():
        raise FileExistsError(f"Native output already used; choose a fresh directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    config, cfg = effective_config(experiment, output, private_parameters,histogram_layout)
    selection = native_selection(config, split_selection)
    codec = native_wire_codec(config,wire_codec)
    use_shamir = selection=='shamir' and not handshake_only
    timings = {}
    if not handshake_only:
        prep = time.perf_counter()

        prepare_inputs(experiment, output, private_parameters)
        timings["preprocessing_seconds"] = time.perf_counter()-prep
    program = None
    timings['compilation_seconds'] = 0.
    if use_shamir:
        compiling = time.perf_counter()
        program = compile_selection_schedules(experiment)
        timings["compilation_seconds"] = time.perf_counter()-compiling
    tls_started = time.perf_counter()
    tls = prepare_tls(output) if use_shamir else []
    timings["tls_setup_seconds"] = time.perf_counter()-tls_started if use_shamir else 0.
    plans = build_plans(experiment, output, private_parameters, selection, codec,cfg.histogram_layout)
    timings["network"] = dict(bandwidth_MBps=bandwidth_MBps, latency_ms=latency_ms,
        scope="per-role aggregate egress shared by application and native MPC",
        application_latency_model="delay per C++ application message",
        mpc_latency_model=("delay per forwarded <=64KiB stream chunk; not packet RTT" if use_shamir
                           else "unused; direct selection creates no MPC channels"))
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for directory in ("XGB_MPC/native", "XGB_MPC/preprocessing")
               for p in (ROOT / directory).rglob("*") if p.suffix in (".cpp", ".hpp", ".py", ".mpc")}
    (output / "run_manifest.json").write_text(json.dumps(dict(network=timings["network"], source_sha256=sources,
        selection_program=program, split_selection=selection, wire_codec=codec,histogram_layout=cfg.histogram_layout,
        effective_crypto_parameters=cfg.ckks_parameters,real_fraction_bits=cfg.real_fraction_bits,real_mask_bits=cfg.real_mask_bits,
        active_score_disclosure=selection=='direct', handshake_only=handshake_only, dataset_seed=seed), indent=2))
    processes = []
    old_handlers = {}
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"native launcher received signal {signum}")
    import threading
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            old_handlers[sig] = signal.signal(sig, interrupted)
    try:
        with NativeNetwork(plans, output, bandwidth_MBps, latency_ms) as network:

            routing_config = {**config, "active_address": [cfg.active_host, cfg.port_active],
                "xgb_mpc": {**config["xgb_mpc"], "server1_address": [cfg.server1_host, cfg.port_server1],
                            "server2_address": [cfg.server2_host, cfg.port_server2]}}
            rewrites, hosts = network.configure(routing_config, mpc_enabled=use_shamir)
            protocol_start = time.perf_counter()
            try:
                for name, plan in plans.items():
                    env = os.environ.copy()
                    env.update(VFL_BANDWIDTH_MBPS="0", VFL_LATENCY_MS=str(latency_ms),
                        VFL_SOCKET_TIMEOUT=str(max(600, timeout)),
                        XGB_MPC_ROUTES=rewrites[name],
                        OMP_NUM_THREADS=os.getenv('VFL_KERNEL_THREADS','1'), OPENBLAS_NUM_THREADS="1")
                    if name == f'active_{cfg.active_id}':
                        available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
                        threads = int(os.getenv('XGB_ACTIVE_THREADS', env['OMP_NUM_THREADS']))
                        if threads < 1:
                            raise ValueError('XGB_ACTIVE_THREADS must be positive')
                        env.update(OMP_NUM_THREADS=str(min(threads, available)), OMP_DYNAMIC='FALSE',
                                   OMP_MAX_ACTIVE_LEVELS='1', OMP_WAIT_POLICY='PASSIVE')
                    if use_shamir:
                        env.update(XGB_MPC_MP_SPDZ=str(ROOT / "tools/native/MP-SPDZ-0.4.3"),
                            XGB_MPC_SELECTION_PROGRAM=program,
                            XGB_MPC_COMPILER_PYTHON=str(ROOT / ".venv-crypto/bin/python"))
                    if name in hosts:
                        env["XGB_MPC_MPC_HOSTS"] = hosts[name]
                        if tls:
                            principal = [f"active_{cfg.active_id}", "server1_0", "server2_0"].index(name)
                            env["XGB_MPC_TLS_DIR"] = str(tls[principal])
                    log = Path(os.environ["VFL_ROLE_LOG"]).open("a") if os.getenv("VFL_ROLE_LOG") else (output / f"{name}.log").open("w")
                    argv = [str(BINARY), "--plan", str(plan), "--inputs", str(output)]
                    if handshake_only:
                        argv.append("--handshake-only")
                    process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                    processes.append((name, process, log))
                    print(f"XGB_MPC native {name}: PID {process.pid}", flush=True)
                manifest_path = output / "run_manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest["process_ids"] = [process.pid for _, process, _ in processes]
                manifest['active_threads'] = min(threads, available)
                manifest_path.write_text(json.dumps(manifest, indent=2))
                while any(process.poll() is None for _, process, _ in processes):
                    failed = [(name, p.returncode) for name, p, _ in processes if p.poll() not in (None, 0)]
                    if failed:
                        raise RuntimeError(f"Native roles failed: {failed}; see {output}")
                    if time.perf_counter()-protocol_start > timeout:
                        raise TimeoutError(f"Native XGB_MPC exceeded {timeout} seconds")
                    if network.errors:
                        raise RuntimeError(f"Native relay errors: {network.errors}")
                    time.sleep(.02)
                if any(p.returncode for _, p, _ in processes):
                    raise RuntimeError("Native role failed")
                network.drain()
                timings["launcher_wall_seconds"] = time.perf_counter()-protocol_start
                timings["end_to_end_seconds"] = time.perf_counter()-started
                if handshake_only:
                    result = dict(status="handshake_success", sent_bytes=sum(network.sent["application"]),
                                  received_bytes=sum(network.received["application"]))
                    (output / "handshake.json").write_text(json.dumps(result, indent=2))
                    return result
                return collect_metrics(experiment, output, network, timings, private_parameters, selection, codec,cfg.histogram_layout)
            finally:
                terminate_groups(processes)
                for _, _, handle in processes:
                    handle.close()
    except BaseException as error:
        (output / "failure.json").write_text(json.dumps(dict(error=str(error), kind=type(error).__name__,
            elapsed_seconds=time.perf_counter()-started), indent=2))
        raise
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-parameters", type=Path)
    parser.add_argument("--seed", type=int, help="Dataset seed metadata; never seeds protocol secrets")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--bandwidth-mbps", type=float, default=float(os.getenv("VFL_BANDWIDTH_MBPS", "20")))
    parser.add_argument("--latency-ms", type=float, default=0)
    parser.add_argument("--handshake-only", action="store_true")
    parser.add_argument("--split-selection", choices=['direct','shamir'],
                        help='direct (default): disclose candidate child scores to A; shamir: only disclose winner')
    parser.add_argument('--wire-codec',choices=['bits','none'],help='bits (default): 1-bit masks and ceil(log2(bins))-bit indices')
    parser.add_argument('--histogram-layout',choices=['layer','bucket'],help='whole-layer packing (default with SIMD) or legacy per-bucket layout')
    args = parser.parse_args()
    metrics = launch(args.experiment, args.output, args.private_parameters, args.timeout,
                     args.bandwidth_mbps, args.latency_ms, args.handshake_only, args.seed, args.split_selection, args.wire_codec,args.histogram_layout)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
