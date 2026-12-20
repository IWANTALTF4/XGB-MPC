"""Launch independent TCP participants locally; participant commands also support remote hosts."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
import os
import hashlib
import platform

ROOT = Path(__file__).resolve().parent


def run_group(name, commands, output, timeout, network=None, experiment=None):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError(f"Completed result exists: {output}; use a new run-name")
    network = network or dict(bandwidth_MBps=20, latency_ms=0, codec="none")
    env = os.environ.copy()
    env.update(VFL_BANDWIDTH_MBPS=str(network["bandwidth_MBps"]),
               VFL_LATENCY_MS=str(network["latency_ms"]), VFL_WIRE_CODEC=network["codec"])
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONUNBUFFERED"] = "1"
    provenance = dict(network=network, platform=platform.platform(),
                      processor=platform.processor(), python=sys.version, numerical_threads=1)
    provenance["sgboost_ciphertext_compression"] = env.get("VFL_SGBOOST_COMPRESSION", "packed")
    provenance["xgb_ciphertext_packing"] = env.get("XGB_MPC_CIPHERTEXT_PACKING", "packed")
    provenance["source_sha256"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in ("distributed", "common", "XGB_MPC/preprocessing", "projects/sgboost_plus")
        for path in sorted((ROOT / directory).rglob("*.py"))
    }
    if experiment:
        provenance["experiment"] = json.loads(Path(experiment).read_text())
        provenance["experiment_sha256"] = hashlib.sha256(Path(experiment).read_bytes()).hexdigest()
    (output / "run_manifest.json").write_text(json.dumps(provenance, indent=2))
    (output / "commands.json").write_text(json.dumps(commands, indent=2))
    processes = []
    handles = []
    start = time.perf_counter()
    try:
        for role, cmd in commands.items():
            handle = Path(env["VFL_ROLE_LOG"]).open("a") if env.get("VFL_ROLE_LOG") else (output / f"{role}.log").open("w")
            handles.append(handle)
            process = subprocess.Popen(
                cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=ROOT, env=env
            )
            processes.append((role, process))
            print(f"{name} {role}: PID {process.pid}", flush=True)
        while any(p.poll() is None for _, p in processes):
            failed = [
                (r, p.returncode)
                for r, p in processes
                if p.poll() is not None and p.returncode
            ]
            if failed:
                if any(code == 124 for role, code in failed):
                    raise TimeoutError(f'{name} participant timeout: {failed}')
                raise RuntimeError(f"{name} participant failed: {failed}")
            if time.perf_counter() - start > timeout:
                raise TimeoutError(f"{name} exceeded {timeout} seconds")
            time.sleep(0.2)
        if any(process.returncode == 124 for role, process in processes):
            raise TimeoutError(f'{name} participant timeout')
        if any(p.returncode for _, p in processes):
            raise RuntimeError("Participant failure")
    except BaseException as error:
        for _, p in processes:
            if p.poll() is None:
                p.terminate()
        for _, p in processes:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for role, _ in processes:
            print(
                f"--- {role} ---\n" + (Path(env["VFL_ROLE_LOG"]) if env.get("VFL_ROLE_LOG") else output / f"{role}.log").read_text()[-5000:],
                file=sys.stderr,
            )
        (output / "failure.json").write_text(json.dumps(dict(
            kind="timeout" if isinstance(error, TimeoutError) else "participant_failure",
            error=str(error), elapsed_seconds=time.perf_counter()-start,
            roles={role: p.returncode for role, p in processes},
        ), indent=2))
        raise
    finally:
        for handle in handles:
            handle.close()
    reports = [json.loads((output / f"{r}.json").read_text()) for r in commands]
    sent = sum(r["sent_bytes"] for r in reports)
    received = sum(r["received_bytes"] for r in reports)
    if sent != received:
        raise AssertionError(
            f"Wire byte accounting mismatch: {sent} sent, {received} received"
        )
    pids = {r["pid"] for r in reports}
    if len(pids) != len(commands):
        raise AssertionError("Roles did not use distinct processes")
    report = json.loads((output / "metrics.json").read_text())
    report.update(
        application_wire_bytes=sent,
        total_received_bytes=received,
        byte_definition="sum of sends across all roles, including framing/handshake; excludes TCP/IP headers; no double counting",
        process_ids=sorted(pids),
        launcher_wall_seconds=time.perf_counter() - start,
        network=network,
    )
    if all("setup_traffic" in r and "training_end_traffic" in r for r in reports):
        setup_bytes = sum(r["setup_traffic"]["sent_bytes"] for r in reports)
        train_bytes = sum(
            r["training_end_traffic"]["sent_bytes"] - r["setup_traffic"]["sent_bytes"]
            for r in reports
        )
        report.update(
            setup_wire_bytes=setup_bytes,
            training_wire_bytes=train_bytes,
            post_training_wire_bytes=sent - setup_bytes - train_bytes,
        )
    checkpoint_file=output/'tree_checkpoints/cumulative.json'
    if checkpoint_file.exists() and os.getenv('VFL_TREE_CHECKPOINTS')=='1':
        checkpoints=json.loads(checkpoint_file.read_text());last=checkpoints['points'][-1]
        for key in ('training_seconds','training_cpu_seconds','training_wire_bytes','setup_wire_bytes'):
            if key in report:report['protocol_'+key]=report[key]
        report.update({key:last[key] for key in ('training_seconds','training_cpu_seconds','training_wire_bytes')})
        report['setup_wire_bytes']=checkpoints['setup_wire_bytes']
        report['post_training_wire_bytes']=sent-report['setup_wire_bytes']-report['training_wire_bytes']
        report['setup_seconds']+=checkpoints.get('initial_sync_seconds',0.)
        report['tree_checkpoint_method']=checkpoints['method']
        report['tree_checkpoints']=checkpoints['points']
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    (output / "complete.json").write_text(json.dumps(dict(
        application_wire_bytes=sent, process_ids=sorted(pids),
        finished_at=time.time(), status="success"), indent=2))
    auc_text = f'{report["auc"]:.6f}' if report["auc"] is not None else 'undefined (single class)'
    print(
        f'{name}: accuracy={report["accuracy"]:.6f}, AUC={auc_text}, '
        f'wire={sent:,} bytes, train={report["training_seconds"]:.3f}s',
        flush=True,
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--algorithm",
        choices=["paper", "all", "EzBoost", "SGBoost", "SGBoost+", "XGB_MPC"],
        default="paper",
    )
    p.add_argument(
        "--experiment", type=Path, default=ROOT / "data/partitions/default/config.json"
    )
    p.add_argument(
        "--crypto-python", type=Path, default=Path(sys.executable)
    )
    p.add_argument(
        "--xgb-private-parameters",
        type=Path,
        help="Active-only lambda/gamma input; omit them from the public experiment",
    )
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--bandwidth-mbps", type=float, default=20,
                   help="Decimal MB/s per role across all sending channels; 0 = unlimited")
    p.add_argument("--latency-ms", type=float, default=0,
                   help="One-way application message delay, not packet-level RTT")
    p.add_argument("--wire-codec", choices=["none", "bits"], default="bits",
                   help='bits: pack boolean arrays; native XGB also packs bucket indices')
    p.add_argument("--sgboost-compression", choices=["none", "packed"], default="packed")
    p.add_argument("--xgb-packing", choices=["none", "packed"], default="packed")
    p.add_argument("--xgb-mpc-backend", choices=["native"], default="native",
                   help="native (default): C++/OpenFHE with direct-to-A scores")
    p.add_argument('--ezboost-backend', choices=['native'],default='native',
                   help='supplied original C++ and real SCI OT')
    p.add_argument("--xgb-native-selection", choices=["direct", "shamir"],
                   help="native only: direct (default) discloses candidate child scores to A; shamir reveals winner only")
    p.add_argument('--xgb-histogram-layout',choices=['layer','bucket'],help='native only: whole-layer packing or legacy per-bucket ciphertexts')
    p.add_argument(
        "--xgb-selection-mode", choices=["split_score", "field_mpc"],
        help="split_score (default): local child scores; field_mpc: historical full MPC",
    )
    p.add_argument("--run-name", default="distributed")
    p.add_argument(
        "--xgb-model",
        type=Path,
        help="Reload an XGB_MPC model for distributed prediction only",
    )
    a = p.parse_args()
    if a.xgb_native_selection and a.xgb_mpc_backend!='native':
        p.error('--xgb-native-selection requires --xgb-mpc-backend native')
    os.environ["VFL_SGBOOST_COMPRESSION"] = a.sgboost_compression
    os.environ["XGB_MPC_CIPHERTEXT_PACKING"] = a.xgb_packing
    import math
    if any(not math.isfinite(v) or v < 0 for v in (a.bandwidth_mbps, a.latency_ms)):
        p.error("Network settings must be finite and nonnegative")
    a.experiment = a.experiment.resolve()
    cfg = json.loads(a.experiment.read_text())
    if a.xgb_selection_mode:
        cfg["xgb_mpc"]["selection_mode"] = a.xgb_selection_mode
    data = a.experiment.parent
    reports = []
    local = {"127.0.0.1", "localhost", "::1"}
    if any(address.rsplit(":", 1)[0] not in local for address in cfg["mpc_addresses"]):
        p.error(
            "Local launcher only starts local processes; run generated role commands on their respective hosts"
        )
    if cfg["active_address"][0] not in local or cfg["cloud_address"][0] not in local:
        p.error("SGBoost+ cloud/active hosts are remote; use independent role commands")
    names = (
        ["EzBoost", "SGBoost", "SGBoost+", "XGB_MPC"]
        if a.algorithm == "all"
        else ["EzBoost", "SGBoost", "XGB_MPC"] if a.algorithm == "paper" else [a.algorithm]
    )
    if "EzBoost" in names and cfg["parties"] < 2:
        p.error("EzBoost requires at least one passive owner (parties >= 2)")
    if "SGBoost" in names and cfg["parties"] < 2:
        p.error("SGBoost requires at least one passive owner (parties >= 2)")
    if "XGB_MPC" in names and any(
        cfg["xgb_mpc"][key][0] not in local
        for key in ["server1_address", "server2_address"]
    ):
        p.error("XGB_MPC helper hosts are remote; run each role on its own host")
    for name in names:
        output = ROOT / "artifacts/results" / name / a.run_name
        if name == "EzBoost":
            from EzBoost.native.launch import launch as launch_original_ezboost
            reports.append(launch_original_ezboost(a.experiment, output, a.timeout,
                bandwidth_MBps=a.bandwidth_mbps, latency_ms=a.latency_ms))
            continue
        elif name == "SGBoost":
            from projects.sgboost_java.launch import launch as launch_java_sgboost
            reports.append(launch_java_sgboost(a.experiment, output, a.timeout,
                bandwidth_MBps=a.bandwidth_mbps, latency_ms=a.latency_ms))
            continue
        elif name == "SGBoost+":
            commands = {}
            for role in ["cloud", "active"] + [
                f"owner_{i}" for i in range(cfg["parties"]) if i != cfg["active"]
            ]:
                kind = "owner" if role.startswith("owner_") else role
                cmd = [
                    str(a.crypto_python.absolute()),
                    "-m", "projects.sgboost_plus.cli", "--role", kind,
                    "--config",
                    str(a.experiment),
                    "--output",
                    str(output),
                ]
                if kind != "cloud":
                    pid = cfg["active"] if kind == "active" else int(role.split("_")[1])
                    cmd += [
                        "--party",
                        str(pid),
                        "--partition",
                        str(data / f"party_{pid}"),
                    ]
                commands[role] = cmd
        else:
            if a.xgb_mpc_backend == "native":
                if a.xgb_model or a.xgb_selection_mode not in (None, "split_score"):
                    p.error("Native XGB_MPC supports split_score training; model reload and field_mpc require the Python backend")
                from XGB_MPC.native.launch import launch as launch_native_xgb
                reports.append(launch_native_xgb(a.experiment, output,
                    private_parameters=a.xgb_private_parameters, timeout=a.timeout,
                    bandwidth_MBps=a.bandwidth_mbps, latency_ms=a.latency_ms,
                    split_selection=a.xgb_native_selection, wire_codec=a.wire_codec,histogram_layout=a.xgb_histogram_layout))
                continue
        network = dict(bandwidth_MBps=a.bandwidth_mbps, latency_ms=a.latency_ms,
                       codec=a.wire_codec,
                       scope="per-role aggregate egress; application frames; no TCP/IP overhead")
        reports.append(run_group(name, commands, output, a.timeout, network, a.experiment))
    if len(reports) > 1:
        keys = [
            "algorithm",
            "execution_mode",
            "data_parties",
            "processes",
            "train_rows",
            "test_rows",
            "accuracy",
            "auc",
            "setup_seconds",
            "training_seconds",
            "prediction_seconds",
            "application_wire_bytes",
        ]
        summary = ROOT / "artifacts/summaries/distributed.csv"
        summary.parent.mkdir(parents=True, exist_ok=True)
        with summary.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(reports)


if __name__ == "__main__":
    try:
        main()
    except TimeoutError as error:
        print(f'TimeoutError: {error}', file=sys.stderr)
        raise SystemExit(124) from error
