"""Run the supplied C++/SCI implementation with real TCP accounting.

Upstream simulates all data owners inside Party. This adapter retains that
deployment and reports it explicitly. It never uses the Python MPC port.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np

from distributed.data import load_partition
from distributed.results import evaluate
from XGB_MPC.native.network import NativeNetwork

ROOT = Path(__file__).resolve().parents[2]
ROLES = ['party', 'server1', 'server2', 'user']
BINARIES = ['party', 'S1', 'S2', 'user']


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def reserve_ports():
    """Reserve four ZMQ binds plus SCI's base/base+50/base+100."""
    reservations = []
    try:
        for _ in range(4):
            s = socket.socket(); s.bind(('127.0.0.1', 0)); reservations.append(s)
        for base in range(41000, 60000, 137):
            group = []
            try:
                for offset in (0, 50, 100):
                    s = socket.socket(); group.append(s)
                    s.bind(('127.0.0.1', base+offset))
            except OSError:
                for s in group: s.close()
            else:
                reservations.extend(group)
                return reservations, [s.getsockname()[1] for s in reservations[:4]], base
        raise RuntimeError('no free SCI port triplet')
    except BaseException:
        for s in reservations: s.close()
        raise


def csv_export(path, columns):
    """Use decimal int32 input, matching upstream atoi; avoid scientific text."""
    n = len(columns[0])
    with path.open('w') as out:
        out.write(','.join(f'c{i}' for i in range(len(columns)))+'\n')
        for start in range(0, n, 16384):
            block = np.column_stack([v[start:start+16384] for v in columns])
            if not np.isfinite(block).all() or np.any(block > 2147483647) or np.any(block < -2147483648):
                raise ValueError('original EzBoost requires finite int32 input')
            np.savetxt(out, np.trunc(block).astype(np.int64), fmt='%d', delimiter=',')


def export(config_path, output, zmq_ports, sci_port):
    cfg = json.loads(config_path.read_text()); p = cfg['parameters']
    if not 2 <= cfg['parties'] <= 6 or not 1 <= cfg['features'] <= 23:
        raise ValueError('original EzBoost supports 1..5 passive owners and <=23 features')
    if p['reg_lambda'] != 1 or p['gamma'] != 0:
        raise ValueError('original EzBoost fixes lambda=1 and gamma=0')
    parts = config_path.parent
    with np.load(parts/f"party_{cfg['active']}"/'labels.npz') as labels:
        y, yt = labels['train'], labels['test']
    if not np.isin(y,[0,1]).all() or not np.isin(yt,[0,1]).all() or len(np.unique(y))!=2:
        raise ValueError('original initialization requires both binary training classes')
    n, nt = cfg['train_rows'], cfg['test_rows']
    test = np.empty((nt, cfg['features']), dtype=np.int32)
    ids = None; owners = [cfg['active']] + [i for i in range(cfg['parties']) if i != cfg['active']]
    entity_to_pid = {entity+2: pid for entity, pid in enumerate(owners)}
    lines = [f'samples {n}', f'queries {nt}', f"trees {p['trees']}",
             f"depth {p['depth']+1}", f"bins {p['bins']}", f"features {cfg['features']}",
             f"learning_rate {p['learning_rate']}", f'sci_port {sci_port}', f'sci_client_port {sci_port}',
             'output '+json.dumps(str(output)), 'test '+json.dumps(str(output/'test.csv'))]
    for entity, role, port in zip((2, 0, 1, 8), ROLES, zmq_ports):
        lines.append(f'listen {entity} tcp://127.0.0.1:{port}')
    for entity, pid in entity_to_pid.items():
        part = load_partition(parts/f'party_{pid}')
        columns = part['meta']['global_feature_indices']
        xt=part['x_test']
        if not np.isfinite(xt).all() or np.any(xt>2147483647) or np.any(xt< -2147483648):
            raise ValueError('original test features must fit int32')
        if ids is not None and not np.array_equal(ids,part['test_ids']):
            raise ValueError('test rows are not aligned')
        test[:, columns] = np.trunc(part['x_test']).astype(np.int32)
        ids = part['test_ids']
        values = [np.arange(n), *part['x_train'].T]
        features = [0, *[i+1 for i in columns]]
        if pid == cfg['active']: values.append(y); features.append(24)
        path = output/f'owner_{entity}.csv'
        csv_export(path, values)
        lines.append(f'owner {entity} '+json.dumps(str(path))+' '+','.join(map(str, features)))
    csv_export(output/'test.csv', [np.arange(nt), *test.T, yt])
    save(output/'owner_mapping.json', entity_to_pid)
    return cfg, lines, yt, ids


def launch(config_path, output, timeout=900, bandwidth_MBps=20, latency_ms=0, node_batching=None):
    config_path = Path(config_path).resolve(); output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary_dir = ROOT/'artifacts/build/ezboost_original/bin'
    if not all((binary_dir/b).exists() for b in BINARIES):
        raise FileNotFoundError('Build EzBoost first with the main stage of run.py')
    reservations, ports, sci_port = reserve_ports()
    processes = []; logs = []; started = time.monotonic(); baseline = None; points = []
    try:
        cfg, lines, labels, ids = export(config_path, output, ports, sci_port)
        mode = node_batching or cfg.get('ezboost', {}).get('node_batching', 'layer')
        if mode not in ('node', 'layer'):
            raise ValueError('EzBoost node_batching must be node or layer')
        lines.append(f'node_batching {mode}')
        runtime = output/'runtime.cfg'; meter = output/'tree_checkpoints'; meter.mkdir()
        net = dict(bandwidth_MBps=bandwidth_MBps, latency_ms=latency_ms, codec='original text + SCI binary',
                   scope='aggregate egress per original OS process; all ZMQ and SCI channels',
                   latency_definition='one-way per ZMQ message / SCI send burst, not packet RTT')
        save(output/'run_manifest.json', dict(backend='supplied original C++ / native SCI', network=net,
             node_batching=mode,
             binary_sha256={b:hashlib.sha256((binary_dir/b).read_bytes()).hexdigest() for b in BINARIES},
             deployment='all data owners simulated in Party, two independent SCI servers, one query User',
             integer_input='truncate toward zero to int32, preserving original atoi semantics',
             sci_multiplexer_threads=2,
             local_owner_onehot_copies='upstream in-process copies; excluded from actual TCP byte counts',
             source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                 for directory in (ROOT/'EzBoost', ROOT/'tools/native/EzPC/SCI/src')
                 for f in sorted(directory.rglob('*')) if f.suffix in ('.py','.cc','.hpp','.h')},
             experiment=json.loads(config_path.read_text())))
        with NativeNetwork(ROLES, output, bandwidth_MBps, latency_ms=0) as network:

            destinations = {2: (0, ports[0]), 0: (1, ports[1]), 1: (2, ports[2]), 8: (3, ports[3])}
            for source, targets in {0:[0,1,8], 1:[2], 2:[2], 3:[0,1]}.items():
                for target in targets:
                    receiver, port = destinations[target]
                    host, proxy = network.route(source, receiver, ('127.0.0.1',port), 'application')
                    lines.append(f'route {ROLES[source]} {target} tcp://{host}:{proxy}')
            sci_routes = []
            for offset in (0, 50, 100):
                host, proxy = network.route(2, 1, ('127.0.0.1', sci_port+offset), 'mpc')
                sci_routes.append(f'127.0.0.1,{sci_port+offset},{host},{proxy}')
            runtime.write_text('\n'.join(lines)+'\n')
            for s in reservations: s.close()
            commands = {r:[str(binary_dir/b),'--runtime',str(runtime)] for r,b in zip(ROLES,BINARIES)}
            save(output/'commands.json',commands)
            for role in ('server1','server2','user','party'):
                log=Path(os.environ['VFL_ROLE_LOG']).open('a') if os.getenv('VFL_ROLE_LOG') else (output/f'{role}.log').open('w'); logs.append(log)
                env={**os.environ,'VFL_LATENCY_MS':str(latency_ms), 'OMP_NUM_THREADS':os.getenv('VFL_KERNEL_THREADS','1'),
                     'VFL_SOCKET_TIMEOUT':str(timeout)}
                env['VFL_SCI_ROUTES']=';'.join(sci_routes) if role=='server2' else ''
                process=subprocess.Popen(commands[role], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                processes.append((role,process))
                print(f'EzBoost original C++ {role}: PID {process.pid}',flush=True)
            sequence=0
            while any(p.poll() is None for _,p in processes):
                if time.monotonic()-started > timeout: raise TimeoutError(f'original EzBoost exceeded {timeout}s')
                bad=[(r,p.returncode) for r,p in processes if p.poll() not in (None,0)]
                if bad: raise RuntimeError(f'original EzBoost failed: {bad}')
                paths=[meter/f'{sequence}_{r}.json' for r in ROLES[:3]]
                if sequence<=cfg['parameters']['trees'] and all(path.exists() for path in paths):
                    samples={r:json.loads(path.read_text()) for r,path in zip(ROLES[:3],paths)}


                    time.sleep(.01)
                    with network.lock:
                        sent={r:sum(values[i] for values in network.sent.values()) for i,r in enumerate(ROLES)}
                        sci=sum(network.sent['mpc'])
                    if sequence==0:
                        baseline=(samples,sent,sci)
                    else:
                        b,bs,bsc=baseline
                        roles={r:dict(cpu_seconds=samples[r]['cpu_seconds']-b[r]['cpu_seconds'],
                                      sent_bytes=sent[r]-bs[r]) for r in ROLES[:3]}
                        point=dict(trees=sequence,training_seconds=samples['party']['training_seconds'],
                                   training_cpu_seconds=sum(s['cpu_seconds'] for s in roles.values()),
                                   training_wire_bytes=sum(sent.values())-sum(bs.values()),
                                   sci_training_wire_bytes=sci-bsc,roles=roles)
                        point['upstream_logical_owner_copy_bytes']=samples['party']['local_owner_copy_bytes']
                        points.append(point)
                        save(meter/'cumulative.json',dict(method='original C++ one training; cumulative completed-tree boundaries',
                             points=points, setup_wire_bytes=sum(bs.values()),initial_sync_seconds=0.))
                        print(f"EzBoost tree {sequence}: {point['training_seconds']:.3f}s, CPU {point['training_cpu_seconds']:.3f}s, wire {point['training_wire_bytes']/1e6:.3f}MB cumulative",flush=True)
                    (meter/f'ack_{sequence}').write_text('continue\n'); sequence+=1
                time.sleep(.01)
            if any(p.returncode for _,p in processes): raise RuntimeError('native role failure')
            network.drain()
            sent=sum(sum(v) for v in network.sent.values()); received=sum(sum(v) for v in network.received.values())
            if sent!=received or len(points)!=cfg['parameters']['trees']:
                raise AssertionError('incomplete wire accounting / tree milestones')
            role_reports=[json.loads((output/f'{r}.native.json').read_text()) for r in ROLES]
            probability=np.loadtxt(output/'probabilities.csv', delimiter=',',skiprows=1,ndmin=2)[:,1]
            last=points[-1]
            report=dict(algorithm='EzBoost',execution_mode='original C++ / SCI, logical owners in one Party process',
                node_batching=mode,
                communication_batches={r:{key:report[key] for key in ('histogram_batches','histogram_nodes','split_batches')} for r,report in zip(ROLES,role_reports)},
                backend='native',data_parties=cfg['parties'],processes=4,train_rows=cfg['train_rows'],test_rows=cfg['test_rows'],
                trees=cfg['parameters']['trees'],depth=cfg['parameters']['depth'],
                parameters=cfg['parameters'],
                setup_seconds=baseline[0]['party']['elapsed_seconds'],
                prediction_seconds=role_reports[0]['prediction_seconds'],application_wire_bytes=sent,total_received_bytes=received,
                setup_wire_bytes=sum(baseline[1].values()),training_seconds=last['training_seconds'],
                training_cpu_seconds=last['training_cpu_seconds'],training_wire_bytes=last['training_wire_bytes'],
                post_training_wire_bytes=sent-sum(baseline[1].values())-last['training_wire_bytes'],
                sci_wire_bytes=sum(network.sent['mpc']), tree_checkpoints=points,
                upstream_logical_owner_copy_bytes=last['upstream_logical_owner_copy_bytes'],
                tree_checkpoint_method='one training; cumulative completed-tree boundaries',
                process_ids=[p.pid for _,p in processes],network=net, launcher_wall_seconds=time.monotonic()-started,
                total_native_cpu_seconds=sum(r['cpu_seconds'] for r in role_reports),
                byte_definition='sum of sends over all ZMQ+SCI streams incl framing/handshake; excludes TCP/IP headers; no double counting; local owner copies excluded')
            evaluate(output,ids,labels,probability,report)
            save(output/'complete.json',dict(status='success',finished_at=time.time(),application_wire_bytes=sent))
            return report
    except BaseException as error:
        save(output/'failure.json',dict(error=repr(error),elapsed_seconds=time.monotonic()-started))
        raise
    finally:
        for s in reservations:s.close()
        for _,p in processes:
            if p.poll() is None:p.terminate()
        for _,p in processes:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for log in logs:log.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--timeout',type=float,default=900);p.add_argument('--bandwidth-mbps',type=float,default=20)
    p.add_argument('--latency-ms',type=float,default=0)
    p.add_argument('--node-batching',choices=['node','layer'],default=None)
    a=p.parse_args();launch(a.experiment,a.output,a.timeout,a.bandwidth_mbps,a.latency_ms,a.node_batching)

if __name__=='__main__':main()
