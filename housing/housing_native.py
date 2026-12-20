import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from baselines import HOUSING, OUT, PARTITIONS, digest, housing, regression_metrics, save

WORK = Path(__file__).resolve().parent
SOURCE = WORK
sys.path[:0] = [str(WORK / 'native'), str(SOURCE)]
import launch


def prepare(folder, trees):
    raw, train, test = housing()
    config = json.loads((WORK / 'config.json').read_text())
    config.update(train_rows=len(train), test_rows=len(test), features=8, source_sha256=digest(HOUSING),
                  preprocessing={'dataset':'california_housing', 'scaling':'none'},
                  partitioning={'active_feature_count':2}, objective='reg:squarederror')
    config.pop('experiment_measurement', None)
    config['parameters'].update(trees=trees, depth=3, bins=16, seed=42, learning_rate=0.3, reg_lambda=1., gamma=0.)
    for party, columns in enumerate(np.split(np.arange(8),4)):
        owner = folder / f'party_{party}'
        owner.mkdir()
        save(owner / 'metadata.json', dict(party=party, active=party==3, global_feature_indices=columns.tolist(),
                                         feature_names=[f'feature_{column}' for column in columns]))
        np.savez(owner / 'features.npz', train=raw[train][:,columns], test=raw[test][:,columns], train_ids=train, test_ids=test)
        if party == 3:
            np.savez(owner / 'labels.npz', train=raw[train,-1], test=raw[test,-1])
    experiment = folder / 'config.json'
    save(experiment, config)
    launch.prepare_inputs(experiment, folder)
    return config, launch.build_plans(experiment, folder)


def execute(folder, config, plans):
    channels = {role: [] for role in plans}
    settings = {role: {} for role in plans}
    ports = {'active_3':config['active_address'][1], 'server1_0':config['xgb_mpc']['server1_address'][1],
             'server2_0':config['xgb_mpc']['server2_address'][1]}
    for target, port in ports.items():
        peers = []
        for sender in ['owner_0','owner_1','owner_2','active_3']:
            if sender == target:
                continue
            outbound, inbound = socket.socketpair()
            channels[sender].append(outbound)
            channels[target].append(inbound)
            settings[sender][f'LOCAL_PORT_{port}'] = str(outbound.fileno())
            peers.append(str(inbound.fileno()))
        settings[target]['LOCAL_PEERS'] = ' '.join(peers)
    processes = {}
    try:
        for role, plan in plans.items():
            with (folder / f'{role}.log').open('wb') as log:
                processes[role] = subprocess.Popen([WORK/'build/xgb_mpc_role','--plan',plan,'--inputs',folder],
                    pass_fds=[channel.fileno() for channel in channels[role]], stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, **settings[role], OMP_NUM_THREADS='1', VFL_TREE_CHECKPOINTS='0',
                             VFL_KERNEL_THREADS='4', XGB_ACTIVE_THREADS='8', VFL_SOCKET_TIMEOUT='120'))
        for group in channels.values():
            for channel in group:
                channel.close()
        deadline = time.monotonic() + 1800
        while any(process.poll() is None for process in processes.values()):
            if any(process.returncode not in (None,0) for process in processes.values()) or time.monotonic() > deadline:
                raise RuntimeError(f'Check role logs in {folder}')
            time.sleep(0.3)
        assert all(process.wait() == 0 for process in processes.values())
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.kill()
                process.wait()


def replay(model, features, targets, checkpoints):
    predictions = np.zeros(len(features))
    snapshots = {}
    for trees, root in enumerate(model['roots'], 1):
        pending = [(root, np.arange(len(features)))]
        while pending:
            index, rows = pending.pop()
            node = model['nodes'][index]
            if node['leaf']:
                if targets is not None:
                    expected = -0.3 * (predictions[rows]-targets[rows]).sum() / (len(rows)+1)
                    np.testing.assert_allclose(node['weight'], expected, atol=1e-10, rtol=0)
                predictions[rows] += node['weight']
            else:
                left = features[rows,node['global_feature']] < node['threshold']
                pending.extend([(node['left'],rows[left]), (node['right'],rows[~left])])
        if trees in checkpoints:
            snapshots[trees] = predictions.copy()
    return snapshots


def evaluate(folder, trees):
    raw, train, test = housing()
    model = json.loads((folder / 'model.json').read_text())
    assert len(model['roots']) == trees
    calculated = replay(model, raw[train,:-1], raw[train,-1], [trees])
    np.testing.assert_allclose(calculated[trees], model['train_margins'], rtol=0, atol=1e-10)
    snapshots = replay(model, raw[test,:-1], None, sorted(set(range(20,trees+1,20)) | {trees}))
    native = np.loadtxt(folder/'predictions.csv', delimiter=',', skiprows=1)
    np.testing.assert_array_equal(native[:,1], raw[test,-1])
    np.testing.assert_allclose(native[:,2], snapshots[trees], rtol=0, atol=1e-10)
    metrics = [dict(trees=count, **regression_metrics(raw[test,-1], values)) for count,values in snapshots.items()]
    if trees == 100:
        model.pop('train_margins')
        save(OUT/'housing_mpc_model.json', model)
        np.savez_compressed(OUT/'housing_mpc_predictions.npz', **{f'trees_{count}':values for count,values in snapshots.items()})
        save(OUT/'housing_mpc.json', dict(config=json.loads((folder/'config.json').read_text()),
            transport='local socket pairs; six processes', metrics=metrics, binary_sha256=digest(WORK/'build/xgb_mpc_role'),
            checked=['all leaf weights', 'train margins', 'native final predictions', 'test labels']))
    print(metrics, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    count = int(sys.argv[1]) if len(sys.argv)>1 else 100
    directory = Path(tempfile.mkdtemp(dir=OUT, prefix=f'trees{count}_'))
    print(directory, flush=True)
    configuration, role_plans = prepare(directory, count)
    execute(directory, configuration, role_plans)
    evaluate(directory, count)
