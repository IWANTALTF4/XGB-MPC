"""Serial paper/reviewer experiment matrix with measured CPU and wire costs.

Each job is a separate real run. Tables contain only numerically verified
results; failed/timeout cells remain recorded. No synthetic timings or byte
estimates are substituted. Use --plan-only to inspect the exact matrix.
"""
import argparse
import collections
import csv
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PYTHON = Path(sys.executable)
ALGORITHMS = ['XGB_MPC', 'SGBoost+', 'EzBoost', 'SGBoost']
FEATURES = {'bank': 16, 'credit': 23, 'susy': 18}
METRICS = ['setup_seconds', 'training_seconds', 'prediction_seconds', 'application_wire_bytes',
           'setup_wire_bytes', 'training_wire_bytes', 'post_training_wire_bytes',
           'training_cpu_seconds', 'process_tree_cpu_seconds', 'job_wall_seconds',
           'sampled_peak_process_tree_rss_bytes',
           'histogram_ciphertexts',
           'upstream_logical_owner_copy_bytes',
           'accuracy', 'auc', 'log_loss', 'verified_internal_nodes']


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(4*1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def source_snapshot():
    files = [ROOT/'run_distributed.py', ROOT/'XGB_MPC/validate.py',
             ROOT/'run.py', Path(__file__).resolve()]
    files += [ROOT/'data/raw'/name for name in ('bank-full.csv', 'default of credit card clients.csv', 'SUSY.csv.gz', 'susy_pool.csv')]
    for directory in ('XGB_MPC/native', 'XGB_MPC/preprocessing', 'EzBoost/native', 'EzBoost/EzBoost', 'tools/native/EzPC/SCI',
                      'projects/sgboost_plus', 'projects/sgboost_java', 'distributed', 'common'):
        files += [p for p in (ROOT/directory).rglob('*') if p.suffix in ('.py', '.cpp', '.cc', '.hpp', '.h', '.mpc', '.cmake', '.java', '.sh') or p.name=='CMakeLists.txt']
    files += [ROOT/'artifacts/build/xgb_mpc_native/xgb_mpc_role']
    files += [ROOT/'artifacts/build/ezboost_original/bin'/b for b in ('party','S1','S2','user')]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files)) if p.is_file()}


def matrix(settings):
    """Overlapping axis points share a measured cell, never a duplicated run."""
    points = {}
    def add(trees, value, parties, axis):
        split = value-1 if settings['depth_definition']=='paper_levels' else value
        if split < 0:
            raise ValueError('negative split depth')
        key = (trees, split, parties)
        point = points.setdefault(key, dict(trees=trees, split_depth=split, tree_levels=split+1,
                                            depth_value=value, parties=parties, passive_parties=parties-1, axes=[]))
        if axis not in point['axes']: point['axes'].append(axis)
    cumulative=settings.get('tree_curve_mode')=='cumulative'
    for trees in ([settings['fixed_trees']] if cumulative else settings['tree_values']):
        add(trees, settings['fixed_depth'], settings['default_parties'], 'trees')
    for depth in settings['depth_values']:
        add(settings['fixed_trees'], depth, settings['default_parties'], 'depth')
    for parties in ([p+1 for p in settings['passive_parties']] if settings.get('passive_parties') else settings['parties']):
        add(settings['fixed_trees'], settings['fixed_depth'], parties, 'parties')
    if settings.get('exclude_reference'):
        points.pop((settings['fixed_trees'], settings['fixed_depth'] - 1, settings['default_parties']))
    jobs = []

    for algorithm in settings['algorithms']:
        for dataset in settings['datasets']:
            if dataset=='susy' and algorithm in settings.get('skip_susy_for',[]):
                continue
            for bandwidth in settings['bandwidths']:
                for repeat in range(settings['repeats']):
                    for point in points.values():
                        job = dict(algorithm=algorithm, dataset=dataset, features=FEATURES[dataset],
                                   bandwidth_MBps=bandwidth, latency_ms=settings['latency_ms'], repeat=repeat, **point)
                        job['id'] = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:14]
                        jobs.append(job)
    if settings.get('retry_from'):
        previous=Path(settings['retry_from']).resolve()
        if not (previous/'finished.json').is_file():
            raise ValueError('retry source must be a completed suite')
        previous_plan=json.loads((previous/'plan.json').read_text())


        ignored={'suite_name','memory_limit_gib','retry_from'}
        old=previous_plan['settings']
        differences={key for key in old.keys()|settings.keys()
                     if key not in ignored and old.get(key)!=settings.get(key)}
        if differences:raise ValueError(f'retry changes experiment settings: {sorted(differences)}')
        failed={record['id'] for path in (previous/'jobs').glob('*.result.json')
                if (record:=json.loads(path.read_text())).get('status') in ('failed','timeout','interrupted')}
        jobs=[job for job in jobs if job['id'] in failed]
        if {job['id'] for job in jobs}!=failed:
            raise ValueError('retry source has failed jobs outside requested experiment matrix')
        if not jobs:raise ValueError('retry source has no failed experiments')
    return jobs


def susy_source(settings, suite):
    count = settings['susy_train_rows'] * 5 // 4
    if count*4//5 != settings['susy_train_rows']:
        raise ValueError('SUSY train rows must be divisible by four')
    pool = ROOT/'data/raw/susy_pool.csv'
    if settings['susy_train_rows'] == 100000 and pool.exists():
        return pool, 125000
    raw = ROOT/'data/raw/SUSY.csv.gz'
    target = ROOT/'data/raw'/f"susy_paper_n{count}_seed{settings['seed']}.csv"
    metadata = target.with_suffix('.sampling.json')
    spec = dict(rows=count, seed=settings['seed'], source_sha256=digest(raw), source_rows=5_000_000,
                labels='first column moved to last; no feature columns removed')
    if target.exists():
        if not metadata.exists() or any(json.loads(metadata.read_text()).get(k)!=v for k,v in spec.items()):
            raise FileExistsError(f'Unverified or mismatched SUSY pool: {target}')
        return target, 0
    import numpy as np
    indices = np.sort(np.random.default_rng(settings['seed']).choice(5_000_000, size=count, replace=False))
    temp = target.with_suffix('.csv.tmp')
    pos = 0
    with gzip.open(raw, 'rb') as inp, temp.open('wb') as out:
        out.write((','.join([f'f{i}' for i in range(18)]+['label'])+'\n').encode())
        for source_row, line in enumerate(inp):
            if pos == count: break
            if source_row != indices[pos]: continue
            label, separator, values = line.rstrip(b'\r\n').partition(b',')
            if not separator or values.count(b',')!=17 or float(label) not in (0.,1.):
                raise ValueError(f'Invalid SUSY record {source_row}')
            out.write(values+b','+label+b'\n')
            pos += 1
            if pos % 100000 == 0: print(f'SUSY pool {pos}/{count}', flush=True)
    if pos != count: raise ValueError('SUSY source truncated')
    temp.replace(target)
    np.save(target.with_suffix('.source_rows.npy'), indices)
    save(metadata, {**spec, 'pool_sha256':digest(target)})
    return target, 0


def input_fingerprint(directory, features):
    """Assert row alignment, label isolation and ALL original feature columns."""
    import numpy as np
    config = json.loads((directory/'config.json').read_text())
    columns = [None]*features
    row_hashes = None
    for pid in range(config['parties']):
        party = directory/f'party_{pid}'
        meta = json.loads((party/'metadata.json').read_text())
        with np.load(party/'features.npz') as arrays:
            current = {key:hashlib.sha256(arrays[key].astype('<i8').tobytes()).hexdigest()
                       for key in ('train_ids','test_ids')}
            if row_hashes is None: row_hashes=current
            if current != row_hashes: raise AssertionError('unaligned input rows')
            train, test = arrays['train'], arrays['test']
            if train.shape[0]!=config['train_rows'] or test.shape[0]!=config['test_rows']:
                raise AssertionError('partition row count mismatch')
            for local, global_column in enumerate(meta['global_feature_indices']):
                if columns[global_column] is not None: raise AssertionError('overlapping feature owners')
                h = hashlib.sha256()
                h.update(train[:,local].astype('<f8').tobytes())
                h.update(test[:,local].astype('<f8').tobytes())
                columns[global_column]=h.hexdigest()
        if pid != config['active'] and (party/'labels.npz').exists():
            raise AssertionError('labels at passive owner')
    if any(value is None for value in columns): raise AssertionError('features were removed')
    with np.load(directory/f"party_{config['active']}"/'labels.npz') as labels:
        label_hash = {key:hashlib.sha256(labels[key].astype('u1').tobytes()).hexdigest() for key in ('train','test')}
    return dict(row_hashes=row_hashes, label_hashes=label_hash, feature_hashes=columns,
                train_rows=config['train_rows'], test_rows=config['test_rows'], features=features)


def partition(settings, suite, dataset, parties):
    directory = suite/'partitions'/dataset/f'p{parties}'
    if (directory/'input_fingerprint.json').exists():
        return directory
    raw, rows = {
        'bank': (ROOT/'data/raw/bank-full.csv',0),
        'credit': (ROOT/'data/raw/default of credit card clients.csv',0),
    }.get(dataset, (None,None))
    if dataset=='susy': raw, rows = susy_source(settings,suite)
    old_name = dataset if dataset!='susy' else 'susy100k'
    cached = ROOT/'data/partitions'/f'xgb_native_{old_name}_p{parties}'
    for candidate in settings.get('reuse_partitions', []):
        proposed=Path(candidate)/dataset/f'p{parties}'
        if (proposed/'config.json').exists():
            cached=proposed;break
    cached_config = json.loads((cached/'config.json').read_text()) if (cached/'config.json').exists() else {}
    compatible = (cached_config.get('features')==FEATURES[dataset] and
                  (not settings.get('fixed_active_features') or cached_config.get('partitioning',{}).get('active_feature_count')==FEATURES[dataset]//4) and
                  cached_config.get('parties')==parties and
                  cached_config.get('parameters',{}).get('seed')==settings['seed'] and
                  cached_config.get('source_sha256')==digest(raw) and
                  (dataset!='susy' or cached_config.get('train_rows')==settings['susy_train_rows']))
    directory.mkdir(parents=True, exist_ok=True)
    if compatible:
        for pid in range(parties):
            target=directory/f'party_{pid}'
            if not target.exists(): target.symlink_to(cached/f'party_{pid}',target_is_directory=True)
        save(directory/'config.json',cached_config)
    else:
        argv=[str(PYTHON),'-m','distributed.prepare','--data',str(raw),'--directory',str(directory),
              '--parties',str(parties),'--features',str(FEATURES[dataset]),'--rows',str(rows),
              '--trees','6','--depth','2','--bins',str(settings['bins']),'--min-leaf','1',
              '--reg-lambda','1','--gamma','0','--learning-rate','0.3','--seed',str(settings['seed']),
              '--base-port',str(44000+100*parties)]
        if settings.get('fixed_active_features'):
            argv+=['--active-feature-count',str(FEATURES[dataset]//4)]
        with (directory/'prepare.log').open('w') as handle:
            subprocess.run(argv,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,check=True)
    signature = input_fingerprint(directory,FEATURES[dataset])
    if settings.get('fixed_active_features'):
        cfg=json.loads((directory/'config.json').read_text())
        active_meta=json.loads((directory/f"party_{cfg['active']}"/'metadata.json').read_text())
        signature['fixed_active_columns']=active_meta['global_feature_indices']
    canonical=suite/'partitions'/dataset/'canonical_input.json'
    if canonical.exists() and json.loads(canonical.read_text())!=signature:
        raise AssertionError('changing participant count changed data or feature dimensions')
    save(canonical,signature)
    save(directory/'input_fingerprint.json',signature)
    return directory


def configuration(settings, suite, job):
    directory=partition(settings,suite,job['dataset'],job['parties'])
    config=json.loads((directory/'config.json').read_text())
    config['parameters'].update(trees=job['trees'],depth=job['split_depth'],bins=settings['bins'],
                                min_leaf=1,learning_rate=.3,reg_lambda=1.,gamma=0.,seed=settings['seed'])
    config['experiment_measurement']={'tree_curve_mode':settings.get('tree_curve_mode','independent'),
        'checkpoint_transport':'local shared filesystem; no algorithm TCP messages',
        'training_boundary':'completed tree; measurable meter CPU and coordination pauses excluded'}
    bits=settings['ckks_scale_bits']
    layer=settings['histogram_layout']=='layer'
    if layer and bits!=48: raise ValueError('whole-layer profile requires scale bits 48')
    config['xgb_mpc'].update(coeff_mod_bit_sizes=[60,bits,bits if layer else 60],global_scale=2**bits,ciphertext_packing='packed',
                            native_histogram_layout=settings['histogram_layout'],real_fraction_bits=24 if layer else 16,real_mask_bits=56 if layer else 48)
    config['xgb_mpc'].update(native_split_selection='direct',native_wire_codec=settings['wire_codec'])
    path=directory/f"config_t{job['trees']}_s{job['split_depth']}.json"
    if path.exists() and json.loads(path.read_text())!=config: raise ValueError('config mutation during suite')
    save(path,config)
    return path


def warm_selection(config_path, suite, maximum_depth):
    from XGB_MPC.native.launch import compile_selection_schedules, native_selection
    config=json.loads(config_path.read_text())
    if native_selection(config)=='direct': return
    candidates=config['features']*(config['parameters']['bins']-1)
    name=compile_selection_schedules(config_path)
    mp=ROOT/'tools/native/MP-SPDZ-0.4.3'

    counts=[1]+list(range(2,(1 << max(0,maximum_depth-1))+1,2))
    for count in counts:
        schedule=f'{name}-{count}-{candidates}'
        if (mp/'Programs/Schedules'/f'{schedule}.sch').exists(): continue
        with (suite/f'{schedule}.compile.log').open('w') as handle:
            subprocess.run([str(ROOT/'.venv-crypto/bin/python'),'compile.py',name,str(count),str(candidates)],
                           cwd=mp,stdout=handle,stderr=subprocess.STDOUT,check=True)


class ExistingWorker:
    def __init__(self,pid,marker):self.pid=pid;self.marker=marker
    def poll(self):
        r=subprocess.run(['ps','-p',str(self.pid),'-o','stat=,command='],capture_output=True,text=True)
        if r.returncode and r.stderr.strip():raise RuntimeError('cannot inspect adopted worker: '+r.stderr.strip())
        line=r.stdout.strip()
        return None if line and not line.startswith('Z') and '--worker' in line and self.marker in line else 0
    def wait(self,timeout=None):
        deadline=None if timeout is None else time.monotonic()+timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic()>deadline:raise subprocess.TimeoutExpired(['existing-worker',str(self.pid)],timeout)
            time.sleep(.05)
        return 0


def stop_tree(process):
    """Track descendants before sending TERM; never target unrelated processes."""
    listing=subprocess.run(['ps','-axo','pid=,ppid=,pgid='],capture_output=True,text=True,check=True)
    rows=[tuple(map(int,line.split())) for line in listing.stdout.splitlines() if len(line.split())==3]
    descendants={process.pid}
    changed=True
    while changed:
        changed=False
        for pid,parent,_ in rows:
            if parent in descendants and pid not in descendants:
                descendants.add(pid); changed=True
    groups={group for pid,_,group in rows if pid in descendants and group>1 and group!=os.getpgrp()}
    from distributed.process_groups import signal_groups
    signal_groups(groups,signal.SIGTERM)
    try: process.wait(timeout=8)
    except subprocess.TimeoutExpired: pass
    signal_groups(groups,signal.SIGKILL)
    process.wait()
    from distributed.process_groups import live_groups
    deadline=time.monotonic()+3
    while groups&live_groups() and time.monotonic()<deadline:time.sleep(.05)
    if groups&live_groups():raise RuntimeError('owned process groups survived termination')


def resident_bytes(root_pid):
    """Sample this launcher's descendants only; ps reports RSS in KiB."""
    listing=subprocess.run(['ps','-axo','pid=,ppid=,rss='],capture_output=True,text=True,check=True)
    rows=[tuple(map(int,line.split())) for line in listing.stdout.splitlines() if len(line.split())==3]
    descendants={root_pid}
    changed=True
    while changed:
        changed=False
        for pid,parent,_ in rows:
            if parent in descendants and pid not in descendants:
                descendants.add(pid); changed=True
    return 1024*sum(rss for pid,_,rss in rows if pid in descendants)


def validate_output(algorithm, config_path, output):
    config=json.loads(config_path.read_text())
    if algorithm=='XGB_MPC':
        from XGB_MPC.validate import validate
        return validate(config_path,output)
    if algorithm=='SGBoost':
        from projects.sgboost_java.validate import validate
        return validate(config_path,output)
    if algorithm=='EzBoost':
        if algorithm=='EzBoost' and (output/'model.native.json').exists():
            from EzBoost.native.validate import validate
            return validate(config_path,output)
        raise FileNotFoundError(output/'model.native.json')

    if algorithm=='SGBoost+':
        from distributed.validate import check
        return check(algorithm,output,config,config_path.parent)
    raise NotImplementedError(f'No numeric verifier registered for {algorithm}')


def worker(specification):
    spec=json.loads(Path(specification).read_text())
    suite=Path(spec['suite']); settings=spec['settings']; job=spec['job']; config=Path(spec['config'])
    actual_config=json.loads(config.read_text())
    expected={'trees':job['trees'],'depth':job['split_depth']}
    if any(actual_config['parameters'][key]!=value for key,value in expected.items()) or actual_config['parties']!=job['parties'] or actual_config['features']!=job['features']:
        raise ValueError('job metadata differs from actual configuration')
    output=ROOT/'artifacts/results'/job['algorithm']/spec['run_name']
    output.parent.mkdir(parents=True,exist_ok=True)
    record={**job,'output':str(output.relative_to(ROOT)),'config':str(config.relative_to(ROOT)),
            'status':'running','started_at':time.time()}
    result_path=suite/'jobs'/f"{job['id']}.result.json"
    if settings.get('job_cpus'):
        record['cpu_ids']=sorted(os.sched_getaffinity(0))
        if len(record['cpu_ids'])!=settings['job_cpus']:
            raise RuntimeError('worker CPU affinity differs from plan')
    save(result_path,record)
    argv=[str(PYTHON),'run_distributed.py','--algorithm',job['algorithm'],'--experiment',str(config),
          '--run-name',spec['run_name'],'--bandwidth-mbps',str(job['bandwidth_MBps']),
          '--latency-ms',str(job['latency_ms']),'--timeout',str(settings['timeout']),
          '--xgb-mpc-backend','native','--xgb-packing','packed','--sgboost-compression','packed',
          '--ezboost-backend','native',
          '--xgb-native-selection','direct','--wire-codec',settings['wire_codec'],
          '--xgb-histogram-layout',settings['histogram_layout']]

    env={**os.environ,'VFL_TREE_CHECKPOINTS':'1' if settings.get('tree_curve_mode')=='cumulative' else '0',
         'VFL_SOCKET_TIMEOUT':str(settings['timeout']), 'OMP_NUM_THREADS':'1',
         'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONUNBUFFERED':'1'}
    compact=settings.get('compact_report',False)
    live_log=suite/'jobs'/f"{spec['run_name']}.log"
    if compact:
        env.update(VFL_COMPACT_LOGS='1',VFL_ROLE_LOG=str(live_log))
    before=resource.getrusage(resource.RUSAGE_CHILDREN); started=time.monotonic()
    process=None; monitor_cpu=0.; peak_rss=0; next_memory_sample=0.
    memory_limit=settings['memory_limit_gib']*1024**3
    try:
        with live_log.open('a' if compact else 'w') as handle:
            process=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
            record['launcher_pid']=process.pid; save(result_path,record)
            deadline=started+settings['timeout']
            while process.poll() is None:
                if time.monotonic()>=next_memory_sample:
                    monitor_before=resource.getrusage(resource.RUSAGE_CHILDREN)
                    rss=resident_bytes(process.pid)
                    monitor_after=resource.getrusage(resource.RUSAGE_CHILDREN)
                    monitor_cpu+=monitor_after.ru_utime+monitor_after.ru_stime-monitor_before.ru_utime-monitor_before.ru_stime
                    peak_rss=max(peak_rss,rss)
                    next_memory_sample=time.monotonic()+1.
                    if memory_limit and rss>memory_limit:
                        raise MemoryError(f'process-tree RSS {rss} exceeded limit {int(memory_limit)} bytes')
                if time.monotonic()>deadline:
                    stop_tree(process)
                    raise TimeoutError('whole-job wall-clock budget exceeded')
                time.sleep(.2)
        after=resource.getrusage(resource.RUSAGE_CHILDREN)
        record['process_tree_cpu_seconds']=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime-monitor_cpu
        record['job_wall_seconds']=time.monotonic()-started
        if process.returncode==124: raise TimeoutError('launcher or participant timeout; see job log')
        if process.returncode: raise RuntimeError(f'experiment launcher exit {process.returncode}; see job log')
        metrics=json.loads((output/'metrics.json').read_text())
        if any(metrics['parameters'][key]!=value for key,value in expected.items()) or metrics['data_parties']!=job['parties']:
            raise AssertionError('executed tree/depth/participant configuration differs from requested job')
        record['execution_mode']=metrics['execution_mode']
        if job['algorithm']=='SGBoost':
            if metrics.get('backend')!='java_fe_she':raise AssertionError('formal SGBoost must use standalone Java')
            record['backend']='java_fe_she'
        if job['algorithm']=='EzBoost':
            if metrics.get('backend')!='native':raise AssertionError('formal EzBoost must use original C++ / SCI')
            record['backend']='original_cpp_sci'
        if job['algorithm']=='XGB_MPC':
            if metrics.get('split_selection')!='direct' or metrics.get('wire_codec')!=settings['wire_codec']:
                raise AssertionError('native selection/codec differs from requested experiment')
            if 'histogram_protocol' in metrics:
                record.update(histogram_protocol=metrics['histogram_protocol'], evaluated_nodes=metrics['evaluated_nodes'])
            record.update(split_selection=metrics['split_selection'],wire_codec=metrics['wire_codec'],
                          wire_encoding=metrics['wire_encoding'],histogram_layout=metrics['histogram_layout'],
                          training_message_breakdown=metrics.get('training_message_breakdown',{}))
            if metrics['histogram_layout']!=settings['histogram_layout']:
                raise AssertionError('histogram layout differs from requested experiment')
        if metrics['network']['bandwidth_MBps']!=job['bandwidth_MBps'] or metrics['network']['latency_ms']!=job['latency_ms']:
            raise AssertionError('executed network differs from requested network')
        if metrics['application_wire_bytes']!=metrics['total_received_bytes']:
            raise AssertionError('send/receive byte totals disagree')
        record.update({key:metrics[key] for key in METRICS if key in metrics})
        replay=validate_output(job['algorithm'],config,output)
        record.update(status='success',numeric_validation=replay)
        record['verified_internal_nodes']=replay.get('verified_internal_nodes')
        if settings.get('tree_curve_mode')=='cumulative':
            points=json.loads((output/'tree_checkpoints/cumulative.json').read_text())['points']
            if [p['trees'] for p in points]!=list(range(1,job['trees']+1)):
                raise AssertionError('missing completed-tree checkpoints')
            for key in ('training_seconds','training_cpu_seconds','training_wire_bytes'):
                values=[p[key] for p in points]
                if any(not math.isfinite(value) or value < 0 for value in values):
                    raise AssertionError(f'invalid checkpoint metric: {key}')
                if any(b<a for a,b in zip(values,values[1:])):raise AssertionError('nonmonotonic tree costs')
            last=points[-1]
            if last['training_wire_bytes']>record['training_wire_bytes']:
                raise AssertionError('checkpoint contains more bytes than full training')
            record['tree_checkpoints']=points
            for key in ('training_seconds','training_cpu_seconds','training_wire_bytes'):
                record['protocol_'+key]=record.get(key)
                record[key]=last[key]
            if record.get('training_message_breakdown'):
                residual=sum(record['training_message_breakdown'].values())-record['training_wire_bytes']
                record['training_message_breakdown']['other_control']-=residual
                if record['training_message_breakdown']['other_control']<0:
                    raise AssertionError('invalid checkpoint message breakdown')


        if job['algorithm'] in ('XGB_MPC','EzBoost','SGBoost') and not settings['retain_native_inputs']:
            removed=[]
            scratch=(

                     [output/'active.bin',*output.glob('owner_*.bin')] if job['algorithm']=='XGB_MPC'
                     else ([output/'active.csv',output/'test.csv',*output.glob('owner_*.csv')] if job['algorithm']=='SGBoost'
                           else [output/'test.csv',*output.glob('owner_*.csv')]))
            for path in scratch:
                if path.exists():
                    removed.append({'name':path.name,'bytes':path.stat().st_size})
                    path.unlink()
            save(output/'discarded_temporary_inputs.json',removed)
    except BaseException as error:
        if process is not None and process.poll() is None:
            try:stop_tree(process)
            except BaseException as cleanup_error:
                record['cleanup_error']=f'{type(cleanup_error).__name__}: {cleanup_error}'
        after=resource.getrusage(resource.RUSAGE_CHILDREN)
        record.update(status='timeout' if isinstance(error,TimeoutError) else 'failed',error=f'{type(error).__name__}: {error}',
            process_tree_cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime-monitor_cpu,
            job_wall_seconds=time.monotonic()-started)
    finally:
        record['sampled_peak_process_tree_rss_bytes']=peak_rss
        record['memory_monitor_cpu_seconds']=monitor_cpu
        record['finished_at']=time.time(); save(result_path,record)
        if compact and live_log.exists():
            if record['status']!='success':
                with live_log.open('rb') as source:
                    source.seek(max(0,live_log.stat().st_size-65536));tail=source.read().decode(errors='replace')
                with (suite/'failures.log').open('a') as errors:
                    errors.write('\n'+json.dumps({k:record.get(k) for k in ('id','algorithm','dataset','trees','tree_levels','parties','error')},ensure_ascii=False)+'\n'+tail+'\n')
    return 0 if record['status']=='success' else 1


def cost_line(record):
    def value(key,scale=1):
        v=record.get(key)
        return f'{v/scale:.3f}' if isinstance(v,(float,int)) and math.isfinite(v) else '—'
    mode='（一次训练的累计值）' if record.get('measurement')=='cumulative_tree_prefix' else ''
    return (f"{record['algorithm']} / {record['dataset']} / T={record['trees']}{mode}, "
            f"总层数={record['tree_levels']}, 被动方={record['parties']-1}, 数据方合计={record['parties']}, {record['bandwidth_MBps']:g} MB/s："
            f"{record['status']}；训练 {value('training_seconds')} s；训练 CPU {value('training_cpu_seconds')} s；"
            f"整次 CPU {value('process_tree_cpu_seconds')} s；训练通信 {value('training_wire_bytes',1e6)} MB；"
            f"总通信 {value('application_wire_bytes',1e6)} MB；"
            f"采样峰值 RSS {value('sampled_peak_process_tree_rss_bytes',1024**3)} GiB")


def write_compact_report(suite,plan,records):
    settings=plan['settings']
    indexed={(r['algorithm'],r['dataset'],r['trees'],r['tree_levels'],r['parties']):r for r in records}
    selected={(j['algorithm'],j['dataset'],j['trees'],j['tree_levels'],j['parties']) for j in plan['jobs']}
    progress=json.loads((suite/'progress.json').read_text()) if (suite/'progress.json').exists() else {}
    lines=['# 对比实验进度与结果','',f"最后更新：{time.strftime('%Y-%m-%d %H:%M:%S %Z')}。",'',
           '执行顺序：'+' → '.join(settings['algorithms'])+'。每个方案全部跑完后进入下一个方案；实验严格串行，同一实验各角色并行。',
           (f"网络：每角色总出口 {settings['bandwidths'][0]:g} MB/s（十进制）" if settings['bandwidths'][0]
            else '网络：不限速（未施加人工带宽限制）')+
           f"，额外单向延迟 {settings['latency_ms']:g} ms；桶数 {settings['bins']}；总层数包含根与叶。",
           f"实际训练计划 {progress.get('planned_jobs',81)} 次；状态：{progress.get('statuses',{})}。新目录重新测量，不复用历史耗时。",'',
           ('本轮 SUSY 运行方案：'+'、'.join(a for a in settings['algorithms']
                if a not in settings.get('skip_susy_for',[]))+'。'
            if 'susy' in settings['datasets'] else '本轮不包含 SUSY。'),
           '树数曲线：固定总层数3、被动方3，实际训练6棵，读取完成第2/3/4/5/6棵的累计检查点。',
           '树高曲线：固定6棵、被动方3，总层数取2/3/4/5/6。参与方曲线：固定总层数3、6棵、特征总数及主动方特征不变，被动方取1/2/3/4/5。重合基准复用同一次实测。','',
           '## 数据集与实验设计','',
           '| 数据集 | 训练/测试样本 | 特征总数 | 主动方特征数 | 实验组 | 固定参数 | 变量 |',
           '|---|---:|---:|---:|---|---|---|']
    for dataset in settings['datasets']:
        n,nt=(36168,9043) if dataset=='bank' else (24000,6000) if dataset=='credit' else (settings['susy_train_rows'],settings['susy_train_rows']//4)
        f=FEATURES[dataset]
        for group,fixed,variable in [('棵数',f'总层数=3；被动方=3；F={f}','棵数=2,3,4,5,6（累计）'),
                                     ('树高',f'棵数=6；被动方=3；F={f}','总层数=2,3,4,5,6'),
                                     ('参与方',f'总层数=3；棵数=6；F={f}','被动方=1,2,3,4,5')]:
            lines.append(f'| {dataset.upper()} | {n:,}/{nt:,} | {f} | {f//4} | {group} | {fixed} | {variable} |')
    if settings.get('retry_from'):
        lines += ['',f"本目录仅补跑 {Path(settings['retry_from']).name} 的失败项；原记录保留。执行器内存上限 {settings['memory_limit_gib']:g} GiB；模型与数值校验标准不变。"]
    current_path=suite/'current_job.json'
    if current_path.exists():
        current=json.loads(current_path.read_text());job=current.get('job')
        if job:
            elapsed=max(0,time.time()-current.get('started_at',time.time()))
            state='准备输入/初始化或训练中'
            r=next((r for r in records if r.get('id')==job['id']),None)
            if r and r.get('tree_checkpoints'):
                done=r['tree_checkpoints'][-1]['trees'];state=f'已完成 {done}/{job["trees"]} 棵；训练或收尾/复算中'
            if r and r['status'] not in ('running','provisional'):state=r['status']
            lines += ['',f"当前：**{job['algorithm']} / {job['dataset'].upper()} / 总层数{job['tree_levels']} / 6棵 / 被动方{job['parties']-1}**；{state}；本次任务经过 {elapsed/60:.1f} 分钟。"]
    lines += ['', '## 结果（随实验自动更新）','',
              (

               '墙钟与CPU统一读取逐树完成的构树检查点，排除计量协调暂停；CPU为角色进程CPU之和，不是纯计算墙钟。通信为构树阶段实际发送字节之和，每条消息计一次，不含TCP/IP头；初始化、预测和最终模型上传不在本表构树成本中。'),
              '“待校验”是当前训练检查点，尚未完成整次独立复算；仅“通过”可用于论文。缺失值为 —。','',
              '| 方案 | 数据集 | 固定参数 | 变量 | 状态 | 构树墙钟 s | 构树 CPU s | 构树通信 MB |',
              '|---|---|---|---|---|---:|---:|---:|']
    for algorithm in settings['algorithms']:
        for dataset in settings['datasets']:
            if dataset=='susy' and algorithm in settings.get('skip_susy_for',[]):continue
            base=dict(trees=6,tree_levels=3,parties=settings['default_parties'])
            axes=[('trees',settings['tree_values'],f'总层数3；被动方3；F={FEATURES[dataset]}','棵数'),
                  ('tree_levels',settings['depth_values'],f'棵数6；被动方3；F={FEATURES[dataset]}','总层数'),
                  ('parties',[p+1 for p in settings['passive_parties']],f'总层数3；棵数6；F={FEATURES[dataset]}','被动方')]
            for variable,values,fixed,label in axes:
                for value in values:
                    point={**base,variable:value};r=indexed.get((algorithm,dataset,point['trees'],point['tree_levels'],point['parties']))
                    if settings.get('retry_from') and (algorithm,dataset,point['trees'],point['tree_levels'],point['parties']) not in selected:
                        continue
                    status='待运行' if r is None else {'success':'通过','running':'运行中','provisional':'待校验','failed':'失败','timeout':'超时','interrupted':'中断'}.get(r['status'],r['status'])
                    def val(key,scale=1):
                        v=r.get(key) if r else None
                        return f'{v/scale:.3f}' if isinstance(v,(int,float)) and math.isfinite(v) else '—'
                    display=value-1 if variable=='parties' else value
                    lines.append(f'| {algorithm} | {dataset.upper()} | {fixed} | {label}={display} | {status} | {val("training_seconds")} | {val("training_cpu_seconds")} | {val("training_wire_bytes",1e6)} |')
    failures=[r for r in records if r.get('error')]
    if failures:
        lines += ['', '## 失败记录','']
        seen=set()
        for r in failures:
            identifier=r.get('parent_job',r['id'])
            if identifier in seen:continue
            seen.add(identifier);error=r['error'].replace('\n',' ').replace('|','/');lines.append(f"- {r['algorithm']} / {r['dataset']} / {identifier}：{error[:400]}")
    lines += ['', '实现口径：XGB_MPC=C++/OpenFHE整层CKKS；SGBoost+=独立BFV实现；EzBoost=原C++/SCI（数据方由Party模拟）；SGBoost=独立Java FE/SHE。原实现/安全模式及数值语义差异保留，不以“通过复算”声称都等价于标准XGBoost。',
              '每次运行的完整日志保存在 jobs/，失败和超时的末尾诊断追加到 failures.log。']
    pause=suite/'pause_state.json'
    if pause.exists() and json.loads(pause.read_text()).get('status')=='paused':lines[0:0]=['> 实验已暂停，以下为已有记录。','']
    if (suite/'scheduling_stopped.json').exists():
        lines[0:0]=['> 已在首个未成功的实验后停止调度；未启动后续任务，失败证据保留。','']
    (suite/'comparison.md').write_text('\n'.join(lines)+'\n')


def write_cost_reports(suite,plan,records):
    if plan['settings'].get('compact_report'):
        return write_compact_report(suite,plan,records)
    indexed={record['id']:record for record in records}
    reports=suite/'reports'; reports.mkdir(exist_ok=True)
    lines=['# 逐点实验开销', '',f"最后刷新：{time.strftime('%Y-%m-%d %H:%M:%S %Z')}。",'',
           '单位：十进制 MB、秒；总层数含根和叶子。每个点独立实测，重叠曲线点复用，不重复计数。',
           '训练 CPU 为各角色训练 CPU 之和；整次 CPU 含准备/初始化/训练/预测。缺失值为未采集，不能当作 0。',
           '失败点保留可用的实测开销及错误，不进入通过数值校验的均值。', '',
           '累计树数点来自一次六棵树训练的实际检查点；2～5棵点的总通信只计初始化至该检查点，不含预测。其精度指标和整次CPU留空。', '',
           'EzBoost 使用所附原版 C++/SCI；原程序在同一个 Party 进程中模拟所有数据方。统计全部 ZMQ/SCI 实际 TCP 发送；数据方之间的本地掩码复制单独记为 upstream_logical_owner_copy_bytes，不算作实际网络流量。', '',
           'P 为数据方总数（含 1 个主动方）；被动方数=P−1。序号是完整实验配置编号，训练时间是该行全部树的合计。', '',
           '| 序号 | 方案 | 数据集 | T | 总层数 | P | MB/s | 状态 | 训练 s | 训练 CPU s | 整次 CPU s | 训练通信 MB | 总通信 MB |',
           '|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    deferred=plan['settings'].get('skip_susy_for',[])
    if deferred:
        lines[4:4]=[f"按用户要求暂不运行 SUSY 的方案：{', '.join(deferred)}。这些任务不计入当前计划。",'']
    actual_progress=json.loads((suite/'progress.json').read_text()) if (suite/'progress.json').exists() else {}
    lines[4:4]=[f"实际训练任务状态：{actual_progress.get('statuses',{})}；计划{actual_progress.get('planned_jobs','—')}次训练、{actual_progress.get('planned_curve_points',len(plan['jobs']))}个曲线点。",'',
        'provisional 表示实际累计检查点已采集、整次任务尚未完成复算，不进入成功均值。','']
    current_file=suite/'current_job.json'
    if current_file.exists():
        current=json.loads(current_file.read_text());job=current.get('job')
        if job:
            source=suite/'jobs'/f"{job['id']}.result.json"
            if source.exists():
                r=json.loads(source.read_text());point_file=ROOT/r.get('output','missing')/'tree_checkpoints/cumulative.json'
                if r['status']=='running' and point_file.exists():
                    points=json.loads(point_file.read_text())['points']
                    lines[4:4]=[f"当前：{job['algorithm']} / {job['dataset']} / 总层数{job['tree_levels']} / 被动方{job['parties']-1}；已完成{points[-1]['trees']}/{job['trees']}棵，下一棵训练中或进行收尾。",'',
                        '| 当前任务累计树数 | 训练秒 | 累计CPU秒 | 训练通信MB |','|---:|---:|---:|---:|',
                        *[f"| {p['trees']} | {p['training_seconds']:.3f} | {p['training_cpu_seconds']:.3f} | {p['training_wire_bytes']/1e6:.3f} |" for p in points],'']
    for index,job in enumerate(plan['jobs'],1):
        record=indexed.get(job['id'])
        if not record: continue
        def val(key,scale=1):
            v=record.get(key)
            return f'{v/scale:.3f}' if isinstance(v,(int,float)) and math.isfinite(v) else '—'
        lines.append(f"| {index} | {job['algorithm']} | {job['dataset']} | {job['trees']} | {job['tree_levels']} | "
                     f"{job['parties']} | {job['bandwidth_MBps']:g} | {record['status']} | {val('training_seconds')} | "
                     f"{val('training_cpu_seconds')} | {val('process_tree_cpu_seconds')} | {val('training_wire_bytes',1e6)} | {val('application_wire_bytes',1e6)} |")
        report=[f"# 实验 {index}/{len(plan['jobs'])}",'',cost_line(record),'',
                f"采集方式：{record.get('measurement','完整训练；训练成本截至最后一棵树完成')}；实际训练任务：{record.get('parent_job',record['id'])}。",'',
                f"参数：训练样本和数据分区见 `{record['config']}`；特征 {job['features']}；桶数 {plan['settings']['bins']}；"
                f"单向延迟 {job['latency_ms']:g} ms；重复编号 {job['repeat']+1}。",'',
                '| 阶段 | 墙钟时间 s | 发送通信 MB |','|---|---:|---:|',
                f"| 准备及初始化 | {val('setup_seconds')} | {val('setup_wire_bytes',1e6)} |",
                f"| 训练 | {val('training_seconds')} | {val('training_wire_bytes',1e6)} |",
                f"| 预测/收尾 | {val('prediction_seconds')} | {val('post_training_wire_bytes',1e6)} |",'',
                f"数值校验：{'通过' if record['status']=='success' else '未通过或未完成'}。",
                f"原始输出：`{record.get('output','—')}`。",f"执行版本：`{record.get('execution_mode','—')}`。"]
        if record.get('error'): report+=['',f"失败原因：{record['error']}"]
        if record.get('training_message_breakdown'):
            report+=['','| 训练消息类型 | 实际发送 MB |','|---|---:|']
            report += [f'| {key} | {value/1e6:.6f} |' for key,value in record['training_message_breakdown'].items()]
        (reports/f"{job['id']}.md").write_text('\n'.join(report)+'\n')
    pause_file=suite/'pause_state.json'
    if pause_file.exists() and json.loads(pause_file.read_text()).get('status')=='paused':
        lines[0:0]=['> **实验已暂停**。控制器和当前训练进程已停止；下表保留暂停前的采集进度。','']
    (suite/'cost_report.md').write_text('\n'.join(lines)+'\n')


def expand_tree_curves(plan,actual_records):
    indexed={r['id']:r for r in actual_records};records=[];jobs=[]
    for job in plan['jobs']:
        counts=plan['settings']['tree_values'] if plan['settings'].get('tree_curve_mode')=='cumulative' and 'trees' in job['axes'] else [job['trees']]
        for trees in counts:
            virtual=trees!=job['trees']
            identifier=job['id']+f'_t{trees}' if virtual else job['id']
            axes=['trees'] if virtual else job['axes']
            jobs.append({**job,'id':identifier,'trees':trees,'axes':axes})
            if job['id'] not in indexed:continue
            parent=indexed[job['id']]
            record={**parent,'id':identifier,'trees':trees,'axes':axes}
            if virtual:
                record.update(parent_job=job['id'],actual_trained_trees=job['trees'],measurement='cumulative_tree_prefix')
                point=next((p for p in parent.get('tree_checkpoints',[]) if p['trees']==trees),None)
                if point is not None and parent['status'] in ('success','running'):
                    record.update({key:point[key] for key in ('training_seconds','training_cpu_seconds','training_wire_bytes')})
                    if 'bandwidth_budget' in point:
                        record['bandwidth_budget']=point['bandwidth_budget']
                    if 'upstream_logical_owner_copy_bytes' in point:
                        record['upstream_logical_owner_copy_bytes']=point['upstream_logical_owner_copy_bytes']
                    record['application_wire_bytes']=parent['setup_wire_bytes']+point['training_wire_bytes']
                    if parent['status']=='running':record['status']='provisional'
                else:
                    if parent['status']=='running':continue
                    for key in METRICS:record.pop(key,None)
                for key in ('accuracy','auc','log_loss','verified_internal_nodes','prediction_seconds','post_training_wire_bytes',
                            'process_tree_cpu_seconds','job_wall_seconds','sampled_peak_process_tree_rss_bytes'):
                    record.pop(key,None)
                record.pop('training_message_breakdown',None)
            records.append(record)
    return records,jobs


def summarize(suite):
    actual_records=[json.loads(path.read_text()) for path in sorted((suite/'jobs').glob('*.result.json'))]
    for record in actual_records:
        if record['status']=='running' and record.get('output'):
            f=ROOT/record['output']/'tree_checkpoints/cumulative.json'
            if f.exists():
                c=json.loads(f.read_text());record['tree_checkpoints']=c['points'];record['setup_wire_bytes']=c['setup_wire_bytes']
    plan=json.loads((suite/'plan.json').read_text())
    records,report_jobs=expand_tree_curves(plan,actual_records)
    fields=['dataset','algorithm','trees','depth_value','split_depth','tree_levels','parties','passive_parties','features',
            'bandwidth_MBps','latency_ms','repeat','status','measurement','parent_job','actual_trained_trees',*METRICS,'error','output']
    with (suite/'results.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(records)
    groups=collections.defaultdict(list)
    keys=('dataset','algorithm','trees','split_depth','tree_levels','parties','features','bandwidth_MBps','latency_ms')
    for record in records: groups[tuple(record[key] for key in keys)].append(record)
    aggregate=[]
    for values,items in groups.items():
        row=dict(zip(keys,values)); good=[r for r in items if r['status']=='success']
        row.update(successful_repeats=len(good),failed_repeats=sum(r['status']=='failed' for r in items),
                   timeout_repeats=sum(r['status']=='timeout' for r in items),
                   interrupted_repeats=sum(r['status']=='interrupted' for r in items),
                   running_repeats=sum(r['status']=='running' for r in items))
        for metric in METRICS:
            data=[r[metric] for r in good if isinstance(r.get(metric),(int,float)) and math.isfinite(r[metric])]
            row[metric+'_mean']=statistics.mean(data) if data else None
            row[metric+'_std']=statistics.stdev(data) if len(data)>1 else None
        aggregate.append(row)
    save(suite/'summary.json',aggregate)
    if aggregate:
        with (suite/'summary.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(aggregate[0])); writer.writeheader(); writer.writerows(aggregate)
    progress=dict(planned_jobs=len(plan['jobs']),recorded_jobs=len(actual_records),
                  statuses=dict(collections.Counter(r['status'] for r in actual_records)),
                  planned_curve_points=len(report_jobs),recorded_curve_points=len(records))
    pause_file=suite/'pause_state.json'
    if pause_file.exists():
        pause=json.loads(pause_file.read_text())
        if pause.get('status')=='paused':
            progress.update(execution_state='paused',paused_at=pause['paused_at'])
    save(suite/'progress.json',progress)
    write_cost_reports(suite,{**plan,'jobs':report_jobs},records)
    return progress


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--suite-name')
    parser.add_argument('--algorithms',nargs='+',choices=ALGORITHMS,default=ALGORITHMS)
    parser.add_argument('--datasets',nargs='+',choices=list(FEATURES),default=list(FEATURES))
    parser.add_argument('--skip-susy-for',nargs='+',choices=ALGORITHMS,default=[],
                        help='defer SUSY only for these algorithms; retain their other datasets')
    parser.add_argument('--susy-train-rows',type=int,choices=(100000,1000000),default=1000000)
    parser.add_argument('--tree-values',type=int,nargs='+',default=[2,3,4,5,6])
    parser.add_argument('--tree-curve-mode',choices=('independent','cumulative'),default='independent')
    parser.add_argument('--depth-values',type=int,nargs='+',default=[2,3,4,5,6])
    parser.add_argument('--parties',type=int,nargs='+',default=[2,3,4])
    parser.add_argument('--passive-parties',type=int,nargs='+')
    parser.add_argument('--fixed-active-features',action='store_true')
    parser.add_argument('--exclude-reference',action='store_true',default=argparse.SUPPRESS)
    parser.add_argument('--default-parties',type=int,default=4)
    parser.add_argument('--fixed-trees',type=int,default=6)
    parser.add_argument('--fixed-depth',type=int,default=3)
    parser.add_argument('--depth-definition',choices=['paper_levels','split_levels'],default='paper_levels')
    parser.add_argument('--bandwidths',type=float,nargs='+',default=[20])
    parser.add_argument('--latency-ms',type=float,default=0)
    parser.add_argument('--bins',type=int,default=16)
    parser.add_argument('--wire-codec',choices=('bits','none'),default='bits')
    parser.add_argument('--histogram-layout',choices=('layer','bucket'),default='layer')
    parser.add_argument('--ckks-scale-bits',type=int,choices=(40,45,48,50),default=48)
    parser.add_argument('--memory-limit-gib',type=float,default=10.,help='sampled process-tree RSS limit; 0 disables the limit')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--timeout',type=float,default=14400)
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--job-cpus',type=int,help='Linux logical CPUs shared by all roles in a job')
    parser.add_argument('--max-jobs',type=int)
    parser.add_argument('--stop-on-failure',action='store_true',help='stop scheduling after the first failed job; retain its evidence')
    parser.add_argument('--retain-native-inputs',action='store_true')
    parser.add_argument('--compact-report',action='store_true',help='one Markdown table and combined role log per run')
    parser.add_argument('--reuse-partitions',nargs='*',default=[],help='immutable previously prepared partitions; costs always rerun')
    parser.add_argument('--retry-from',help='completed suite directory; rerun only failed jobs in a fresh suite')
    parser.add_argument('--capacity-gate-suite',help='first validate one million-row, five-passive-party run; stop if it fails')
    parser.add_argument('--detach',action='store_true',help='run the serial controller in the background with durable logs')
    parser.add_argument('--allow-controller-update',action='store_true',help='allow only controller/cleanup source changes; archive provenance')
    parser.add_argument('--adopt-worker',type=int,help='wait for this already-running worker before scheduling another job')
    args=parser.parse_args()
    if args.worker: raise SystemExit(worker(args.worker))
    if not args.suite_name: parser.error('--suite-name is required')
    if args.job_cpus is not None:
        if args.job_cpus < 2:
            parser.error('SGBoost requires at least two workers')
        if not args.plan_only:
            if not hasattr(os,'sched_getaffinity'):
                parser.error('--job-cpus requires Linux CPU affinity')
            allowed=sorted(os.sched_getaffinity(0))
            if len(allowed)<args.job_cpus:
                parser.error(f'only {len(allowed)} logical CPUs available')
            selected=allowed[:args.job_cpus]
            os.sched_setaffinity(0,selected)
            if sorted(os.sched_getaffinity(0))!=selected:
                parser.error('could not enforce requested CPU affinity')
    if not math.isfinite(args.timeout) or args.timeout<=0:
        parser.error('timeout must be finite and positive')
    if args.memory_limit_gib<0 or args.repeats<1 or min(args.parties)<2 or any(p>min(FEATURES[d] for d in args.datasets) for p in args.parties):
        parser.error('invalid repeat or participant count')
    if args.passive_parties and (min(args.passive_parties)<1 or max(args.passive_parties)>=min(FEATURES[d] for d in args.datasets)):
        parser.error('invalid passive participant count')
    if args.tree_curve_mode=='cumulative' and max(args.tree_values)!=args.fixed_trees:
        parser.error('cumulative tree curve must end at fixed-trees')
    settings={key:value for key,value in vars(args).items() if key not in ('worker','plan_only','max_jobs','detach','allow_controller_update','adopt_worker','stop_on_failure')}
    if args.job_cpus is None:
        settings.pop('job_cpus')
    if settings.get('retry_from'):
        settings['retry_from']=str(Path(settings['retry_from']).resolve())
        if settings['retry_from']==str((ROOT/'artifacts/revision'/args.suite_name).resolve()):
            parser.error('retry suite must differ from its source; preserve the original records')
    else:

        settings.pop('retry_from',None)
    suite=ROOT/'artifacts/revision'/args.suite_name
    suite.mkdir(parents=True,exist_ok=True); (suite/'jobs').mkdir(exist_ok=True)
    if args.detach:
        if args.plan_only: parser.error('--detach cannot be combined with --plan-only')
        command=[str(PYTHON),str(Path(__file__).resolve()),*[arg for arg in sys.argv[1:] if arg!='--detach']]
        with (suite/'controller.log').open('a') as handle:
            process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT,
                                     start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
        save(suite/'controller_pid.json',{'pid':process.pid,'started_at':time.time(),'command':command})
        print(json.dumps({'pid':process.pid,'suite':str(suite),'status':'launched'},ensure_ascii=False)); return
    plan_path=suite/'plan.json'
    requested=dict(settings=settings,jobs=matrix(settings),source_sha256=source_snapshot(),
        definitions=dict(depth='paper_levels maps D to code split_depth=D-1; split_levels maps D directly',
          bandwidth='decimal MB/s per role; application/MPC share one budget',latency='application-layer one-way delay; native MPC per stream chunk',
          wall='cumulative: elapsed time through completed tree checkpoint, including network waits; independent: protocol training elapsed time',
          training_cpu='sum of role CPU seconds over training; not elapsed time',
          cpu='whole experiment launcher and reaped descendant CPU; includes setup/training/prediction; excludes validation; no network waiting subtraction formula'))
    if plan_path.exists() and json.loads(plan_path.read_text())!=requested:
        previous=json.loads(plan_path.read_text())
        changed={f for f in previous['source_sha256'].keys()|requested['source_sha256'].keys()
                 if previous['source_sha256'].get(f)!=requested['source_sha256'].get(f)}
        permitted={'scripts/run_paper_network_suite.py','distributed/process_groups.py'}
        if not (args.allow_controller_update and changed<=permitted and previous['settings']==requested['settings'] and previous['jobs']==requested['jobs']):
            raise ValueError('suite settings/model source changed; use a fresh suite-name')
        history=suite/'controller_history';history.mkdir(exist_ok=True)
        stamp=time.time_ns();save(history/f'plan_{stamp}.json',previous)
        save(history/f'update_{stamp}.json',dict(changed_files=sorted(changed),at=time.time(),
            note='controller/reporting and process cleanup only; model/protocol/measurement source and data unchanged'))
    save(plan_path,requested)
    if args.compact_report:summarize(suite)
    if args.plan_only:
        print(json.dumps({'suite':str(suite),'jobs':len(requested['jobs']),'settings':settings},indent=2)); return
    if args.capacity_gate_suite:
        command=[str(PYTHON),str(Path(__file__).resolve()),'--suite-name',args.capacity_gate_suite,
                 '--algorithms','XGB_MPC','--datasets','susy','--susy-train-rows','1000000',
                 '--tree-values','6','--depth-values','3','--passive-parties','5','--default-parties','6',
                 '--fixed-active-features','--fixed-trees','6','--fixed-depth','3',
                 '--bandwidths','20','--latency-ms',str(args.latency_ms),'--repeats','1','--bins',str(args.bins),
                 '--wire-codec',args.wire_codec,'--histogram-layout',args.histogram_layout,
                 '--ckks-scale-bits',str(args.ckks_scale_bits),'--memory-limit-gib',str(args.memory_limit_gib),
                 '--timeout',str(args.timeout)]
        def gate_stop(signum,_frame): raise KeyboardInterrupt(f'capacity gate interrupted by signal {signum}')
        signal.signal(signal.SIGTERM,gate_stop)
        if args.job_cpus is not None:
            command.extend(['--job-cpus',str(args.job_cpus)])
        process=subprocess.Popen(command,cwd=ROOT,start_new_session=True)
        save(suite/'capacity_gate.json',{'status':'running','pid':process.pid,'command':command})
        try: process.wait()
        except BaseException:
            stop_tree(process)
            raise
        gate=ROOT/'artifacts/revision'/args.capacity_gate_suite
        progress=json.loads((gate/'progress.json').read_text())
        passed=process.returncode==0 and progress.get('statuses')=={'success':1}
        save(suite/'capacity_gate.json',{'status':'passed' if passed else 'failed','progress':progress,'suite':str(gate)})
        if not passed: raise RuntimeError('million-row capacity/numerical gate failed; formal matrix remains stopped')

    lock_path=ROOT/'artifacts/revision/paper_network_runner.lock'
    with lock_path.open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock.write(str(os.getpid())); lock.flush()
        def stop_signal(signum,_frame):
            raise KeyboardInterrupt(f'controller received signal {signum}')
        signal.signal(signal.SIGTERM,stop_signal)
        if sys.platform=='darwin':

            subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],
                             stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        print('PROGRESS',summarize(suite),flush=True)
        if args.adopt_worker:
            current=json.loads((suite/'current_job.json').read_text());adopted=current['job']
            current.update(controller_pid=os.getpid(),status='running',adopted_worker_pid=args.adopt_worker)
            save(suite/'current_job.json',current)
            print('ADOPT existing worker',args.adopt_worker,adopted,flush=True)
            existing=ExistingWorker(args.adopt_worker,str(suite))
            try:
                while existing.poll() is None:
                    summarize(suite);time.sleep(10)
            except BaseException:
                if existing.poll() is None:stop_tree(existing)
                result=suite/'jobs'/f"{adopted['id']}.result.json";record=json.loads(result.read_text())
                if record['status']=='running':
                    record.update(status='interrupted',error='controller interrupted while adopting existing worker',finished_at=time.time());save(result,record)
                summarize(suite);raise
            result=suite/'jobs'/f"{adopted['id']}.result.json"
            record=json.loads(result.read_text())
            if record['status']=='running':
                record.update(status='failed',error='worker exited without recording a terminal status; see controller.log',cleanup_error='worker cleanup requires verification',finished_at=time.time());save(result,record)
            if record.get('cleanup_error') and not record.get('cleanup_exit_verified'):
                raise RuntimeError('cleanup incomplete; refusing to schedule another experiment')
            print('ADOPT finished',cost_line(record),flush=True);summarize(suite)
        count=0
        for job in requested['jobs']:
            result=suite/'jobs'/f"{job['id']}.result.json"
            if result.exists() and json.loads(result.read_text())['status'] in ('success','failed','timeout'):
                continue
            if args.max_jobs is not None and count>=args.max_jobs: break
            config=configuration(settings,suite,job)
            if job['algorithm']=='XGB_MPC':
                warm_selection(config,suite,max(j['split_depth'] for j in requested['jobs']))
            run_name=f"{args.suite_name}_{job['dataset']}_{job['id']}"
            output=ROOT/'artifacts/results'/job['algorithm']/run_name
            if output.exists():
                attempt=1
                while output.with_name(run_name+f'_attempt{attempt}').exists(): attempt+=1
                run_name+=f'_attempt{attempt}'
            spec=suite/'jobs'/f"{job['id']}.spec.json"
            if result.exists():
                history=suite/'jobs/history'; history.mkdir(exist_ok=True)
                save(history/f"{job['id']}_{time.time_ns()}.json",json.loads(result.read_text()))
            save(spec,dict(suite=str(suite),settings=settings,job=job,config=str(config),run_name=run_name))
            save(suite/'current_job.json',{'controller_pid':os.getpid(),'job':job,'started_at':time.time()})
            print('START',job,flush=True)
            process=subprocess.Popen([str(PYTHON),str(Path(__file__).resolve()),'--worker',str(spec)],
                                     cwd=ROOT,start_new_session=True)
            try:
                next_report=0
                while process.poll() is None:
                    if time.monotonic()>=next_report:
                        summarize(suite);next_report=time.monotonic()+10
                    time.sleep(.2)
            except BaseException as error:
                stop_tree(process)
                record=json.loads(result.read_text()) if result.exists() else dict(job)
                record.update(status='interrupted',error=str(error),finished_at=time.time())
                save(result,record)
                summarize(suite)
                raise
            count+=1
            if result.exists():
                record=json.loads(result.read_text())
                if record['status']=='running':
                    record.update(status='failed',error=f'worker exit {process.returncode} without terminal status; see controller.log',cleanup_error='worker cleanup requires verification',finished_at=time.time())
                    save(result,record)
                if record.get('cleanup_error'):
                    summarize(suite)
                    raise RuntimeError('cleanup error; refusing to schedule another experiment')
            print('PROGRESS',summarize(suite),flush=True)
            if result.exists(): print('COST',cost_line(json.loads(result.read_text())),flush=True)
            if args.stop_on_failure and result.exists() and json.loads(result.read_text())['status']!='success':
                save(suite/'current_job.json',dict(controller_pid=os.getpid(),
                    status='stopped_after_failure',job=job,finished_at=time.time()))
                save(suite/'scheduling_stopped.json',dict(reason='first unsuccessful experiment; no subsequent jobs started',
                    job_id=job['id'],at=time.time()))
                summarize(suite)
                print('STOP: first unsuccessful experiment; evidence retained',flush=True)
                break
        progress=summarize(suite)
        if progress['recorded_jobs']==progress['planned_jobs'] and not progress['statuses'].get('running'):
            save(suite/'finished.json',{'finished_at':time.time(),**progress})
            save(suite/'current_job.json',{'controller_pid':os.getpid(),'status':'finished','finished_at':time.time()})


if __name__=='__main__': main()
