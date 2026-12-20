"""Launch the independent Java FE/SHE baseline, one JVM per data participant.

Only CSV export, process control and benchmark reporting run in Python.
No other algorithm's cryptography, transport or protocol is imported.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
PROJECT=ROOT/'projects/sgboost_java'
BUILD=ROOT/'artifacts/build/sgboost_java'
CLASSES=BUILD/'classes'


def save(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    temp.replace(path)


def java_home():
    home=Path(os.environ.get('JAVA_HOME',ROOT/'tools/jdk-17.0.21.1+2/Contents/Home'))
    if not (home/'bin/java').is_file() or not (home/'bin/javac').is_file():
        raise FileNotFoundError('JDK required; set JAVA_HOME or use the bundled JDK')
    return home


def sources():
    files=[*PROJECT.rglob('*.java'),*PROJECT.glob('*.py'),PROJECT/'build.sh',PROJECT/'run_role.sh']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def build():
    snapshot=sources();digest=hashlib.sha256(json.dumps(snapshot,sort_keys=True).encode()).hexdigest()
    stamp=BUILD/'source.sha256'
    if not stamp.exists() or stamp.read_text().strip()!=digest or not (CLASSES/'dataowner/DataOrganizer.class').exists():
        subprocess.run(['sh',str(PROJECT/'build.sh')],cwd=ROOT,env={**os.environ,'JAVA_HOME':str(java_home())},check=True)
        stamp.write_text(digest+'\n')
    return snapshot


def load_part(path,active=False):
    meta=json.loads((path/'metadata.json').read_text())
    with np.load(path/'features.npz') as data:
        out={key:data[key] for key in ('train','test','train_ids','test_ids')}
    if active:
        with np.load(path/'labels.npz') as labels:
            out['y_train'],out['y_test']=labels['train'],labels['test']
    out['meta']=meta
    return out


def write_csv(path,columns,names,rows):
    values=np.column_stack(columns) if columns else np.empty((rows,0))
    if not np.isfinite(values).all():raise ValueError('Java SGBoost requires finite inputs')
    np.savetxt(path,values,fmt='%.17g',delimiter=',',header=','.join(names),comments='')


def export(experiment,output):
    cfg=json.loads(experiment.read_text());p=cfg['parameters']
    if not 2<=cfg['parties']<=cfg['features']:raise ValueError('SGBoost requires at least one passive owner')
    if p['gamma']!=0 or p['reg_lambda']<=0:raise ValueError('Original Java baseline supports gamma=0 and positive lambda')
    if p['trees']<1 or p['depth']<1 or p['bins']<2:raise ValueError('Invalid Java tree/depth/bin count')
    active=cfg['active'];passives=[pid for pid in range(cfg['parties']) if pid!=active]
    data={pid:load_part(experiment.parent/f'party_{pid}',pid==active) for pid in range(cfg['parties'])}
    a=data[active];n,nt=cfg['train_rows'],cfg['test_rows']
    if not np.isin(a['y_train'],[0,1]).all() or not np.isin(a['y_test'],[0,1]).all():raise ValueError('Binary labels required')
    full_test=np.empty((nt,cfg['features']));seen=[];dimensions=[];features={};paths={}
    for pid,part in data.items():
        columns=part['meta']['global_feature_indices'];seen+=columns
        if part['train'].shape!=(n,len(columns)) or part['test'].shape!=(nt,len(columns)):raise ValueError('Partition shape differs from config')
        if not np.array_equal(part['train_ids'],a['train_ids']) or not np.array_equal(part['test_ids'],a['test_ids']):raise ValueError('Unaligned participant rows')
        if pid==active and (len(part['y_train'])!=n or len(part['y_test'])!=nt):raise ValueError('Label shape differs from config')
        full_test[:,columns]=part['test']
        values=list(part['train'].T);names=[f'f{j}' for j in columns]
        prefix='organize' if pid==active else f'Dos{passives.index(pid)}'
        for j,global_id in enumerate(columns):features[f'{prefix}{j}']=dict(party=pid,local_feature=j,global_feature=global_id)
        if pid==active:values.append(a['y_train']);names.append('label')
        path=output/('active.csv' if pid==active else f'owner_{passives.index(pid)}.csv')
        write_csv(path,values,names,n);paths[pid]=path
    if sorted(seen)!=list(range(cfg['features'])):raise ValueError('Feature partitions must cover each global feature exactly once')
    if not any(len(np.unique(col))>1 for col in a['train'].T):raise ValueError('Original Java baseline requires a nonconstant active candidate')
    write_csv(output/'test.csv',[*full_test.T,a['y_test']],[*[f'f{i}' for i in range(cfg['features'])],'label'],nt)
    save(output/'owner_mapping.json',dict(active=active,passive_ids=passives,features=features))
    return cfg,a,passives,paths


def launch(experiment,output,timeout=900,bandwidth_MBps=20,latency_ms=0):
    experiment,output=Path(experiment).resolve(),Path(output).resolve()
    if not math.isfinite(latency_ms) or latency_ms<0 or not math.isfinite(bandwidth_MBps) or bandwidth_MBps<0 or not math.isfinite(timeout) or timeout<=0:raise ValueError('Invalid network/timeout')
    if output.exists():raise FileExistsError(f'Use a fresh Java SGBoost output directory: {output}')
    output.mkdir(parents=True)
    started=time.monotonic();snapshot=build();cfg,active,passives,paths=export(experiment,output)
    prep_seconds=time.monotonic()-started
    java_cfg=cfg.get('sgboost',{});mode=java_cfg.get('node_batching','layer')
    if mode not in ('layer','node'):raise ValueError('node_batching must be node or layer')
    available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 2
    threads=min(int(java_cfg.get('threads',64)),max(2,available))
    if threads<2:raise ValueError('Current original Java FE encryption requires threads>=2')
    reservations=[];processes=[];logs=[]
    try:
        for _ in range(4):
            sock=socket.socket();reservations.append(sock);sock.bind(('127.0.0.1',0))
        ports=[sock.getsockname()[1] for sock in reservations]
        p=cfg['parameters'];props={'rows':cfg['train_rows'],'test-rows':cfg['test_rows'],'test-dims':cfg['features']+1,
            'owners':len(passives),'trees':p['trees'],'depth':p['depth']+1,'bins':p['bins'],'min-leaf':p['min_leaf'],
            'lambda':p['reg_lambda'],'learning-rate':p['learning_rate'],'fe-bits':java_cfg.get('fe_security_param',2048),
            'threads':threads,'bandwidth-mbps':bandwidth_MBps,'latency-ms':latency_ms,'node-batching':mode,'timeout':timeout,
            'training-only':'true','output':str(output),'host':'127.0.0.1','owner-param-port':ports[0],
            'csp-port':ports[1],'csp-param-port':ports[2],'csp-train-port':ports[3],
            'organizer.path':paths[cfg['active']],'test.path':output/'test.csv'}
        for i,pid in enumerate(passives):props[f'owner{i}.path']=paths[pid]
        commands={}
        def command(role,main,extra):
            values={**props,'role':role,**extra}
            return [str(java_home()/'bin/java'),*[f'-Dsgboost.{key}={value}' for key,value in values.items()],'-cp',str(CLASSES),main]
        commands['cloud']=command('cloud','cloud.CloudServiceProvider',{})
        commands['active']=command('active','dataowner.DataOrganizer',dict(dims=active['train'].shape[1]+1))
        dims=','.join(str(len(cfg_part)) for cfg_part in [json.loads((experiment.parent/f'party_{pid}/metadata.json').read_text())['global_feature_indices'] for pid in passives])
        for i,pid in enumerate(passives):commands[f'owner_{i}']=command(f'owner_{i}','dataowner.DataOwner',dict(owner=i,dims=dims))
        network=dict(bandwidth_MBps=bandwidth_MBps,latency_ms=latency_ms,
                     scope='per-role/JVM aggregate egress; all Java serialized TCP streams',
                     latency_definition='one-way per flushed Java application message; not per 64KiB chunk or RTT')
        save(output/'commands.json',commands)
        java_version=subprocess.run([str(java_home()/'bin/java'),'-version'],capture_output=True,text=True,check=True).stderr.strip()
        save(output/'run_manifest.json',dict(algorithm='SGBoost',backend='java_fe_she',source_sha256=snapshot,
             experiment=json.loads(experiment.read_text()),experiment_sha256=hashlib.sha256(experiment.read_bytes()).hexdigest(),
             network=network,java_version=java_version,platform=platform.platform(),node_batching=mode,
             class_sha256={str(path.relative_to(CLASSES)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(CLASSES.rglob('*.class'))}))
        for sock in reservations:sock.close()
        reservations=[]
        protocol_start=time.monotonic()

        for role,cmd in commands.items():
            log=Path(os.environ['VFL_ROLE_LOG']).open('a') if os.getenv('VFL_ROLE_LOG') else (output/f'{role}.log').open('w');logs.append(log)
            child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
            processes.append((role,child));print(f'SGBoost Java {role}: PID {child.pid}',flush=True)
        while any(child.poll() is None for _,child in processes):
            failed=[(role,child.returncode) for role,child in processes if child.poll() not in (None,0)]
            if failed:raise RuntimeError(f'Java role failure: {failed}; see {output}')
            if time.monotonic()-protocol_start>timeout:raise TimeoutError('Java SGBoost experiment timed out')
            time.sleep(.025)
        roles={role:json.loads((output/f'{role}.native.json').read_text()) for role in commands}
        sent=sum(r['sent_bytes'] for r in roles.values());received=sum(r['received_bytes'] for r in roles.values())
        if sent!=received:raise AssertionError(f'Java TCP accounting mismatch: {sent} sent, {received} received')
        pids=[r['pid'] for r in roles.values()]
        if len(set(pids))!=cfg['parties']+1:raise AssertionError('Java roles are not distinct processes')
        checkpoints=json.loads((output/'tree_checkpoints/cumulative.json').read_text());points=checkpoints['points'];last=points[-1]
        if [point['trees'] for point in points]!=list(range(1,p['trees']+1)):raise AssertionError('Missing Java tree checkpoints')
        for key in ('training_seconds','training_cpu_seconds','training_wire_bytes'):
            if any(b[key]<a[key] for a,b in zip(points,points[1:])):raise AssertionError(f'Nonmonotonic {key}')
        predictions=np.loadtxt(output/'predictions.native.csv',delimiter=',',skiprows=1,ndmin=2)
        if len(predictions)!=cfg['test_rows']:raise AssertionError('Incomplete Java predictions')
        probability=predictions[:,2]
        from sklearn.metrics import accuracy_score,roc_auc_score,log_loss,f1_score
        report=dict(algorithm='SGBoost',backend='java_fe_she',execution_mode='distributed Java original FE/SHE; one JVM per data party and CSP',
            parameters=p,effective_parameters=dict(fe_gradient_scale=100,total_levels=p['depth']+1,fe_bits=props['fe-bits'],
                fe_exponent='original Java 32-bit exponent generation',threads=threads,node_batching=mode),
            node_batching=mode,data_parties=cfg['parties'],processes=len(pids),process_ids=pids,train_rows=cfg['train_rows'],test_rows=cfg['test_rows'],
            setup_seconds=roles['active']['setup_seconds'],preprocessing_seconds=prep_seconds,
            training_seconds=last['training_seconds'],training_cpu_seconds=last['training_cpu_seconds'],prediction_seconds=roles['active']['prediction_seconds'],
            application_wire_bytes=sent,total_received_bytes=received,setup_wire_bytes=checkpoints['setup_wire_bytes'],
            training_wire_bytes=last['training_wire_bytes'],post_training_wire_bytes=sent-checkpoints['setup_wire_bytes']-last['training_wire_bytes'],
            tree_checkpoints=points,tree_checkpoint_method=checkpoints['method'],network=network,
            launcher_wall_seconds=time.monotonic()-started,total_native_cpu_seconds=sum(r['cpu_seconds'] for r in roles.values()),
            byte_definition='sum of sends across all JVMs; Java serialization headers included; TCP/IP headers excluded',
            training_boundary='quiescent completed-tree construction; prediction and final model upload are post-training',
            inference='original Java plaintext full-feature test traversal; encrypted user query is not measured',
            limitations=['original rank buckets may split ties; original training and prediction thresholds can disagree',
                         'original active/passive gradient quantization differs', 'original FE random exponents truncate to 32 bits'])
        report.update(accuracy=float(accuracy_score(active['y_test'],probability>=.5)),auc=float(roc_auc_score(active['y_test'],probability)) if len(np.unique(active['y_test']))>1 else None,
                      log_loss=float(log_loss(active['y_test'],probability,labels=[0,1])),f1=float(f1_score(active['y_test'],probability>=.5,zero_division=0)))
        np.savetxt(output/'predictions.csv',np.column_stack((active['test_ids'],active['y_test'],probability)),delimiter=',',header='source_row,label,probability',comments='')
        save(output/'metrics.json',report);save(output/'complete.json',dict(status='success',process_ids=pids,finished_at=time.time()))
        print(f"SGBoost Java: trees={p['trees']} train={last['training_seconds']:.3f}s wire={last['training_wire_bytes']/1e6:.3f}MB",flush=True)
        return report
    except BaseException as error:
        save(output/'failure.json',dict(error=f'{type(error).__name__}: {error}',elapsed_seconds=time.monotonic()-started))
        raise
    finally:
        for sock in reservations:sock.close()
        for _,child in processes:
            if child.poll() is None:child.terminate()
        for _,child in processes:
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        for log in logs:log.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--timeout',type=float,default=900);parser.add_argument('--bandwidth-mbps',type=float,default=20)
    parser.add_argument('--latency-ms',type=float,default=0)
    args=parser.parse_args();launch(args.experiment,args.output,args.timeout,args.bandwidth_mbps,args.latency_ms)


if __name__=='__main__':main()
