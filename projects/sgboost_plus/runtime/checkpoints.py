import json
import os
from pathlib import Path
import resource
import time

_meter = None

def enabled():
    return _meter is not None

def idle():
    if _meter is not None:
        _meter.poll()

def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+r.ru_utime+r.ru_stime

def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value))
    temp.replace(path)

class TreeMeter:
    def __init__(self,output,role,channels,peers=None):
        self.on=os.getenv('VFL_TREE_CHECKPOINTS')=='1'
        self.role=role;self.channels=channels;self.peers=peers
        self.overhead_cpu=0.;self.overhead_wall=0.;self.last=-1;self.baseline=None
        self.points=[]
        self.worker_cpu=None
        if not self.on:return
        self.directory=Path(output)/'tree_checkpoints';self.directory.mkdir(exist_ok=True)
        if peers is None:
            global _meter
            _meter=self

    def sample(self,at_cpu=None):
        extra=self.worker_cpu() if self.worker_cpu else 0.
        return dict(cpu_seconds=(cpu() if at_cpu is None else at_cpu)+extra-self.overhead_cpu,
                    sent_bytes=sum(c.sent for c in self.channels()))

    def poll(self):
        begin=cpu()
        try:
            request=self.directory/'request.json'
            if not request.exists():return
            seq=json.loads(request.read_text())['sequence']
            if seq<=self.last:return
            sample=self.sample(begin);sample['sequence']=seq;sample['role']=self.role
            save(self.directory/f'{seq}_{self.role}.json',sample)
            self.last=seq
        finally:self.overhead_cpu+=cpu()-begin

    def _collect(self,sequence):
        start=time.perf_counter();begin=cpu()
        own=self.sample(begin)
        save(self.directory/'request.json',dict(sequence=sequence))
        deadline=start+float(os.getenv('VFL_SOCKET_TIMEOUT','600'))
        samples={self.role:own}
        for peer in self.peers:
            path=self.directory/f'{sequence}_{peer}.json'
            while not path.exists():
                if time.perf_counter()>deadline:raise TimeoutError(f'tree meter waiting for {peer}')
                time.sleep(.005)
            samples[peer]=json.loads(path.read_text())
        self.overhead_cpu+=cpu()-begin
        self.overhead_wall+=time.perf_counter()-start
        return samples

    def start(self):
        if not self.on:return
        self.baseline=self._collect(0)
        self.initial_sync_seconds=self.overhead_wall
        self.start_wall=time.perf_counter();self.overhead_wall=0.

    def record(self,trees):
        if not self.on:return
        wall=time.perf_counter()-self.start_wall-self.overhead_wall
        samples=self._collect(trees)
        post_cpu=cpu();post_wall=time.perf_counter()
        roles={r:dict(cpu_seconds=s['cpu_seconds']-self.baseline[r]['cpu_seconds'],
                      sent_bytes=s['sent_bytes']-self.baseline[r]['sent_bytes']) for r,s in samples.items()}
        point=dict(trees=trees,training_seconds=wall,
                   training_cpu_seconds=sum(s['cpu_seconds'] for s in roles.values()),
                   training_wire_bytes=sum(s['sent_bytes'] for s in roles.values()),
                   roles=roles,measurement_pause_seconds=self.overhead_wall)
        if any(s['cpu_seconds']<0 or s['sent_bytes']<0 for s in roles.values()):raise ValueError('nonmonotonic tree meter')
        self.points.append(point)
        save(self.directory/'cumulative.json',dict(method='one training; cumulative completed-tree boundaries',points=self.points,
             setup_wire_bytes=sum(s['sent_bytes'] for s in self.baseline.values()),initial_sync_seconds=self.initial_sync_seconds))
        self.overhead_cpu+=cpu()-post_cpu
        self.overhead_wall+=time.perf_counter()-post_wall
