from pathlib import Path
from decimal import Decimal,localcontext,ROUND_FLOOR
import io
import json
import math
import struct
import numpy as np
from .launch import load_part,save


def audit_shares(path):
    stream=io.BytesIO(path.read_bytes())
    def integer():return struct.unpack('>i',stream.read(4))[0]
    out={}
    for _ in range(integer()):
        length=struct.unpack('>H',stream.read(2))[0];key=stream.read(length).decode('ascii')
        rows,n=integer(),integer();size=(n+7)//8
        data=np.frombuffer(stream.read(rows*size),dtype=np.uint8).reshape(rows,size)
        out[key]=np.unpackbits(data,axis=1,count=n).astype(np.int64)
    if stream.read():raise AssertionError('Extra bucket audit bytes')
    return out


def buckets(x,bins,active):
    unique=np.unique(x)
    if len(unique)<bins:
        if active:matrix=x[None,:]<unique[1:,None]
        else:matrix=(unique[:-1,None]<=x[None,:]) & (x[None,:]<unique[1:,None])
        cuts=unique
    else:
        order=np.argsort(x,kind='stable');rank=np.empty(len(x),dtype=int);rank[order]=np.arange(len(x))
        ends=(np.arange(1,bins+1)*len(x))//bins
        if active:matrix=rank[None,:]<ends[:,None]
        else:matrix=(np.r_[0,ends[:-1]][:,None]<=rank[None,:]) & (rank[None,:]<ends[:,None])
        cuts=x[order[ends-1]]
    return matrix.astype(np.int64),cuts


def validate(experiment,output):
    experiment,output=Path(experiment),Path(output)
    cfg=json.loads(experiment.read_text());p=cfg['parameters']
    model=json.loads((output/'model.native.json').read_text());mapping=json.loads((output/'owner_mapping.json').read_text())
    parts={pid:load_part(experiment.parent/f'party_{pid}',pid==cfg['active']) for pid in range(cfg['parties'])}
    org=audit_shares(output/'organizer_bucket_shares.bin')
    passive_order=json.loads((output/'cloud_feature_order.json').read_text())
    features={};local_order=[]
    for key,info in mapping['features'].items():
        part=parts[info['party']];x=part['train'][:,info['local_feature']]
        bm,cuts=buckets(x,p['bins'],info['party']==cfg['active'])
        np.testing.assert_array_equal(model['features'][key]['thresholds'],cuts)
        feature=dict(buckets=bm,x=x,xt=part['test'][:,info['local_feature']],cuts=cuts)
        if info['party']==cfg['active']:local_order.append(key)
        else:
            cloud=1-bm-org[key]
            if not np.isin(cloud,[0,1]).all():raise AssertionError('Invalid complement bucket shares')
            feature['cloud']=cloud
        features[key]=feature
    if set(passive_order)!=set(org):raise AssertionError('Missing passive feature ordering')
    y=parts[cfg['active']]['y_train'];margin=np.zeros(len(y));test_margin=np.zeros(cfg['test_rows'])
    internal=0;route_disagreement=0;checked_route_rows=0;max_weight_error=0.;max_gain_error=0.
    if len(model['trees'])!=p['trees'] or model['total_levels']!=p['depth']+1:raise AssertionError('Java model dimensions mismatch')
    with localcontext() as ctx:
        ctx.prec=80
        for tree in model['trees']:
            prob=np.array([1/(1+math.exp(-float(value))) for value in margin])
            g=prob-y;h=prob*(1-prob);gi=np.trunc(100*g).astype(np.int64);hi=np.trunc(100*h).astype(np.int64)
            gd=[Decimal(str(float(value))) for value in g];hd=[Decimal(str(float(value))) for value in h]
            updates=np.zeros(len(y))
            def walk(node,rows,depth):
                nonlocal internal,route_disagreement,checked_route_rows,max_weight_error,max_gain_error
                if node['samples']!=len(rows):raise AssertionError('Java training sample membership changed')
                G=sum((gd[i] for i in rows),Decimal(0));H=sum((hd[i] for i in rows),Decimal(0))
                if 'weight' in node:
                    weight=-float((G/(H+Decimal(str(p['reg_lambda'])))).quantize(Decimal('1e-10'),rounding=ROUND_FLOOR))*p['learning_rate']
                    error=abs(weight-node['weight']);max_weight_error=max(max_weight_error,error)
                    if error>1e-8:raise AssertionError(f'Java leaf weight error: {error}')
                    if depth<p['depth']+1 and len(rows)>p['min_leaf']:raise AssertionError('Unexpected original Java early leaf')
                    updates[rows]=node['weight'];return
                internal+=1
                if depth>=p['depth']+1 or not len(rows):raise AssertionError('Invalid Java internal node')
                totals_g,totals_h=float(G),float(H)
                scores={};largest=-float('inf')
                for key in [*local_order,*passive_order]:
                    f=features[key];bm=f['buckets'][:,rows]
                    if key in org:
                        rg=org[key][:,rows]@g[rows];rh=org[key][:,rows]@h[rows]
                        qg=(f['cloud'][:,rows]@gi[rows])/100.;qh=(f['cloud'][:,rows]@hi[rows])/100.
                        gl=np.cumsum(totals_g-rg-qg);hl=np.cumsum(totals_h-rh-qh)
                    else:gl=bm@g[rows];hl=bm@h[rows]
                    left=gl**2/(hl+p['reg_lambda']);right=(totals_g-gl)**2/(totals_h-hl+p['reg_lambda'])
                    gain=np.floor(left*1e10)/1e10+np.floor(right*1e10)/1e10
                    scores[key]=gain
                    if len(gain):largest=max(largest,float(np.max(gain)))
                key,j=node['feature_key'],node['candidate']
                chosen=float(scores[key][j]);tolerance=1e-7*max(1,abs(largest))
                if chosen<largest-tolerance:raise AssertionError('Java chose a nonmaximal original-protocol gain')
                error=abs(chosen-node['gain']);max_gain_error=max(max_gain_error,error)
                if error>tolerance:raise AssertionError('Java reconstructed gain mismatch')
                f=features[key]
                member=f['buckets'][j].astype(bool) if key not in org else f['buckets'][:j+1].sum(axis=0).astype(bool)
                predicate=f['x']<f['cuts'][j] if j<len(f['cuts']) else np.zeros(len(y),dtype=bool)
                route_disagreement+=int(np.count_nonzero(member[rows]!=predicate[rows]));checked_route_rows+=len(rows)
                walk(node['right'],rows[~member[rows]],depth+1)
                walk(node['left'],rows[member[rows]],depth+1)
            walk(tree,np.arange(len(y)),1)
            margin+=updates


            for i in range(len(test_margin)):
                node=tree
                for _ in range(p['depth']+1):
                    if 'weight' in node:test_margin[i]+=node['weight']
                    else:
                        f=features[node['feature_key']];j=node['candidate']
                        left=j<len(f['cuts']) and f['xt'][i]<f['cuts'][j]
                        node=node['left'] if left else node['right']
    actual=np.loadtxt(output/'predictions.native.csv',delimiter=',',skiprows=1,ndmin=2)[:,2]
    expected=np.array([1/(1+math.exp(-float(value))) for value in test_margin])
    error=float(np.max(np.abs(actual-expected)))
    if error>1e-10:raise AssertionError(f'Java prediction replay mismatch: {error}')
    report=dict(algorithm='SGBoost',backend='java_fe_she',verified_trees=p['trees'],verified_internal_nodes=internal,
        max_prediction_error=error,max_leaf_weight_error=max_weight_error,max_gain_error=max_gain_error,
        training_prediction_route_disagreements=route_disagreement,checked_training_route_rows=checked_route_rows,
        validation='independent original Java bucket/complement-share/mixed-precision gain/weight/prediction replay',
        equivalence_to_standard_xgboost=False,
        limitations=['preserves original rank tie routing and low-cardinality threshold indexing',
                     'preserves original raw organizer + quantized CSP aggregation',
                     'preserves original repeated early-leaf test prediction updates'])
    save(output/'numerical_validation.json',report);return report
