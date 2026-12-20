import json
import math
from pathlib import Path
import numpy as np
from distributed.data import load_partition


def gradients(y, margin, first):
    if first:
        mean=float(y.mean())
        margin=np.full(len(y), .5*math.log((1+mean)/(1-mean)))
    unique,inverse=np.unique(margin,return_inverse=True)


    gg=np.empty((2,len(unique)));hh=np.empty(len(unique))
    for i,m in enumerate(unique):
        pred=1/(1+math.exp(-float(m)));e=math.exp(pred)
        h=e/((1+e)*(1+e));hh[i]=math.floor(h*1000+.5)/1000
        for label in (0,1):
            g=(-label+(1-label)*e)/(1+e)
            gg[label,i]=math.copysign(math.floor(abs(g)*1000+.5),g)/1000
    g=gg[y.astype(int),inverse];h=hh[inverse]
    return g,h,np.trunc(g*1000).astype(np.int64),np.trunc(h*1000).astype(np.int64)


def validate(config_path, output):
    config_path=Path(config_path);output=Path(output)
    cfg=json.loads(config_path.read_text());p=cfg['parameters'];n=cfg['train_rows']
    model=json.loads((output/'model.native.json').read_text())['trees']
    mapping={int(e):pid for e,pid in json.loads((output/'owner_mapping.json').read_text()).items()}
    parts={pid:load_partition(config_path.parent/f'party_{pid}',active=pid==cfg['active']) for pid in mapping.values()}
    y=parts[cfg['active']]['y_train'];features=[];lookup={}
    for entity,pid in mapping.items():
        part=parts[pid]
        for local,global_id in enumerate(part['meta']['global_feature_indices']):
            x=np.trunc(part['x_train'][:,local]).astype(np.int32)
            unique=np.unique(x);bins=p['bins']
            thresholds=unique if len(unique)<=bins else np.r_[unique[(len(unique)//bins)*np.arange(1,bins)-1],unique[-1]]
            item=dict(entity=entity,feature=global_id+1,x=x,xt=np.trunc(part['x_test'][:,local]).astype(np.int32),
                      thresholds=thresholds,bin_ids=np.searchsorted(thresholds,x))
            lookup[(entity,global_id+1)]=item;features.append(item)
    margin=np.zeros(n);test_margin=np.zeros(cfg['test_rows']);internal=0;max_weight_error=0.
    if len(model)!=p['trees']:raise AssertionError('missing trees')
    for tree_id,tree in enumerate(model,1):
        g,h,gi,hi=gradients(y,margin,tree_id==1)


        gs={1:float(np.cumsum(g)[-1])};hs={1:float(np.cumsum(h)[-1])}
        members={1:np.arange(n)};leaves={};visited=set()
        for node_id in range(1,2**(p['depth']+1)):
            if node_id not in members:continue
            rows=members[node_id];node=tree[str(node_id)];visited.add(str(node_id))
            best=None;score=-100000.;leaf=node_id>=2**p['depth'];children=None
            if not leaf:
                for feature in features:
                    bg=np.bincount(feature['bin_ids'][rows],weights=gi[rows],minlength=p['bins'])
                    bh=np.bincount(feature['bin_ids'][rows],weights=hi[rows],minlength=p['bins'])
                    gl=hl=0.
                    for b in range(p['bins']):

                        g32=(int(bg[b])+(1<<31))%(1<<32)-(1<<31)
                        h32=(int(bh[b])+(1<<31))%(1<<32)-(1<<31)
                        gl+=g32/1000;hl+=h32/1000
                        gr=gs[node_id]-gl;hr=hs[node_id]-hl
                        gain=gl*gl/(hl+1)+gr*gr/(hr+1)-gs[node_id]**2/(hs[node_id]+1)
                        if gain-score>1e-4:
                            score=gain;best=(feature,b);leaf=gr==0;children=(gl,hl,gr,hr)
                if best is None or score<=0:leaf=True
            if bool(node['is_leaf'])!=leaf:
                raise AssertionError(f'tree {tree_id} node {node_id}: leaf/split mismatch')
            if leaf:
                expected=-gs[node_id]/(hs[node_id]+1)
                error=abs(node['leaf_value']-expected);max_weight_error=max(max_weight_error,error)
                if error>1e-8:raise AssertionError(f'tree {tree_id} node {node_id}: weight error {error}')
                leaves[node_id]=expected;margin[rows]+=expected
            else:
                feature,b=best
                if (node['entity'],node['feature'],node['bin'])!=(feature['entity'],feature['feature'],b):
                    raise AssertionError(f'tree {tree_id} node {node_id}: best candidate mismatch')
                threshold=int(feature['thresholds'][b])
                if node['threshold']!=threshold:raise AssertionError('threshold mismatch')
                internal+=1;gl,hl,gr,hr=children
                gs[2*node_id],hs[2*node_id],gs[2*node_id+1],hs[2*node_id+1]=gl,hl,gr,hr
                left=feature['x'][rows]<=threshold
                members[2*node_id]=rows[left];members[2*node_id+1]=rows[~left]
        if visited!=set(tree):raise AssertionError('unreachable or missing model nodes')
        nodes=np.ones(cfg['test_rows'],dtype=np.int64)
        for _ in range(p['depth']+1):
            changed=False
            for nid in np.unique(nodes):
                node=tree[str(nid)]
                if node['is_leaf']:continue
                mask=nodes==nid;feature=lookup[(node['entity'],node['feature'])]
                nodes[mask]=2*nid+(feature['xt'][mask]>node['threshold'])
                changed=True
            if not changed:break
        for nid in np.unique(nodes):
            node=tree[str(nid)]
            if not node['is_leaf']:raise AssertionError('incomplete prediction traversal')
            test_margin[nodes==nid]+=p['learning_rate']*node['leaf_value']
    actual=np.loadtxt(output/'probabilities.csv',delimiter=',',skiprows=1,ndmin=2)[:,1]
    expected=1-1/(1+np.exp(2*test_margin))
    error=float(np.max(np.abs(actual-expected)))
    if error>1e-10:raise AssertionError(f'SCI prediction mismatch: {error}')
    report=dict(algorithm='EzBoost',backend='original C++ / native SCI',verified_trees=p['trees'],
                verified_internal_nodes=internal,max_prediction_error=error,max_leaf_weight_error=max_weight_error,
                validation='independent plaintext replay of original C++ initialization, exclusive buckets, quantization, gains and predictions')
    (output/'numerical_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
