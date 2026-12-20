import csv
import sys
import json

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from baselines import OUT, housing, load_classification, regression_metrics, save


def verify_splits(features, targets, model):
    cuts = np.quantile(features, np.arange(1,16)/16, axis=0).T
    bins = np.stack([np.searchsorted(edges, column, side='right') for edges,column in zip(cuts, features.T)])
    margins = np.zeros(len(targets))
    checked = stopped = 0
    mismatches = []
    for tree, root in enumerate(model['roots'], 1):
        gradients = np.rint((margins-targets)*2**24)/2**24
        pending = [(root, np.arange(len(targets)), 0)]
        while pending:
            index, rows, depth = pending.pop()
            node = model['nodes'][index]
            assert len(rows) and depth <= 3
            if depth < 3:
                total = gradients[rows].sum()
                scores = []
                for column in bins:
                    groups = column[rows]
                    counts = np.bincount(groups, minlength=16).cumsum()[:-1]
                    sums = np.bincount(groups, weights=gradients[rows], minlength=16).cumsum()[:-1]
                    scores.append(sums**2/(counts+1)+(total-sums)**2/(len(rows)-counts+1))
                best = float(np.max(scores))
                threshold = total**2/(len(rows)+1)+0.01
                if bool(best > threshold) == node['leaf']:
                    mismatches.append(dict(tree=tree, node=index, stopping_gap=best-threshold))
                if node['leaf']:
                    stopped += 1
                else:
                    chosen = scores[node['global_feature']][node['bucket']]
                    if best-chosen > 1e-10:
                        mismatches.append(dict(tree=tree, node=index, gap=float(best-chosen)))
                    checked += 1
            if node['leaf']:
                margins[rows] += node['weight']
            else:
                assert depth < 3 and node['threshold'] == cuts[node['global_feature'],node['bucket']]
                left = features[rows,node['global_feature']] < node['threshold']
                pending.extend([(node['left'],rows[left],depth+1), (node['right'],rows[~left],depth+1)])
    return dict(split_nodes=checked, early_stop_nodes=stopped, mismatches=mismatches)


def verify_results():
    results = []
    raw, train, test = housing()
    for key in (('housing_xgb','housing_mpc') if '--housing-only' in sys.argv else ('bank_xgb','credit_xgb','susy_xgb','housing_xgb','housing_mpc')):
        name = key.split('_')[0]
        if name == 'housing':
            features, labels = raw[test,:-1], raw[test,-1]
        else:
            _, features, _, labels, _ = load_classification(name)
        if key.endswith('xgb'):
            booster = xgb.Booster()
            booster.load_model(OUT/f'{key}.ubj')
            matrix = xgb.DMatrix(features, nthread=8)
        saved = json.loads((OUT/f'{key}.json').read_text())
        with np.load(OUT/f'{key}_predictions.npz') as predictions:
            for record in saved['metrics']:
                count = record['trees']
                values = predictions[f'trees_{count}']
                if key.endswith('xgb'):
                    np.testing.assert_array_equal(values,booster.predict(matrix,iteration_range=(0,count)))
                if name == 'housing':
                    computed = regression_metrics(labels, values)
                else:
                    computed = dict(accuracy=accuracy_score(labels,values>0.5),auc=roc_auc_score(labels,values),log_loss=log_loss(labels,values))
                for metric, value in computed.items():
                    np.testing.assert_allclose(value,record[metric],atol=1e-12,rtol=0)
                results.append(dict(dataset=name,model='XGBoost' if key.endswith('xgb') else 'XGB-MPC',**record))
    model = json.loads((OUT/'housing_mpc_model.json').read_text())
    audit = verify_splits(raw[train,:-1],raw[train,-1],model)
    save(OUT/'verification.json', dict(prediction_sets=len(results), **audit))
    print(audit)
    with (OUT/'results.csv').open('w',newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['dataset','model','trees','accuracy','auc','log_loss','mse','r2'])
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    verify_results()
