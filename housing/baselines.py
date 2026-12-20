import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import sklearn
import xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = ROOT / 'artifacts/revision/predictive/partitions'
OUT = ROOT / 'artifacts/predictive'
OUT.mkdir(parents=True,exist_ok=True)
HOUSING = Path(os.getenv('HOUSING_CSV', ROOT / 'data/raw/california_housing.csv'))
sys.path.insert(0, str(ROOT))
from scripts.run_paper_network_suite import input_fingerprint


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_classification(name):
    folder = PARTITIONS / name / 'p4'
    config = json.loads((folder / 'config_t6_s2.json').read_text())
    fingerprint = input_fingerprint(folder, config['features'])
    expected = json.loads((folder / 'input_fingerprint.json').read_text())
    assert all(expected[key] == value for key, value in fingerprint.items())
    params = config['parameters']
    assert [params[key] for key in ('trees','depth','bins','learning_rate','reg_lambda','gamma','seed')] == [6,2,16,0.3,1,0,42]
    matrices = {key: np.empty((config[key + '_rows'], config['features'])) for key in ('train','test')}
    for party in range(config['parties']):
        owner = folder / f'party_{party}'
        columns = json.loads((owner / 'metadata.json').read_text())['global_feature_indices']
        with np.load(owner / 'features.npz') as data:
            for key, matrix in matrices.items():
                matrix[:, columns] = data[key]
    with np.load(folder / f"party_{config['active']}" / 'labels.npz') as labels:
        train_labels, test_labels = labels['train'], labels['test']
    return matrices['train'], matrices['test'], train_labels, test_labels, fingerprint


def housing():
    raw = np.loadtxt(HOUSING, delimiter=',')
    assert raw.shape == (20640, 9) and np.isfinite(raw).all()
    train, test = train_test_split(np.arange(len(raw)), test_size=0.2, random_state=42)
    return raw, train, test


def regression_metrics(labels, predicted):
    return dict(mse=mean_squared_error(labels, predicted), r2=r2_score(labels, predicted))


def run(name):
    regression = name == 'housing'
    if regression:
        raw, train, test = housing()
        train_features, test_features = raw[train, :-1], raw[test, :-1]
        train_labels, test_labels = raw[train, -1], raw[test, -1]
        fingerprint = dict(source_sha256=digest(HOUSING), split_seed=42, test_size=0.2)
    else:
        train_features, test_features, train_labels, test_labels, fingerprint = load_classification(name)
    parameters = dict(objective='reg:squarederror' if regression else 'binary:logistic',
                      tree_method='hist', max_bin=16, max_depth=3 if regression else 2,
                      eta=0.3, reg_lambda=1, gamma=0, min_child_weight=1 if regression else 0,
                      base_score=0 if regression else 0.5, seed=42, nthread=8)
    checkpoints = [20,40,60,80,100] if regression else [6]
    training = xgb.DMatrix(train_features, label=train_labels, nthread=8)
    testing = xgb.DMatrix(test_features, nthread=8)
    model = xgb.train(parameters, training, num_boost_round=checkpoints[-1])
    model.save_model(OUT / f'{name}_xgb.ubj')
    records = []
    predictions = {}
    for trees in checkpoints:
        predicted = model.predict(testing, iteration_range=(0, trees)).astype(float)
        predictions[f'trees_{trees}'] = predicted
        if regression:
            metrics = regression_metrics(test_labels, predicted)
        else:
            metrics = dict(accuracy=accuracy_score(test_labels, predicted > 0.5),
                           auc=roc_auc_score(test_labels, predicted), log_loss=log_loss(test_labels, predicted))
        records.append(dict(trees=trees, **metrics))
    np.savez_compressed(OUT / f'{name}_xgb_predictions.npz', **predictions)
    save(OUT / f'{name}_xgb.json', dict(dataset=name, train_rows=len(train_labels), test_rows=len(test_labels),
         fingerprint=fingerprint, xgboost=xgb.__version__, sklearn=sklearn.__version__, numpy=np.__version__,
         parameters=parameters, metrics=records))
    print(name, records, flush=True)


if __name__ == '__main__':
    for dataset in sys.argv[1:] or ('bank','credit','susy','housing'):
        run(dataset)
