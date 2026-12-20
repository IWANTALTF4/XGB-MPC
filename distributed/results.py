from pathlib import Path
import csv
import json
import os
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, f1_score


def save_role(output, role, report):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report.update(pid=os.getpid(), role=role)
    (output / f"{role}.json").write_text(json.dumps(report, indent=2))


def evaluate(output, ids, y, prob, report):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report.update(
        accuracy=float(accuracy_score(y, prob >= 0.5)),
        auc=float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else None,
        log_loss=float(log_loss(y, prob, labels=[0, 1])),
        f1=float(f1_score(y, prob >= 0.5, zero_division=0)),
    )
    with (output / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_row", "label", "probability"])
        w.writerows(zip(ids, y, prob))
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
