"""OWL end-to-end inference for one slide (inference job, tracked in wandb).

Runs the full deployment path on a raw WSI + tissue mask: predicted years to BCR, risk
group, attribution-map TIFF and the OWL PDF report, and reports the time spent in each
stage (used to check the per-case budget of the OWL platform).

    python challenges/owl/predict_case.py --run-dir <final run dir> --slide X.tif --mask X_tissue.tif --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

import _paths  # noqa: F401  (puts challenges/ on sys.path for `import owl`)
from pathfusion.runtime import select_device
from pathfusion.config import load_config, to_dict
from pathfusion.inference.load import load_run, risks_from_predictions
from pathfusion.inference.predictor import CasePredictor
from pathfusion.phenotypes import PhenotypeModel, phenotype_names
from pathfusion.tasks import build_task
from pathfusion.tracking import tracker_from_config

from owl.report import write_case_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--experiment", default="owl_bcr_base")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--slide", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--phenotypes", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    current = to_dict(load_config(args.experiment, overrides=args.overrides))
    device = select_device()
    task = build_task(current["task"])
    run = load_run(args.run_dir, device, task)
    pheno = PhenotypeModel.load(Path(args.phenotypes) / "model") if args.phenotypes else None
    preds = pd.read_csv(Path(args.run_dir) / "predictions.csv")
    train_risks = risks_from_predictions(preds[preds["group"] == "train"], task)
    case_id = args.case_id or Path(args.slide).stem
    cfg = {**run.cfg, "tracking": current["tracking"], "paths": current["paths"]}
    with tracker_from_config(cfg, job_type="inference", group="inference", name=f"inference-{case_id}") as tracker:
        predictor = CasePredictor(
            run, task, device, num_workers=args.workers, phenotypes=pheno,
            phenotype_cohort=pd.read_csv(Path(args.phenotypes) / "cohort_table.csv") if args.phenotypes else None,
            phenotype_names=phenotype_names(Path(args.phenotypes) / "names.json") if args.phenotypes else None,
            train_risks=train_risks, case_hook=None if args.no_report else write_case_report)
        res = predictor.predict(case_id, args.slide, args.mask, args.out)
        tracker.set_summary({f"pred/{k}": v for k, v in res.prediction.items()})
        print(json.dumps({"case": case_id, "prediction": res.prediction, "n_tiles": res.n_tiles,
                          "timings": res.timings, "files": res.files}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
