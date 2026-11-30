"""OWL submission: Virchow2 + gated ABMIL, discrete-time NLL survival model.

Two callers use this file:

  Grand Challenge (app.py): ``init_model()`` once, then ``run(model)`` per case. Reads
    /input/images/prostatectomy-wsi/ and /input/images/prostatectomy-tissue-mask/, writes
      /output/overall-survival-years.json               predicted years to BCR (float, RMST)
      /output/prostate-cancer-risk-classification.json  "low" | "medium" | "high"
      /output/pathology-report.pdf                      PDF report (<= 5 pages)
      /output/images/prostatectomy-overall-survival-attribution-heatmap/<case>.tif
                                                        uint8 pyramid TIFF on the tissue-mask grid

  faithfulness_blackbox.ipynb: ``get_args_parser()`` and ``run(args)``. Each call loads the
    model, predicts the one slide in --wsi-dir with the mask in --mask-dir and writes only the
    predicted years to --output-json (no report, no map, no deletion test).

Model files (tarball extracted to /opt/ml/model, see build_model_tarball.py):
  run/best.pt, run/calibrator.json, run/train_risks.npy, hf_cache/ (Virchow2 weights, offline)

Environment overrides: OWL_MODEL_DIR, OWL_WORKERS (DataLoader workers), OWL_MAX_TILES (cap on
tiles per slide; only for quick local container tests, never set it for a real submission).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

INPUT_PATH = Path("/input")
OUTPUT_PATH = Path("/output")
WORK_PATH = Path("/tmp/owl_work")
MODEL_DIR = Path(os.environ.get("OWL_MODEL_DIR", "/opt/ml/model"))

WSI_SOCKET = "prostatectomy-tissue-whole-slide-image"
MASK_SOCKET = "prostatectomy-tissue-mask"
WSI_DIR = "images/prostatectomy-wsi"
MASK_DIR = "images/prostatectomy-tissue-mask"
HEATMAP_DIR = "images/prostatectomy-overall-survival-attribution-heatmap"
SLIDE_SUFFIXES = (".tif", ".tiff")


def _setup_offline(model_dir: Path) -> None:
    """Virchow2 weights come from the model tarball's HF cache; never from the network."""
    os.environ.setdefault("HF_HOME", str(model_dir / "hf_cache"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("WANDB_MODE", "disabled")


def _show_runtime_info() -> None:
    print("=+=" * 10)
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}, cuda available {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"device {p.name}, {p.total_memory / 2**30:.1f} GiB")
    print("=+=" * 10, flush=True)


def init_model(model_dir: Path = MODEL_DIR, with_report: bool = True):
    """Load the encoder and the trained model once; returns a CasePredictor."""
    _setup_offline(model_dir)
    _show_runtime_info()
    from pathfusion.inference.load import load_run
    from pathfusion.inference.predictor import CasePredictor
    from pathfusion.runtime import select_device
    from pathfusion.tasks import build_task

    run_dir = model_dir / "run"
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    task = build_task(state["config"]["task"])
    del state
    device = select_device()
    run = load_run(run_dir, device, task)
    max_tiles = os.environ.get("OWL_MAX_TILES")
    if max_tiles:
        print(f"WARNING: OWL_MAX_TILES={max_tiles} caps the tiles per slide (local test only)", flush=True)
        run.cfg["data"]["eval_tile_budget"] = int(max_tiles)
    hook = None
    if with_report:
        from owl.report import write_case_report
        hook = write_case_report
    predictor = CasePredictor(
        run, task, device, num_workers=int(os.environ.get("OWL_WORKERS", "4")),
        train_risks=np.load(run_dir / "train_risks.npy"), case_hook=hook)
    print(f"model loaded from {run_dir} on {device}", flush=True)
    return predictor


def _single_file(folder: Path, what: str) -> Path:
    files = sorted(p for p in folder.iterdir() if p.is_file() or p.is_symlink()) if folder.is_dir() else []
    print(f"{what} folder {folder}: {[p.name for p in files]}", flush=True)
    slides = [p for p in files if p.suffix.lower() in SLIDE_SUFFIXES]
    if len(slides) != 1:
        raise RuntimeError(f"expected exactly one .tif/.tiff {what} in {folder}, found {[p.name for p in files]}")
    return slides[0]


def _write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=4))


def _check_interface() -> None:
    inputs_json = INPUT_PATH / "inputs.json"
    if not inputs_json.is_file():
        print("no /input/inputs.json; assuming the WSI + tissue-mask interface", flush=True)
        return
    slugs = tuple(sorted(sv["socket"]["slug"] for sv in json.loads(inputs_json.read_text())))
    print(f"interface sockets: {slugs}", flush=True)
    if slugs != tuple(sorted((WSI_SOCKET, MASK_SOCKET))):
        raise RuntimeError(f"unsupported interface {slugs}")


def run_case(predictor, wsi: Path, mask: Path, output: Path) -> dict:
    """Full Grand Challenge outputs for one case."""
    case_id = wsi.stem
    work = WORK_PATH / case_id
    shutil.rmtree(work, ignore_errors=True)
    res = predictor.predict(case_id, str(wsi), str(mask), work)
    pred = res.prediction
    _write_json(output / "overall-survival-years.json", float(pred["predicted_years"]))
    _write_json(output / "prostate-cancer-risk-classification.json", str(pred["risk_group"]))
    shutil.copyfile(res.files["report"], output / "pathology-report.pdf")
    heat_dir = output / HEATMAP_DIR
    heat_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(res.files["attribution_map"], heat_dir / f"{case_id}.tif")
    print(json.dumps({"case": case_id, "prediction": pred, "n_tiles": res.n_tiles, "timings": res.timings,
                      "faithfulness": res.faithfulness}, indent=2, default=str), flush=True)
    shutil.rmtree(work, ignore_errors=True)
    return pred


def get_args_parser() -> argparse.ArgumentParser:
    """Arguments for faithfulness_blackbox.ipynb (``run(args)``)."""
    p = argparse.ArgumentParser(description="OWL Virchow2 + gated ABMIL (NLL): years to BCR for one slide")
    p.add_argument("--wsi-dir", default=str(INPUT_PATH / WSI_DIR))
    p.add_argument("--mask-dir", default=str(INPUT_PATH / MASK_DIR))
    p.add_argument("--output-json", default=str(OUTPUT_PATH / "overall-survival-years.json"))
    p.add_argument("--model-dir", default=str(MODEL_DIR))
    return p


def _run_args(args: argparse.Namespace) -> int:
    """Notebook mode: load the model, predict one slide, write only the years."""
    tic = time.time()
    predictor = init_model(Path(args.model_dir), with_report=False)
    wsi = _single_file(Path(args.wsi_dir), "slide")
    mask = _single_file(Path(args.mask_dir), "mask")
    pred = predictor.predict_only(wsi.stem, str(wsi), str(mask))
    _write_json(Path(args.output_json), float(pred["predicted_years"]))
    print(f"{wsi.stem}: {pred} ({time.time() - tic:.0f} s)", flush=True)
    del predictor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def run(model) -> int:
    """Grand Challenge: ``run(predictor)``; faithfulness notebook: ``run(argparse.Namespace)``."""
    if isinstance(model, argparse.Namespace):
        return _run_args(model)
    _check_interface()
    wsi = _single_file(INPUT_PATH / WSI_DIR, "slide")
    mask = _single_file(INPUT_PATH / MASK_DIR, "mask")
    run_case(model, wsi, mask, OUTPUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(get_args_parser().parse_args()))
