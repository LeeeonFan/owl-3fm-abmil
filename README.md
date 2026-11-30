# OWL challenge submission: three FMs + gated ABMIL, late fusion (discrete-time survival)

Grand Challenge algorithm container for the OWL challenge (biochemical recurrence after
prostatectomy). Grand Challenge builds the image from the `Dockerfile` in this repository's
root whenever a tag is pushed; the model weights are uploaded separately as `model.tar.gz`.

This repository is generated: its code is copied from the thesis repository by
`challenges/owl/docker/sync_submission.sh` there, and `SOURCE_COMMIT` names the exact commit.
Do not edit files here.

## Method

- Tissue tiles of 224 px at 0.5 µm/px inside the provided tissue mask, tile features from three
  frozen foundation models: Virchow2 (2560-d), UNI2-h (1536-d) and H-optimus-1 (1536-d), fp16.
- Per model: linear adapter (256-d) -> gated attention MIL -> discrete-time survival head
  (4 time bins); the three heads' outputs are averaged (late fusion). Trained on patient-level
  outcomes only.
- Outputs per case:
  - `overall-survival-years.json`: predicted time to biochemical recurrence in years (restricted
    mean survival time from a Breslow fit on the training risks)
  - `prostate-cancer-risk-classification.json`: `low` / `medium` / `high` (training-risk tertiles,
    equivalent to tertiles of the predicted years)
  - `images/prostatectomy-overall-survival-attribution-heatmap/<case>.tif`: gradient x input tile
    attribution, uint8 pyramid TIFF on the tissue-mask grid
  - `pathology-report.pdf`: per-case report (at most 5 pages)

## Layout

- `app.py` - Grand Challenge invoke server (official template, unchanged)
- `inference.py` - `init_model()` / `run(model)` for Grand Challenge; `get_args_parser()` /
  `run(args)` for the challenge's faithfulness notebook
- `src/pathfusion` - task-agnostic model code; `challenges/owl` - OWL report layer; `configs/`
