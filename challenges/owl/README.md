# OWL challenge layer

Everything specific to the OWL submission (biochemical recurrence, Radboud prostatectomy
WSIs) lives here, on top of the task-agnostic `pathfusion` package in `src/`:

- `report/` - per-case PDF report (at most 5 pages; registered `report_section`s)
- `predict_case.py` - one case end to end: predicted years to BCR, risk group,
  attribution-map TIFF, PDF, per-stage timings
- `explain_reports.py` - PDF reports for cohort slides (core `scripts/explain.py` + report hook)
- `docker/` - container build (not done yet; Fir has no docker)
- `tests/` - tests of this layer (run by `slurm/cpu_test.sbatch`)

`pathfusion` never imports `owl` (checked by `tests/test_layering.py`). The OWL data
config is `configs/task/owl_bcr.yaml` and the experiment `configs/experiment/owl_bcr_base.yaml`.
