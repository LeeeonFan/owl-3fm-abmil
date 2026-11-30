"""OWL challenge layer on top of the task-agnostic ``pathfusion`` package.

Everything specific to the OWL submission lives here: the PDF report, the per-case
inference entry point (OWL inputs/outputs) and the container build. ``pathfusion``
never imports this package (checked by a test); this package imports ``pathfusion``.

Entry points put ``challenges/`` on sys.path themselves (see ``owl/_paths.py``), so no
installation is needed.
"""
