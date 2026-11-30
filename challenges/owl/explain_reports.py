"""OWL PDF reports for cohort slides: runs scripts/explain.py (attributions, faithfulness,
attribution maps) with the OWL report as the per-slide case hook. Same arguments.

    python challenges/owl/explain_reports.py --run-dir <final run dir> --splits val,test [--phenotypes DIR]
"""

from __future__ import annotations

import importlib.util
import sys

import _paths  # noqa: F401  (puts challenges/ on sys.path for `import owl`)

from owl.report import write_case_report


def main() -> int:
    spec = importlib.util.spec_from_file_location("core_explain", _paths.REPO / "scripts" / "explain.py")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core.main(sys.argv[1:], case_hook=write_case_report)


if __name__ == "__main__":
    sys.exit(main())
