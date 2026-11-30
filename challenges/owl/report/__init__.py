"""OWL per-case interpretability report (PDF, at most 5 pages), built from pluggable sections.

Sections are registered with ``@register("report_section", name)`` when this package is
imported; a report lists which sections to render, in order (one page each).
"""

from owl.report import sections  # noqa: F401  (registers the default sections)
from owl.report.builder import ReportContext, build_report
from owl.report.case import make_report, write_case_report

__all__ = ["ReportContext", "build_report", "make_report", "write_case_report"]
