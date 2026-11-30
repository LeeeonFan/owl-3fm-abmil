"""Model components. Each kind has its own plugin package and registry:

    adapter       per-FM tile projection          models/adapters/
    aggregator    tiles -> slide embedding        models/aggregators/
    fusion        several FMs -> slide embedding  models/fusion/
    patient_pool  slides -> patient embedding     models/patient_pool/
    head          patient embedding -> outputs    models/heads/
"""

from pathfusion.models.builder import build_model

__all__ = ["build_model"]
